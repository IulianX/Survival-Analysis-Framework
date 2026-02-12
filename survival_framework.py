#!/usr/bin/env python3
"""
CVE Exploitation Risk Assessment using Discrete-Time Survival Analysis
Version 2.0 - Fixed implementation with proper methodology
"""

import numpy as np
import pandas as pd
import json
import logging
import warnings
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import pickle
import joblib
from scipy import stats
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

VERSION = "2.0"

# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class Config:
   
    
    # Paths
    data_dir: Path = Path("output_curves")  
    cwe_full_dir: Path = Path("cwes-full")  
    output_dir: Path = Path("survival_output_v2")
    
    
    time_unit: str = "day"
    max_time: int = 365
    epss_window: int = 30
    
   
    time_bins: List[int] = field(default_factory=lambda: [0, 7, 14, 30, 60, 90, 180, 365])
    
    
    feature_lag_days: int = 7  
    
   
    train_end: str = "2024-03-31"
    val_end: str = "2024-08-31"
    test_start: str = "2024-09-01"
    
    # Mixture cure model parameters
    use_cure_model: bool = True
    min_follow_up_for_cure: int = 180
    
    
    kev_lag_days_min: int = 30   
    kev_lag_days_max: int = 90   
    kev_lag_days_default: int = 60  
    
    
    event_priorities: Dict[str, int] = field(default_factory=lambda: {
        'kev_adjusted': 1,    
        'kev_raw': 2,        
        'poc_functional': 3,   
        'epss_major': 4,      
        'epss_moderate': 5    
    })
    
   
    use_competing_risks: bool = True
    competing_events: List[str] = field(default_factory=lambda: [
        'exploitation',  
        'patching',      
        'eol'           
    ])
    
    # EPSS variation thresholds for event detection
    epss_event_thresholds: Dict[str, float] = field(default_factory=lambda: {
        'minor': 0.01,    
        'moderate': 0.05,  
        'major': 0.1       
    })
    
    
    primary_event_type: str = "kev_adjusted"  
    
    
    use_deterministic_sampling: bool = True
    
   
    treat_missing_as_nan: bool = True  
    
    
    max_days_future_event: int = 30  
    
   
    cure_features: List[str] = field(default_factory=lambda: [
        'cvss_score', 'cpe_count', 'epss_initial', 'epss_initial_logit',
        'cwe_risk_score'
    ])
    
    
    use_case_base_sampling: bool = True
    sampling_fraction: float = 0.1  
    
    
    lgb_params: Dict = field(default_factory=lambda: {
        'objective': 'binary',
        'n_estimators': 100,
        'max_depth': 4,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_samples': 20,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'random_state': 42,
        'verbosity': -1
    })
    
    
    recalibration_method: str = "isotonic"  
    use_calibration: bool = True
    
    
    walk_forward_window: int = 30
    min_events_for_training: int = 50
    
   
    epss_clip_min: float = 1e-6
    epss_clip_max: float = 1 - 1e-6
    
    random_seed: int = 42
    n_jobs: int = -1
    
    def __post_init__(self):
        np.random.seed(self.random_seed)
        self.output_dir.mkdir(parents=True, exist_ok=True)



@dataclass
class CVERecord:
    
    cve_id: str
    cwe_id: str
    published_date: pd.Timestamp
    
    # Real exploitation from KEV
    is_in_kev: bool = False
    kev_date_added: Optional[pd.Timestamp] = None
    kev_due_date: Optional[pd.Timestamp] = None
    kev_ransomware: bool = False
    
    
    has_poc: bool = False
    poc_dates: List[pd.Timestamp] = field(default_factory=list)
    is_exploited: bool = False  
    
    
    epss_spike_dates: Dict[str, pd.Timestamp] = field(default_factory=dict)
    
    
    epss_history: Dict[pd.Timestamp, float] = field(default_factory=dict)
    
    
    cvss_score: float = 0.0
    cvss_vector: str = ""
    severity: str = ""
    cpe_count: int = 0
    vendor: str = ""
    product: str = ""
    reference_count: int = 0
    age_in_days: int = 0
    is_remote: bool = False
    is_oss: bool = False




class PersonPeriodFormatter:
    
    
    def __init__(self, config: Config):
        self.config = config
        self.time_unit = config.time_unit
        self.max_time = config.max_time
        self.lag_days = config.feature_lag_days
        self.time_bins = config.time_bins
    
    def adjust_kev_dates(self, cve: CVERecord, lag_days: int) -> pd.Timestamp:
        
        
        if not cve.kev_date_added:
            return None
        
        
        estimated_exploit = cve.kev_date_added - timedelta(days=lag_days)
        
        
        if estimated_exploit < cve.published_date:
            
            days_since_pub = (cve.kev_date_added - cve.published_date).days
            adjusted_lag = min(lag_days, days_since_pub // 2)
            estimated_exploit = cve.kev_date_added - timedelta(days=adjusted_lag)
        
        return estimated_exploit
    
    def deterministic_sample(self, cve_id: str, sampling_fraction: float) -> bool:
        
        
        hash_value = int(hashlib.md5(cve_id.encode()).hexdigest(), 16)
        threshold = int(sampling_fraction * (2**128))
        
        return hash_value < threshold
    
    def create_person_period_data(self, cves: List[CVERecord], 
                                  observation_end: pd.Timestamp,
                                  use_case_base_sampling: bool = False,
                                  kev_lag_days: Optional[int] = None) -> pd.DataFrame:
        
        if kev_lag_days is None:
            kev_lag_days = self.config.kev_lag_days_default
            
        records = []
        
        for cve in cves:
            start_time = cve.published_date
            
            
            if start_time > observation_end:
                continue
            
            
            events = {}
            
           
            if cve.is_in_kev and cve.kev_date_added:
                
                events['kev_raw'] = (cve.kev_date_added - start_time).days
                
                
                adjusted_date = self.adjust_kev_dates(cve, kev_lag_days)
                if adjusted_date:
                    events['kev_adjusted'] = (adjusted_date - start_time).days
            
            
            if cve.has_poc and cve.poc_dates:
                first_poc = min(cve.poc_dates)
                
                if cve.reference_count >= 3:
                    events['poc_functional'] = (first_poc - start_time).days
            
            
            if cve.epss_spike_dates:
                if 'major' in cve.epss_spike_dates and cve.epss_spike_dates['major']:
                    events['epss_major'] = (cve.epss_spike_dates['major'] - start_time).days
                if 'moderate' in cve.epss_spike_dates and cve.epss_spike_dates['moderate']:
                    events['epss_moderate'] = (cve.epss_spike_dates['moderate'] - start_time).days
            
            
            primary_event = None
            primary_event_type = None
            
            for event_type in ['kev_adjusted', 'kev_raw', 'poc_functional', 'epss_major', 'epss_moderate']:
                if event_type in events:
                    event_time = events[event_type]
                    if 0 <= event_time <= self.max_time:
                        primary_event = event_time
                        primary_event_type = event_type
                        break
            
           
            censor_time = min((observation_end - start_time).days, self.max_time)
            
            
            include_non_events = True
            if use_case_base_sampling and primary_event is None:
                if self.config.use_deterministic_sampling:
                    include_non_events = self.deterministic_sample(cve.cve_id, self.config.sampling_fraction)
                else:
                    include_non_events = np.random.random() < self.config.sampling_fraction
            
            
            for t in range(0, min(censor_time + 1, self.max_time)):
                
                is_event = (primary_event is not None and t == primary_event)
                
                
                if not is_event and not include_non_events:
                    continue
                
                current_date = start_time + timedelta(days=t)
                
        
                epss_value = self._get_lagged_epss(cve, current_date, self.lag_days)
                
                
                if epss_value == 0 and self.config.treat_missing_as_nan:
                    epss_value = np.nan
                else:
                    epss_value = np.clip(epss_value, self.config.epss_clip_min, self.config.epss_clip_max)
                
                
                if not np.isnan(epss_value):
                    epss_hazard = -np.log(1 - epss_value) / self.config.epss_window
                    epss_logit = logit(epss_value)
                else:
                    epss_hazard = np.nan
                    epss_logit = np.nan
                
                
                time_bin_idx = np.digitize(t, self.time_bins[1:])
                
                
                epss_velocity = 0.0
                if t > 0 and not np.isnan(epss_value):
                    prev_epss = self._get_lagged_epss(cve, current_date - timedelta(days=1), self.lag_days)
                    if not np.isnan(prev_epss) and prev_epss > 0:
                        epss_velocity = epss_value - prev_epss
                
                
                days_to_kev = -1
                if cve.is_in_kev and cve.kev_date_added:
                    
                    kev_date = pd.to_datetime(cve.kev_date_added).tz_localize(None)
                    curr_date = pd.to_datetime(current_date).tz_localize(None)
                    if kev_date > curr_date:
                        days_to_kev = (kev_date - curr_date).days
                
                days_to_poc = -1
                if cve.has_poc and cve.poc_dates:
                    
                    curr_date = pd.to_datetime(current_date).tz_localize(None)
                    poc_dates_naive = [pd.to_datetime(d).tz_localize(None) for d in cve.poc_dates]
                    future_pocs = [d for d in poc_dates_naive if d > curr_date]
                    if future_pocs:
                        days_to_poc = (min(future_pocs) - curr_date).days
                
                
                cvss_score = cve.cvss_score if cve.cvss_score > 0 else np.nan
                cpe_count = cve.cpe_count if cve.cpe_count >= 0 else np.nan
                
                record = {
                    'cve_id': cve.cve_id,
                    'cwe_id': cve.cwe_id,
                    'time': t,
                    'event': int(is_event),
                    'event_type': primary_event_type if is_event else None,
                    
                    
                    'time_bin': time_bin_idx,
                    'log_time': np.log(t + 1),
                    'sqrt_time': np.sqrt(t),
                    
                   
                    'epss_value': epss_value,
                    'epss_hazard': epss_hazard,
                    'epss_logit': epss_logit,
                    'epss_velocity': epss_velocity,
                    
                    
                    'days_since_publish': t,
                    'days_to_kev': days_to_kev,
                    'days_to_poc': days_to_poc,
                    
                    
                    'cvss_score': cvss_score,
                    'severity_critical': int(cve.severity == 'critical'),
                    'severity_high': int(cve.severity == 'high'),
                    'cpe_count': cpe_count,
                    'reference_count': cve.reference_count,
                    'is_remote': int(cve.is_remote),
                    'is_oss': int(cve.is_oss),
                    
                   
                    'has_kev': int(cve.is_in_kev),
                    'has_poc': int(cve.has_poc),
                    'is_ransomware': int(cve.kev_ransomware),
                    
                   
                    'sampling_weight': 1.0 / self.config.sampling_fraction if not is_event and use_case_base_sampling else 1.0,
                    
                    
                    'observation_date': current_date,
                    'has_any_event': int(primary_event is not None),
                    'kev_lag_used': kev_lag_days  
                }
                
                
                if t == 0:
                    record['epss_initial'] = epss_value if not np.isnan(epss_value) else 0
                    record['epss_initial_logit'] = epss_logit if not np.isnan(epss_logit) else -10
                
                records.append(record)
                
               
                if is_event:
                    break
        
        if not records:
            logger.warning("No records created in person-period format!")
            return pd.DataFrame()
        
        df = pd.DataFrame(records)
        
       
        time_dummies = pd.get_dummies(df['time_bin'], prefix='time_bin', drop_first=True)
        df = pd.concat([df, time_dummies], axis=1)
        
        
        df = self._add_interaction_features(df)
        df = self._add_temporal_patterns(df)
        
       
        df['cwe_risk_score'] = df.groupby('cwe_id')['epss_value'].transform(
            lambda x: x.mean() if not x.isna().all() else np.nan
        )
        
       
        logger.info(f"Person-period dataset created:")
        logger.info(f"  Records: {len(df)}")
        logger.info(f"  CVEs: {df['cve_id'].nunique()}")
        logger.info(f"  Events: {df['event'].sum()} ({100*df['event'].mean():.2f}%)")
        logger.info(f"  Missing EPSS: {df['epss_value'].isna().sum()} ({100*df['epss_value'].isna().mean():.1f}%)")
        
        if 'event_type' in df and df['event'].sum() > 0:
            event_types = df[df['event'] == 1]['event_type'].value_counts()
            logger.info("  Event types:")
            for evt_type, count in event_types.items():
                logger.info(f"    {evt_type}: {count}")
        
        return df
    
    def _get_lagged_epss(self, cve: CVERecord, date: pd.Timestamp, lag_days: int) -> float:
        
        cutoff_date = date - timedelta(days=lag_days)
        
        if not cve.epss_history:
            return 0.0
        
        valid_dates = [d for d in cve.epss_history.keys() if d <= cutoff_date]
        if not valid_dates:
            return 0.0
        
        latest_date = max(valid_dates)
        return cve.epss_history[latest_date]
    
    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
       
        df['high_cvss_high_epss'] = (
            (df['cvss_score'] >= 7.0) & (df['epss_value'] >= 0.1)
        ).astype(int)
        
        df['critical_cvss'] = (df['cvss_score'] >= 9.0).astype(int)
        
        
        df['epss_change'] = df.groupby('cve_id')['epss_value'].diff().fillna(0)
        df['epss_acceleration'] = df.groupby('cve_id')['epss_change'].diff().fillna(0)
        
        return df
    
    def _add_temporal_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        
        df['day_of_week'] = pd.to_datetime(df['observation_date']).dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_patch_tuesday_week'] = self._is_patch_tuesday_week(df['observation_date'])
        
        return df
    
    def _is_patch_tuesday_week(self, dates: pd.Series) -> pd.Series:
       
        result = []
        for date in pd.to_datetime(dates):
            first_day = date.replace(day=1)
            first_tuesday = first_day + timedelta(days=(1 - first_day.weekday() + 7) % 7)
            second_tuesday = first_tuesday + timedelta(days=7)
            days_diff = abs((date - second_tuesday).days)
            result.append(int(days_diff <= 3))
        
        return pd.Series(result, index=dates.index)




class DiscreteTimeHazardModel:
   
    
    def __init__(self, config: Config):
        self.config = config
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.calibrator = None
        
    def fit(self, df: pd.DataFrame, feature_cols: List[str]):
        
        
        self.feature_names = feature_cols
        
        
        time_bin_cols = [col for col in df.columns if col.startswith('time_bin_')]
        all_features = feature_cols + time_bin_cols
        
        # Prepare data
        X = df[all_features].values
        y = df['event'].values
        
       
        sample_weight = None
        if 'sampling_weight' in df.columns:
            sample_weight = df['sampling_weight'].values
        
        
        X_scaled = X.copy()
        n_non_dummy = len(feature_cols)
        X_scaled[:, :n_non_dummy] = self.scaler.fit_transform(X[:, :n_non_dummy])
        
       
        self.model = lgb.LGBMClassifier(**self.config.lgb_params)
        self.model.fit(X_scaled, y, sample_weight=sample_weight)
        
       
        self.feature_names = all_features
        
        return self
    
    def predict_hazard(self, df: pd.DataFrame, calibrated: bool = False) -> np.ndarray:
       
        
        
        time_bin_cols = [col for col in self.feature_names if col.startswith('time_bin_')]
        
        
        for col in time_bin_cols:
            if col not in df.columns:
                df[col] = 0
        
        X = df[self.feature_names].values
        
        
        X_scaled = X.copy()
        n_non_dummy = len([f for f in self.feature_names if not f.startswith('time_bin_')])
        X_scaled[:, :n_non_dummy] = self.scaler.transform(X[:, :n_non_dummy])
        
        
        hazard = self.model.predict_proba(X_scaled)[:, 1]
        
        
        if calibrated and self.calibrator is not None:
            hazard = self.calibrator.transform(hazard)
        
        return hazard
    
    def fit_calibrator(self, X_cal: pd.DataFrame, y_cal: pd.Series):
        """Fit calibrator on validation data"""
        
        if self.config.recalibration_method == "isotonic":
            self.calibrator = IsotonicRegression(out_of_bounds='clip')
        elif self.config.recalibration_method == "platt":
            self.calibrator = LogisticRegression()
        
        
        pred_uncal = self.predict_hazard(X_cal, calibrated=False)
        
        if self.config.recalibration_method == "isotonic":
            self.calibrator.fit(pred_uncal, y_cal)
        else:  
            self.calibrator.fit(pred_uncal.reshape(-1, 1), y_cal)
    
    def predict_survival(self, df: pd.DataFrame, cve_id: str, 
                        calibrated: bool = False) -> np.ndarray:
        
        
        cve_df = df[df['cve_id'] == cve_id].sort_values('time')
        hazards = self.predict_hazard(cve_df, calibrated=calibrated)
        
        survival = np.cumprod(1 - hazards)
        
        return survival



class MixtureCureModel:
    """
    Mixture cure model with proper feature separation
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.cure_model = None
        self.latency_model = None
        self.cure_threshold = config.min_follow_up_for_cure
        self.cure_features = config.cure_features
        
    def fit(self, df: pd.DataFrame, hazard_feature_cols: List[str]):
        
        
        # Identify potentially cured observations
        max_time_per_cve = df.groupby('cve_id').agg({
            'time': 'max',
            'has_any_event': 'first'
        }).reset_index()
        
        potentially_cured = (
            (max_time_per_cve['time'] >= self.cure_threshold) & 
            (max_time_per_cve['has_any_event'] == 0)
        )
        
        cure_labels = max_time_per_cve.copy()
        cure_labels['is_cured'] = potentially_cured.astype(int)
        
        logger.info(f"Training cure model... Cure rate: {cure_labels['is_cured'].mean():.3f}")
        
       
        baseline_df = df[df['time'] == 0].copy()
        
        
        for feat in self.cure_features:
            if feat not in baseline_df.columns:
                if feat == 'epss_initial':
                    baseline_df['epss_initial'] = baseline_df['epss_value']
                elif feat == 'epss_initial_logit':
                    baseline_df['epss_initial_logit'] = baseline_df['epss_logit']
                else:
                    baseline_df[feat] = 0  # Default value
        
        cure_data = baseline_df[['cve_id'] + self.cure_features].merge(
            cure_labels[['cve_id', 'is_cured']], on='cve_id'
        )
        
        X_cure = cure_data[self.cure_features].values
        y_cure = cure_data['is_cured'].values
        
      
        self.cure_model = lgb.LGBMClassifier(
            **self.config.lgb_params,
            class_weight='balanced'
        )
        self.cure_model.fit(X_cure, y_cure)
        
       
        non_cured_cves = cure_labels[cure_labels['is_cured'] == 0]['cve_id'].values
        latency_df = df[df['cve_id'].isin(non_cured_cves)]
        
        logger.info(f"Training latency model on {len(non_cured_cves)} non-cured CVEs")
        
        self.latency_model = DiscreteTimeHazardModel(self.config)
        self.latency_model.fit(latency_df, hazard_feature_cols)
        
        return self
    
    def predict_cure_probability(self, df: pd.DataFrame) -> np.ndarray:
        
        
        baseline_df = df[df['time'] == 0].copy()
        
        # Ensure cure features exist
        for feat in self.cure_features:
            if feat not in baseline_df.columns:
                baseline_df[feat] = 0
        
        X = baseline_df[self.cure_features].values
        cure_prob = self.cure_model.predict_proba(X)[:, 1]
        
        return cure_prob
    
    def fit_calibrator(self, df: pd.DataFrame):
       
        if self.latency_model is not None:
            # Get non-cured subset for calibration
            cure_probs = self.predict_cure_probability(df)
            non_cured_mask = cure_probs < 0.5  # Simple threshold
            
            cve_ids = df[df['time'] == 0]['cve_id'].values
            non_cured_cves = cve_ids[non_cured_mask]
            
            cal_df = df[df['cve_id'].isin(non_cured_cves)]
            self.latency_model.fit_calibrator(cal_df, cal_df['event'])
    
    def predict_survival(self, df: pd.DataFrame, cve_id: str, 
                        calibrated: bool = False) -> Tuple[np.ndarray, float]:
        
        
       
        cve_baseline = df[(df['cve_id'] == cve_id) & (df['time'] == 0)].copy()
        
        for feat in self.cure_features:
            if feat not in cve_baseline.columns:
                cve_baseline[feat] = 0
        
        cure_prob = self.cure_model.predict_proba(
            cve_baseline[self.cure_features].values
        )[:, 1][0]
        
        
        latency_survival = self.latency_model.predict_survival(
            df, cve_id, calibrated=calibrated
        )
        
        
        mixture_survival = cure_prob + (1 - cure_prob) * latency_survival
        
        return mixture_survival, cure_prob




class TemporalValidator:
 
    
    def __init__(self, config: Config):
        self.config = config
        self.results = []
        
    def walk_forward_validation(self, df: pd.DataFrame, feature_cols: List[str],
                               start_date: pd.Timestamp, end_date: pd.Timestamp,
                               window_days: int = 30) -> Dict:
       
        
        results = {
            'windows': [],
            'auc_scores': [],
            'prauc_scores': [],
            'brier_scores': [],
            'c_index_scores': [],
            'calibration': [],
            'ece_scores': []
        }
        
        current_date = start_date
        
        while current_date < end_date:
            next_date = current_date + timedelta(days=window_days)
            
            
            train_mask = df['observation_date'] < current_date
            train_df = df[train_mask]
            
            test_mask = (
                (df['observation_date'] >= current_date) & 
                (df['observation_date'] < next_date)
            )
            test_df = df[test_mask]
            
            
            if train_df['event'].sum() < self.config.min_events_for_training:
                logger.warning(f"Insufficient events for window ending {current_date}")
                current_date = next_date
                continue
            
            if len(test_df) == 0:
                current_date = next_date
                continue
            
            
            if self.config.use_cure_model:
                model = MixtureCureModel(self.config)
            else:
                model = DiscreteTimeHazardModel(self.config)
            
            model.fit(train_df, feature_cols)
            
            
            if self.config.use_calibration:
                
                n_cal = int(0.2 * len(train_df))
                cal_df = train_df.tail(n_cal)
                
                if isinstance(model, MixtureCureModel):
                    model.fit_calibrator(cal_df)
                else:
                    model.fit_calibrator(cal_df, cal_df['event'])
            
            
            metrics = self._evaluate_window(
                model, test_df, feature_cols, 
                use_calibration=self.config.use_calibration
            )
            
            results['windows'].append(current_date)
            results['auc_scores'].append(metrics['auc'])
            results['prauc_scores'].append(metrics['prauc'])
            results['brier_scores'].append(metrics['brier'])
            results['c_index_scores'].append(metrics['c_index'])
            results['calibration'].append(metrics['calibration'])
            results['ece_scores'].append(metrics['calibration']['ece'])
            
            logger.info(f"Window {current_date.date()}: "
                       f"AUC={metrics['auc']:.3f}, "
                       f"PR-AUC={metrics['prauc']:.3f}, "
                       f"C-index={metrics['c_index']:.3f}, "
                       f"ECE={metrics['calibration']['ece']:.3f}")
            
            current_date = next_date
        
        return results
    
    def _evaluate_window(self, model, test_df: pd.DataFrame, 
                        feature_cols: List[str], 
                        use_calibration: bool = False) -> Dict:
        
        
       
        if isinstance(model, MixtureCureModel):
            hazards = model.latency_model.predict_hazard(
                test_df, calibrated=use_calibration
            )
        else:
            hazards = model.predict_hazard(test_df, calibrated=use_calibration)
        
        y_true = test_df['event'].values
        
        metrics = {}
        
        
        if y_true.sum() > 0 and y_true.sum() < len(y_true):
            metrics['auc'] = roc_auc_score(y_true, hazards)
            metrics['prauc'] = average_precision_score(y_true, hazards)
            metrics['brier'] = brier_score_loss(y_true, hazards)
        else:
            metrics['auc'] = np.nan
            metrics['prauc'] = np.nan
            metrics['brier'] = np.nan
        
        
        metrics['c_index'] = self._calculate_c_index(test_df, hazards)
        
        
        metrics['calibration'] = self._calculate_calibration(y_true, hazards)
        
        return metrics
    
    def _calculate_c_index(self, df: pd.DataFrame, hazards: np.ndarray) -> float:
       
        df_reset = df.reset_index(drop=True)
        
        cve_summary = df_reset.groupby('cve_id').agg({
            'event': 'max',
            'time': 'max'
        }).reset_index()
        
        
        cve_risk = df_reset.groupby('cve_id').apply(
            lambda x: np.sum(hazards[x.index])
        ).reset_index(name='risk')
        
        cve_data = cve_summary.merge(cve_risk, on='cve_id')
        
        if cve_data['event'].sum() < 5:
            return np.nan
        
        c_index = concordance_index(
            cve_data['time'],
            -cve_data['risk'],
            cve_data['event']
        )
        
        return c_index
    
    def _calculate_calibration(self, y_true: np.ndarray, 
                              y_pred: np.ndarray, n_bins: int = 10) -> Dict:
       
        ece = 0.0
        bin_edges = np.linspace(0, 1, n_bins + 1)
        
        observed = []
        expected = []
        counts = []
        
        for i in range(n_bins):
            mask = (y_pred >= bin_edges[i]) & (y_pred < bin_edges[i + 1])
            n_in_bin = mask.sum()
            
            if n_in_bin > 0:
                obs_freq = y_true[mask].mean()
                exp_freq = y_pred[mask].mean()
                
                observed.append(obs_freq)
                expected.append(exp_freq)
                counts.append(n_in_bin)
                
                
                ece += np.abs(obs_freq - exp_freq) * (n_in_bin / len(y_true))
            else:
                observed.append(np.nan)
                expected.append(np.nan)
                counts.append(0)
        
        return {
            'observed': observed,
            'expected': expected,
            'counts': counts,
            'ece': ece
        }




def integrated_brier_score(df: pd.DataFrame, model, feature_cols: List[str],
                          times: List[int] = None) -> float:
   
    if times is None:
        times = [7, 14, 30, 60, 90, 180, 365]
    
    brier_scores = []
    weights = []
    
    for t in times:
       
        t_df = df[df['time'] <= t]
        
        if len(t_df) == 0:
            continue
        
       
        if isinstance(model, MixtureCureModel):
            pred = model.latency_model.predict_hazard(t_df)
        else:
            pred = model.predict_hazard(t_df)
        
       
        y_true = t_df['event'].values
        bs = brier_score_loss(y_true, pred)
        
        brier_scores.append(bs)
        weights.append(len(t_df))
    
    if not brier_scores:
        return np.nan
    
    
    ibs = np.average(brier_scores, weights=weights)
    return ibs




class SurvivalAnalysisPipeline:
    
    
    def __init__(self, config: Config):
        self.config = config
        self.results = {}
    
    def validate_and_clean_data(self, cves: List[CVERecord]) -> List[CVERecord]:
        
        
        cleaned = []
        issues = {
            'future_events': 0,
            'negative_time': 0,
            'no_data': 0,
            'invalid_dates': 0
        }
        
        
        now = pd.Timestamp.now().tz_localize(None)
        
        for cve in cves:
            
            if cve.kev_date_added and cve.kev_date_added > now:
                issues['future_events'] += 1
                continue
            
            
            if cve.kev_date_added and cve.kev_date_added < cve.published_date:
                issues['negative_time'] += 1
                
                cve.kev_date_added = cve.published_date + timedelta(days=1)
            
            
            if not cve.epss_history and not cve.is_in_kev:
                issues['no_data'] += 1
                continue
            
            
            if cve.epss_history:
                sorted_dates = sorted(cve.epss_history.keys())
                valid_history = {}
                for i, date in enumerate(sorted_dates):
                    if i > 0 and date <= sorted_dates[i-1]:
                        issues['invalid_dates'] += 1
                        continue
                    valid_history[date] = cve.epss_history[date]
                cve.epss_history = valid_history
            
            cleaned.append(cve)
        
        if sum(issues.values()) > 0:
            logger.warning("Data quality issues detected:")
            for issue, count in issues.items():
                if count > 0:
                    logger.warning(f"  {issue}: {count}")
        
        return cleaned
        
        
    def load_kev_data(self) -> Dict[str, CVERecord]:
       
        
        logger.info("Loading full CVE data with KEV information...")
        cve_records = {}
        
        kev_count = 0
        poc_count = 0
        total_cves = 0
        
        
        for json_file in self.config.cwe_full_dir.glob("cwe-*.json"):
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            cwe_id = json_file.stem.replace('cwe-', '')
            
            
            for cve_data in data:
                total_cves += 1
                cve_id = cve_data.get('cve_id')
                
                if not cve_id:
                    continue
                
                record = CVERecord(
                    cve_id=cve_id,
                    cwe_id=cwe_id,
                    published_date=pd.to_datetime(cve_data.get('published_at', '2020-01-01')).tz_localize(None)
                )
                
                
                if 'kev' in cve_data and cve_data['kev']:
                    kev_info = cve_data['kev']
                    record.is_in_kev = True
                   
                    record.kev_date_added = pd.to_datetime(kev_info.get('added_date')).tz_localize(None)
                    record.kev_due_date = pd.to_datetime(kev_info.get('due_date')).tz_localize(None)
                    record.kev_ransomware = kev_info.get('known_ransomware_campaign_use', False)
                    kev_count += 1
                
               
                if 'poc' in cve_data and cve_data['poc']:
                    record.has_poc = True
                    for poc_entry in cve_data['poc']:
                        if 'added_at' in poc_entry:
                            # Ensure tz-naive timestamp
                            poc_date = pd.to_datetime(poc_entry['added_at']).tz_localize(None)
                            record.poc_dates.append(poc_date)
                    poc_count += 1
                
                
                record.is_exploited = cve_data.get('is_exploited', False)
                
                
                record.cvss_score = cve_data.get('cvss_score', 0.0)
                if 'cvss_metrics' in cve_data and 'cvss31' in cve_data['cvss_metrics']:
                    record.cvss_vector = cve_data['cvss_metrics']['cvss31'].get('vector', '')
                record.severity = cve_data.get('severity', '')
                
               
                if 'cpe' in cve_data and cve_data['cpe']:
                    cpe_info = cve_data['cpe']
                    record.vendor = cpe_info.get('vendor', '')
                    record.product = cpe_info.get('product', '')
                    record.cpe_count = len(cve_data.get('vulnerable_cpe', []))
                
                
                record.reference_count = len(cve_data.get('reference', []))
                record.age_in_days = cve_data.get('age_in_days', 0)
                record.is_remote = cve_data.get('is_remote', False)
                record.is_oss = cve_data.get('is_oss', False)
                
                cve_records[cve_id] = record
        
        logger.info(f"Loaded {len(cve_records)} CVEs from cwes-full")
        logger.info(f"  KEV entries: {kev_count} ({100*kev_count/len(cve_records):.1f}%)")
        logger.info(f"  PoC available: {poc_count} ({100*poc_count/len(cve_records):.1f}%)")
        
        return cve_records
    
    def detect_epss_variation_events(self, epss_history: Dict[pd.Timestamp, float]) -> Dict[str, List[pd.Timestamp]]:
        
        events = {'minor': [], 'moderate': [], 'major': []}
        
        if len(epss_history) < 2:
            return events
        
       
        sorted_history = sorted(epss_history.items())
        
        for i in range(1, len(sorted_history)):
            date_curr, epss_curr = sorted_history[i]
            date_prev, epss_prev = sorted_history[i-1]
            
           
            epss_change = epss_curr - epss_prev
            
           
            if epss_change >= self.config.epss_event_thresholds['major']:
                events['major'].append(date_curr)
                events['moderate'].append(date_curr)  
                events['minor'].append(date_curr)
            elif epss_change >= self.config.epss_event_thresholds['moderate']:
                events['moderate'].append(date_curr)
                events['minor'].append(date_curr)
            elif epss_change >= self.config.epss_event_thresholds['minor']:
                events['minor'].append(date_curr)
        
        
        for event_type in events:
            events[event_type] = sorted(list(set(events[event_type])))
        
        return events
    
    def merge_with_epss_data(self, cve_records: Dict[str, CVERecord]) -> List[CVERecord]:
        
        
        logger.info("Merging with EPSS time series data...")
        merged_count = 0
        
        
        for json_file in self.config.data_dir.glob("cwe-*.json"):
            with open(json_file, 'r') as f:
                epss_data = json.load(f)
            
            for cve_id, cve_info in epss_data.items():
                if cve_id not in cve_records:
                    
                    cve_records[cve_id] = CVERecord(
                        cve_id=cve_id,
                        cwe_id=json_file.stem.replace('cwe-', ''),
                        published_date=pd.to_datetime(cve_info.get('published_date', '2020-01-01'))
                    )
                
                record = cve_records[cve_id]
                
                
                if 'days' in cve_info and 'epss_raw' in cve_info:
                    
                    days = pd.to_datetime(cve_info['days']).tz_localize(None)
                    epss_values = cve_info['epss_raw']
                    
                    for day, epss in zip(days, epss_values):
                        if not np.isnan(epss):
                            record.epss_history[day] = epss
                    
                    merged_count += 1
                    
                    
                    if len(record.epss_history) > 1:
                        events = self.detect_epss_variation_events(record.epss_history)
                        record.epss_spike_dates = {
                            event_type: dates[0] if dates else None 
                            for event_type, dates in events.items()
                        }
        
        logger.info(f"Merged EPSS data for {merged_count} CVEs")
        
        
        final_cves = [
            record for record in cve_records.values() 
            if record.epss_history or record.is_in_kev
        ]
        
        logger.info(f"Final dataset: {len(final_cves)} CVEs with data")
        
        return final_cves
    
    def load_data(self) -> List[CVERecord]:
        
        
        
        cve_records = self.load_kev_data()
        
        
        final_cves = self.merge_with_epss_data(cve_records)
        
       
        kev_count = sum(1 for cve in final_cves if cve.is_in_kev)
        poc_count = sum(1 for cve in final_cves if cve.has_poc)
        epss_count = sum(1 for cve in final_cves if cve.epss_history)
        
        logger.info("\nFinal statistics:")
        logger.info(f"  Total CVEs: {len(final_cves)}")
        logger.info(f"  With KEV: {kev_count} ({100*kev_count/len(final_cves):.1f}%)")
        logger.info(f"  With PoC: {poc_count} ({100*poc_count/len(final_cves):.1f}%)")
        logger.info(f"  With EPSS: {epss_count} ({100*epss_count/len(final_cves):.1f}%)")
        
        return final_cves
    
    def run(self):
       
        
        
        
        cves = self.load_data()
        
       
        logger.info("\nConverting to person-period format with case-base sampling...")
        formatter = PersonPeriodFormatter(self.config)
        
        train_end = pd.to_datetime(self.config.train_end)
        val_end = pd.to_datetime(self.config.val_end)
        test_start = pd.to_datetime(self.config.test_start)
        
        df = formatter.create_person_period_data(
            cves, 
            pd.Timestamp.now(),
            use_case_base_sampling=self.config.use_case_base_sampling
        )
        
        logger.info(f"Person-period dataset: {len(df)} rows, {df['cve_id'].nunique()} CVEs")
        logger.info(f"Event rate: {df['event'].mean():.4f}")
        
        if self.config.use_case_base_sampling:
            logger.info(f"Applied case-base sampling with fraction={self.config.sampling_fraction}")
        
       
        
        feature_cols = [
            'log_time', 'sqrt_time',
            'epss_value', 'epss_hazard', 'epss_logit', 'epss_velocity',
            'days_since_publish', 'days_to_poc',
            'cvss_score', 'severity_critical', 'severity_high',
            'cpe_count', 'reference_count',
            'is_remote', 'is_oss',
            'has_kev', 'has_poc', 'is_ransomware',
            'high_cvss_high_epss', 'critical_cvss',
            'epss_change', 'epss_acceleration',
            'day_of_week', 'is_weekend', 'is_patch_tuesday_week',
            'cwe_risk_score'
        ]
        """

        feature_cols = [
            'log_time', 'sqrt_time',
            'epss_value', 'epss_hazard', 'epss_logit',
            'days_since_publish', 'days_to_poc',
            'cvss_score', 'severity_critical', 'severity_high',
            'cpe_count', 'reference_count',
            'is_remote', 'is_oss',
            'has_kev', 'has_poc', 'is_ransomware',
            'high_cvss_high_epss', 'critical_cvss',
            'day_of_week', 'is_weekend', 'is_patch_tuesday_week',
            'cwe_risk_score'
        ]
        """
        
        """
        logger.info("\nPerforming walk-forward validation with calibration...")
        validator = TemporalValidator(self.config)
        
        val_results = validator.walk_forward_validation(
            df, feature_cols,
            start_date=train_end,
            end_date=val_end,
            window_days=self.config.walk_forward_window
        )
        
        
        self._plot_validation_results(val_results)
        
       
        logger.info("\nTraining final model...")
        train_df = df[df['observation_date'] < val_end]
        
        if self.config.use_cure_model:
            final_model = MixtureCureModel(self.config)
        else:
            final_model = DiscreteTimeHazardModel(self.config)
        
        final_model.fit(train_df, feature_cols)
        
        
        if self.config.use_calibration:
            logger.info("Calibrating final model...")
            n_cal = int(0.2 * len(train_df))
            cal_df = train_df.tail(n_cal)
            
            if isinstance(final_model, MixtureCureModel):
                final_model.fit_calibrator(cal_df)
            else:
                final_model.fit_calibrator(cal_df, cal_df['event'])
        
       
        model_dir = self.config.output_dir / 'model'
        model_dir.mkdir(exist_ok=True)
        
        if isinstance(final_model, MixtureCureModel):
            
            joblib.dump(final_model.cure_model, model_dir / 'cure_model.pkl')
           
            joblib.dump(final_model.latency_model.model, model_dir / 'latency_lgb.pkl')
            joblib.dump(final_model.latency_model.scaler, model_dir / 'latency_scaler.pkl')
            if final_model.latency_model.calibrator:
                joblib.dump(final_model.latency_model.calibrator, model_dir / 'latency_calibrator.pkl')
        else:
            joblib.dump(final_model.model, model_dir / 'hazard_lgb.pkl')
            joblib.dump(final_model.scaler, model_dir / 'hazard_scaler.pkl')
            if final_model.calibrator:
                joblib.dump(final_model.calibrator, model_dir / 'hazard_calibrator.pkl')
        
        
        with open(model_dir / 'features.json', 'w') as f:
            json.dump({
                'hazard_features': feature_cols,
                'cure_features': self.config.cure_features if self.config.use_cure_model else []
            }, f, indent=2)
        
        logger.info(f"Model components saved to {model_dir}")
        
       
        logger.info("\nEvaluating on test set...")
        test_df = df[df['observation_date'] >= test_start]
        
        if len(test_df) > 0 and test_df['event'].sum() >= 5:
            test_metrics = validator._evaluate_window(
                final_model, test_df, feature_cols,
                use_calibration=self.config.use_calibration
            )
            
            
            ibs = integrated_brier_score(test_df, final_model, feature_cols)
            
            logger.info(f"\nTest Set Performance:")
            logger.info(f"  AUC: {test_metrics['auc']:.3f}")
            logger.info(f"  PR-AUC: {test_metrics['prauc']:.3f}")
            logger.info(f"  C-index: {test_metrics['c_index']:.3f}")
            logger.info(f"  Brier Score: {test_metrics['brier']:.3f}")
            logger.info(f"  Integrated Brier Score: {ibs:.3f}")
            logger.info(f"  ECE: {test_metrics['calibration']['ece']:.3f}")
            
            self.results['test'] = test_metrics
            self.results['test']['ibs'] = ibs
        
        logger.info("\n" + "="*60)
        logger.info("PIPELINE COMPLETE")
        logger.info("="*60)
        
        return self.results
    
    def _plot_validation_results(self, results: Dict):
       
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        
        axes[0, 0].plot(results['windows'], results['auc_scores'], marker='o')
        axes[0, 0].set_xlabel('Time Window')
        axes[0, 0].set_ylabel('AUC')
        axes[0, 0].set_title('AUC Over Time')
        axes[0, 0].grid(True, alpha=0.3)
        
       
        axes[0, 1].plot(results['windows'], results['prauc_scores'], marker='o', color='orange')
        axes[0, 1].set_xlabel('Time Window')
        axes[0, 1].set_ylabel('PR-AUC')
        axes[0, 1].set_title('PR-AUC Over Time')
        axes[0, 1].grid(True, alpha=0.3)
        
        
        axes[0, 2].plot(results['windows'], results['c_index_scores'], marker='o', color='green')
        axes[0, 2].set_xlabel('Time Window')
        axes[0, 2].set_ylabel('C-index')
        axes[0, 2].set_title('Concordance Index Over Time')
        axes[0, 2].grid(True, alpha=0.3)
        
        
        axes[1, 0].plot(results['windows'], results['brier_scores'], marker='o', color='red')
        axes[1, 0].set_xlabel('Time Window')
        axes[1, 0].set_ylabel('Brier Score')
        axes[1, 0].set_title('Brier Score Over Time (Lower is Better)')
        axes[1, 0].grid(True, alpha=0.3)
        
        
        axes[1, 1].plot(results['windows'], results['ece_scores'], marker='o', color='purple')
        axes[1, 1].set_xlabel('Time Window')
        axes[1, 1].set_ylabel('ECE')
        axes[1, 1].set_title('Expected Calibration Error (Lower is Better)')
        axes[1, 1].grid(True, alpha=0.3)
        
       
        if results['calibration']:
            last_cal = results['calibration'][-1]
            observed = [x for x in last_cal['observed'] if not np.isnan(x)]
            expected = [x for x in last_cal['expected'] if not np.isnan(x)]
            
            if observed and expected:
                axes[1, 2].plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect')
                axes[1, 2].scatter(expected, observed, alpha=0.7)
                axes[1, 2].set_xlabel('Mean Predicted Probability')
                axes[1, 2].set_ylabel('Observed Frequency')
                axes[1, 2].set_title('Calibration Plot (Last Window)')
                axes[1, 2].legend()
                axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = self.config.output_dir / 'validation_results_fixed.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        logger.info(f"Validation plot saved to {plot_path}")
        plt.close()
        """

def main():
    """Main entry point"""
    config = Config()
    pipeline = SurvivalAnalysisPipeline(config)
    return pipeline.run()


if __name__ == "__main__":
    results = main()