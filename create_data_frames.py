
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
import numpy as np
import pandas as pd
from tqdm import tqdm
import warnings
import gc
warnings.filterwarnings('ignore')


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


class Config:
    
    CURVES_DIR = Path("output_curves")
    OUTPUT_DIR = Path("cache")
    
    
    START_DATE = "2022-03-01"
    END_DATE = "2025-06-20"
    
    
    MIN_CVES_FOR_INCLUSION = 50
    
    
    MIN_WEEKS_PER_CWE = 20
    MIN_EVENTS_PER_CWE = 5
    MIN_EVENTS_PER_CWE_HIEPSS = 2
    
    
    EPSS_HIGH_THRESHOLD = 0.7
    SPIKE_QUANTILE = 0.9
    SPIKE_MAD_MULTIPLIER = 1.5
    
   
    LANDMARK_BUFFER_WEEKS = 8
    LANDMARK_FREQUENCY = 2
    
   
    MIN_VARIANCE = 1e-5
    WARN_VARIANCE = 1e-4
    
   
    LAG_FEATURES = [
        "n_new_cves", "n_all_cves",
        "epss_mean", "epss_std", "epss_max", "epss_p90",
        "lev_mean", "lev_std", "lev_max", "lev_p90",
        "risk_velocity", "outbreak_intensity", "cve_growth_rate",
        "new_max_epss", "new_p90_epss", "new_mean_epss",
        "epss_ema4", "epss_ema8", "lev_ema4", "lev_ema8"
    ]
    
    
    LAG_PERIODS = [1, 2, 4, 8, 12, 26]
    
    
    RISK_HORIZONS = [4, 8, 12, 26, 52]
    PRIMARY_HORIZON = 12
    
    
    WEEK_START = "MON"
    
    
    MIN_EPISODE_LENGTH = 2
    
    
    CHUNK_SIZE = 100000  
    
    @classmethod
    def validate(cls):
        """Validate configuration."""
        if not cls.CURVES_DIR.exists():
            raise ValueError(f"Curves directory not found: {cls.CURVES_DIR}")
        
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        
        start = pd.to_datetime(cls.START_DATE)
        end = pd.to_datetime(cls.END_DATE)
        total_weeks = (end - start).days / 7
        
        logger.info(f"Configuration validated for risk scoring")
        logger.info(f"Observation period: {total_weeks:.1f} weeks (~{total_weeks/52:.1f} years)")
        logger.info(f"Primary filter: CWEs with >= {cls.MIN_CVES_FOR_INCLUSION} CVEs")



def prefilter_cwes_by_cve_count(config: Config) -> Tuple[Set[str], Dict]:
    """Pre-filter CWEs that have at least MIN_CVES_FOR_INCLUSION CVEs."""
    logger.info("="*60)
    logger.info("STEP 1A: Pre-filtering CWEs by CVE count")
    logger.info("="*60)
    
    json_files = list(config.CURVES_DIR.glob("cwe-*.json"))
    logger.info(f"Found {len(json_files)} CWE files to scan")
    
    cwe_cve_counts = {}
    cwe_metadata = {}
    valid_cwes = set()
    
    
    for json_file in tqdm(json_files, desc="Counting CVEs per CWE"):
        cwe_id = json_file.stem.replace("cwe-", "")
        
        try:
            with open(json_file) as f:
                data = json.load(f)
            
            
            cve_count = len(data)
            cwe_cve_counts[cwe_id] = cve_count
            
           
            if cve_count >= config.MIN_CVES_FOR_INCLUSION:
                valid_cwes.add(cwe_id)
                
                
                all_dates = []
                for cve_id, cve_data in data.items():
                    if 'days' in cve_data and cve_data['days']:
                        all_dates.extend(cve_data['days'])
                
                if all_dates:
                    cwe_metadata[cwe_id] = {
                        'total_cves': cve_count,
                        'first_seen': min(all_dates),
                        'last_seen': max(all_dates)
                    }
                    
        except Exception as e:
            logger.warning(f"Error scanning {json_file}: {e}")
            continue
    
   
    total_cwes = len(cwe_cve_counts)
    logger.info(f"\nCWE Statistics:")
    logger.info(f"Total CWEs scanned: {total_cwes}")
    logger.info(f"CWEs with >= {config.MIN_CVES_FOR_INCLUSION} CVEs: {len(valid_cwes)}")
    
    if total_cwes > 0:
        logger.info(f"Retention rate: {len(valid_cwes)/total_cwes*100:.1f}%")
    
    
    counts = list(cwe_cve_counts.values())
    if counts:
        logger.info(f"\nCVE count distribution (all CWEs):")
        logger.info(f"  Min: {min(counts)}")
        logger.info(f"  Max: {max(counts)}")
        logger.info(f"  Median: {np.median(counts):.0f}")
        logger.info(f"  Mean: {np.mean(counts):.1f}")
        
        
        valid_counts = [cwe_cve_counts[cwe] for cwe in valid_cwes]
        if valid_counts:
            logger.info(f"\nCVE count distribution (filtered CWEs):")
            logger.info(f"  Min: {min(valid_counts)}")
            logger.info(f"  Max: {max(valid_counts)}")
            logger.info(f"  Median: {np.median(valid_counts):.0f}")
            logger.info(f"  Mean: {np.mean(valid_counts):.1f}")
    
    return valid_cwes, cwe_metadata


def load_filtered_timeseries(config: Config, valid_cwes: Set[str], 
                           cwe_metadata: Dict) -> Tuple[pd.DataFrame, Dict]:
    """Load only the time series data for valid CWEs with chunking for memory efficiency."""
    logger.info("\n" + "="*60)
    logger.info("STEP 1B: Loading filtered CWE-CVE epidemiological data")
    logger.info("="*60)
    
    all_records = []
    cwes_loaded = 0
    total_cves_loaded = 0
    
    
    cwe_list = list(valid_cwes)
    batch_size = 10  
    
    for batch_start in range(0, len(cwe_list), batch_size):
        batch_end = min(batch_start + batch_size, len(cwe_list))
        batch_cwes = cwe_list[batch_start:batch_end]
        batch_records = []
        
        for cwe_id in tqdm(batch_cwes, desc=f"Loading batch {batch_start//batch_size + 1}"):
            json_file = config.CURVES_DIR / f"cwe-{cwe_id}.json"
            
            try:
                with open(json_file) as f:
                    data = json.load(f)
                
                cve_count = 0
                for cve_id, cve_data in data.items():
                    days = cve_data.get("days", [])
                    epss_raw = cve_data.get("epss_raw", [])
                    lev = cve_data.get("lev", [])
                    
                    if not (len(days) == len(epss_raw) == len(lev)):
                        continue
                    
                    cve_count += 1
                    
                    for i in range(len(days)):
                        batch_records.append({
                            "cwe_id": cwe_id,
                            "cve_id": cve_id,
                            "date": days[i],
                            "epss": epss_raw[i],
                            "lev": lev[i]
                        })
                
                cwes_loaded += 1
                total_cves_loaded += cve_count
                        
            except Exception as e:
                logger.warning(f"Error loading CWE-{cwe_id}: {e}")
                continue
        
        all_records.extend(batch_records)
        
        # Clear memory periodically
        if len(all_records) > config.CHUNK_SIZE * 5:
            gc.collect()
    
    logger.info(f"Successfully loaded {cwes_loaded} CWEs with {total_cves_loaded:,} CVEs")
    
    
    df = pd.DataFrame(all_records)
    df['date'] = pd.to_datetime(df['date'])
    
    
    df['cwe_id'] = df['cwe_id'].astype('category')
    
    
    start_date = pd.to_datetime(config.START_DATE)
    end_date = pd.to_datetime(config.END_DATE)
    df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
    
    
    df.sort_values(['cwe_id', 'cve_id', 'date'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    logger.info(f"\nLoaded dataset statistics:")
    logger.info(f"  Total observations: {len(df):,}")
    logger.info(f"  CWE 'diseases': {df['cwe_id'].nunique()}")
    logger.info(f"  CVE 'cases': {df['cve_id'].nunique()}")
    logger.info(f"  Date range: {df['date'].min()} to {df['date'].max()}")
    logger.info(f"  Mean EPSS (exploit risk): {df['epss'].mean():.3f}")
    logger.info(f"  Mean LEV (past exploit): {df['lev'].mean():.3f}")
    
    
    cve_per_cwe = df.groupby('cwe_id')['cve_id'].nunique()
    if cve_per_cwe.min() < config.MIN_CVES_FOR_INCLUSION:
        logger.warning(f"Found CWE with less than {config.MIN_CVES_FOR_INCLUSION} CVEs after filtering!")
    
    return df, cwe_metadata



def create_weekly_risk_panel(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    
    logger.info("\n" + "="*60)
    logger.info("STEP 2: Creating weekly risk assessment panel with V3 enhancements")
    logger.info("="*60)
    
    
    df['week'] = df['date'].dt.to_period(f'W-{config.WEEK_START}').dt.to_timestamp()
    
    
    first_seen = df.groupby('cve_id')['date'].min().reset_index()
    first_seen.columns = ['cve_id', 'first_seen_date']
    first_seen['first_seen_week'] = first_seen['first_seen_date'].dt.to_period(f'W-{config.WEEK_START}').dt.to_timestamp()
    
   
    cwe_total_cves = df.groupby('cwe_id')['cve_id'].nunique().reset_index()
    cwe_total_cves.columns = ['cwe_id', 'total_unique_cves']
    
    
    df = df.merge(first_seen[['cve_id', 'first_seen_week']], on='cve_id')
    
    
    df['is_new'] = (df['week'] == df['first_seen_week']).astype(int)
    
    
    logger.info("Calculating enhanced risk metrics by week...")
    
   
    def safe_quantile(x, q=0.9):
        if len(x) > 0:
            result = x.quantile(q)
            
            return float(result) if hasattr(result, 'item') else result
        return 0.0
    
    
    agg_all = df.groupby(['cwe_id', 'week']).agg({
        'cve_id': 'nunique',
        'epss': ['mean', 'std', 'max', lambda x: safe_quantile(x, 0.9)],
        'lev': ['mean', 'std', 'max', lambda x: safe_quantile(x, 0.9)]
    }).reset_index()
    
    # Flatten columns
    agg_all.columns = ['_'.join(col).strip('_').replace('<lambda_0>', 'p90') 
                       for col in agg_all.columns]
    agg_all.rename(columns={'cve_id_nunique': 'n_all_cves'}, inplace=True)
    
    
    new_df = df[df['is_new'] == 1]
    if len(new_df) > 0:
        agg_new = new_df.groupby(['cwe_id', 'week']).agg({
            'cve_id': 'nunique',
            'epss': 'mean',
            'lev': 'mean'
        }).reset_index()
        agg_new.columns = ['cwe_id', 'week', 'n_new_cves', 'new_cve_epss', 'new_cve_lev']
        
        # V3.2: EPSS/LEV signals at debut
        new_cve_week = new_df.groupby(['cwe_id', 'week']).agg(
            new_max_epss=('epss', 'max'),
            new_p90_epss=('epss', lambda x: safe_quantile(x, 0.9)),
            new_mean_epss=('epss', 'mean'),
            new_max_lev=('lev', 'max'),
            new_mean_lev=('lev', 'mean')
        ).reset_index()
    else:
        
        agg_new = pd.DataFrame(columns=['cwe_id', 'week', 'n_new_cves', 'new_cve_epss', 'new_cve_lev'])
        new_cve_week = pd.DataFrame(columns=['cwe_id', 'week', 'new_max_epss', 'new_p90_epss', 
                                            'new_mean_epss', 'new_max_lev', 'new_mean_lev'])
    
    
    panel = agg_all.merge(agg_new, on=['cwe_id', 'week'], how='left')
    panel = panel.merge(new_cve_week, on=['cwe_id', 'week'], how='left')
    
    
    panel['n_new_cves'] = panel['n_new_cves'].fillna(0).astype(int)
    for c in ['new_cve_epss', 'new_cve_lev', 'new_max_epss', 'new_p90_epss', 
              'new_mean_epss', 'new_max_lev', 'new_mean_lev']:
        panel[c] = panel[c].fillna(0.0)
    
    
    panel = panel.merge(cwe_total_cves, on='cwe_id')
    
    
    panel.sort_values(['cwe_id', 'week'], inplace=True)
    panel.reset_index(drop=True, inplace=True)
    
    
    for span, suffix in [(4, '4'), (8, '8')]:
        
        panel[f'epss_ema{suffix}'] = panel.groupby('cwe_id')['epss_mean'].transform(
            lambda s: s.ewm(span=span, adjust=False).mean().shift(1)
        )
       
        panel[f'lev_ema{suffix}'] = panel.groupby('cwe_id')['lev_mean'].transform(
            lambda s: s.ewm(span=span, adjust=False).mean().shift(1)
        )
    
   
    for c in ['epss_ema4', 'epss_ema8', 'lev_ema4', 'lev_ema8']:
       
        col_median = panel[c].median()
        panel[c] = panel[c].fillna(col_median)
        panel[c] = panel[c].fillna(0)
    
    
    panel['_high_epss_temp'] = (panel['new_max_epss'] >= config.EPSS_HIGH_THRESHOLD).astype(int)
    for w in [4, 8]:
        
        panel[f'new_hi_epss_cnt_{w}w'] = panel.groupby('cwe_id')['_high_epss_temp'].transform(
            lambda s: s.rolling(w, min_periods=1).sum().shift(1).fillna(0)
        )
    
    panel.drop('_high_epss_temp', axis=1, inplace=True)
    
    # V3.2: Baselines per CWE (quantiles and median+MAD) 
    panel['n_new_q90_26w'] = panel.groupby('cwe_id')['n_new_cves'].transform(
        lambda s: s.rolling(26, min_periods=8).quantile(config.SPIKE_QUANTILE).shift(1).fillna(0)
    )
    
    
    def rolling_medmad_transform(s, win=26):
        m = s.rolling(win, min_periods=8).median()
        mad = (s - m).abs().rolling(win, min_periods=8).median()
        result = (m + config.SPIKE_MAD_MULTIPLIER * mad).shift(1)
        return result.fillna(0)
    
    panel['n_new_medmad_26w'] = panel.groupby('cwe_id')['n_new_cves'].transform(
        lambda s: rolling_medmad_transform(s, 26)
    )
    
    
    panel['event_base'] = (panel['n_new_cves'] > 0).astype(int)
    
    
    panel['event_spike'] = (
        (panel['n_new_cves'] > 0) & 
        (
            (panel['n_new_cves'] >= panel['n_new_q90_26w'].clip(lower=1)) |
            (panel['n_new_cves'] >= panel['n_new_medmad_26w'].clip(lower=1))
        )
    ).astype(int)
    
    panel['event_hiEPSS'] = (
        (panel['n_new_cves'] > 0) & 
        (panel['new_max_epss'] >= config.EPSS_HIGH_THRESHOLD)
    ).astype(int)
    
    
    panel['event'] = panel['event_base']
    
    
    panel['risk_velocity'] = panel.groupby('cwe_id')['epss_mean'].diff().fillna(0)
    
    
    panel['outbreak_intensity'] = panel['n_new_cves'] * panel['new_cve_epss']
    
    
    panel['cve_growth_rate'] = panel.groupby('cwe_id')['n_all_cves'].pct_change()
    panel['cve_growth_rate'] = panel['cve_growth_rate'].replace([np.inf, -np.inf], np.nan)
    panel['cve_growth_rate'] = panel['cve_growth_rate'].fillna(0)
    
    
    panel['t_idx'] = panel.groupby('cwe_id').cumcount()
    
    
    cwe_first_week = panel.groupby('cwe_id')['week'].min().reset_index()
    cwe_first_week.columns = ['cwe_id', 'cwe_first_week']
    panel = panel.merge(cwe_first_week, on='cwe_id')
    panel['cwe_maturity_weeks'] = (panel['week'] - panel['cwe_first_week']).dt.days / 7
    
    
    panel['is_landmark_candidate'] = (panel['t_idx'] % config.LANDMARK_FREQUENCY == 0)
    
    
    event_spike_prev = panel['event_spike'].mean()
    if event_spike_prev < 0.05 or event_spike_prev > 0.6:
        logger.warning(f"event_spike prevalence {event_spike_prev:.3f} outside [0.05, 0.6]. "
                      f"Consider adjusting SPIKE_QUANTILE or MAD_MULTIPLIER")
    
    
    logger.info(f"Created risk panel with {len(panel):,} rows")
    logger.info(f"CWEs tracked: {panel['cwe_id'].nunique()}")
    logger.info(f"\nEvent prevalence:")
    logger.info(f"  event_base: {panel['event_base'].mean():.3f}")
    logger.info(f"  event_spike: {panel['event_spike'].mean():.3f}")
    logger.info(f"  event_hiEPSS: {panel['event_hiEPSS'].mean():.3f}")
    logger.info(f"Mean exploitation risk (EPSS): {panel['epss_mean'].mean():.3f}")
    logger.info(f"Mean CVEs per CWE-week: {panel['n_all_cves'].mean():.1f}")
    
    return panel


# ============================================================
# STEP 3: Add Enhanced Risk Lag Features
# ============================================================
def add_risk_lag_features(panel: pd.DataFrame, config: Config) -> pd.DataFrame:
   
    logger.info("\n" + "="*60)
    logger.info("STEP 3: Adding temporal risk features with V3 enhancements")
    logger.info("="*60)
    
    # Sort for correct lagging
    panel.sort_values(['cwe_id', 'week'], inplace=True)
    panel.reset_index(drop=True, inplace=True)
    
    
    risk_features = [
        'n_new_cves', 'n_all_cves',
        'epss_mean', 'epss_std', 'epss_max', 'epss_p90',
        'lev_mean', 'lev_std', 'lev_max', 'lev_p90',
        'risk_velocity', 'outbreak_intensity', 'cve_growth_rate',
        'new_max_epss', 'new_p90_epss', 'new_mean_epss',
        'epss_ema4', 'epss_ema8', 'lev_ema4', 'lev_ema8'
    ]
    
    lag_columns_created = []
    
    
    for feature in risk_features:
        if feature not in panel.columns:
            logger.warning(f"Feature {feature} not found in panel")
            continue
        
        for lag in config.LAG_PERIODS:
            lag_col_name = f"{feature}_lag{lag}"
            
            
            panel[lag_col_name] = panel.groupby('cwe_id')[feature].shift(lag)
            
            
            panel[lag_col_name] = panel.groupby('cwe_id')[lag_col_name].ffill()
            
            
            if panel[lag_col_name].isna().any():
                if 'n_' in feature or 'event' in feature:
                    panel[lag_col_name].fillna(0, inplace=True)
                else:
                    
                    panel[lag_col_name].fillna(panel[lag_col_name].median(), inplace=True)
            
            lag_columns_created.append(lag_col_name)
    
    
    max_lag = max(config.LAG_PERIODS)
    logger.info(f"Removing first {max_lag} weeks per CWE for clean lags")
    
    
    panel['group_idx'] = panel.groupby('cwe_id').cumcount()
    panel = panel[panel['group_idx'] >= max_lag].drop('group_idx', axis=1)
    panel.reset_index(drop=True, inplace=True)
    
    
    panel['high_risk_lag1'] = ((panel.get('epss_mean_lag1', 0) > 0.5) | 
                               (panel.get('lev_mean_lag1', 0) > 0.3)).astype(int)
    
    panel['risk_increasing'] = (panel.get('risk_velocity_lag1', 0) > 0).astype(int)
    
    panel['recent_outbreak'] = ((panel.get('n_new_cves_lag1', 0) + 
                                 panel.get('n_new_cves_lag2', 0)) > 0).astype(int)
    
    
    for ev_col in ['event_base', 'event_spike', 'event_hiEPSS']:
        if ev_col in panel.columns:
            for window in [4, 8, 12]:
                col_name = f'{ev_col}_rate_{window}w'
                panel[col_name] = panel.groupby('cwe_id')[ev_col].transform(
                    lambda x: x.rolling(window, min_periods=1).mean().shift(1).fillna(0)
                )
    
   
    for window in [4, 8, 12]:
        col_name = f'epss_rolling_mean_{window}w'
        if 'epss_mean' in panel.columns:
            panel[col_name] = panel.groupby('cwe_id')['epss_mean'].transform(
                lambda x: x.rolling(window, min_periods=1).mean().shift(1).fillna(0)
            )
        
        
        col_name_lev = f'lev_rolling_mean_{window}w'
        if 'lev_mean' in panel.columns:
            panel[col_name_lev] = panel.groupby('cwe_id')['lev_mean'].transform(
                lambda x: x.rolling(window, min_periods=1).mean().shift(1).fillna(0)
            )
    
    
    low_var = []
    lag_pattern = tuple([f'_lag{l}' for l in config.LAG_PERIODS])
    for c in [col for col in panel.columns if col.endswith(lag_pattern)]:
        v = panel[c].var()
        if v is not None and v < config.MIN_VARIANCE:
            low_var.append(c)
        elif v is not None and v < config.WARN_VARIANCE:
            logger.warning(f"Low variance warning for {c}: {v:.6f}")
    
    if low_var:
        logger.info(f"Removing {len(low_var)} near-constant features")
        panel.drop(columns=low_var, inplace=True)
        lag_columns_created = [c for c in lag_columns_created if c not in low_var]
    
    logger.info(f"Created {len(lag_columns_created)} lag features after variance filtering")
    
    
    panel['t_idx'] = panel.groupby('cwe_id').cumcount()
    panel['is_landmark_candidate'] = (panel['t_idx'] % config.LANDMARK_FREQUENCY == 0)
    
    return panel



def apply_secondary_filters_per_event(panel: pd.DataFrame, config: Config) -> Dict[str, pd.DataFrame]:
   
    logger.info("\n" + "="*60)
    logger.info("STEP 4: Applying secondary filters PER EVENT TYPE")
    logger.info("="*60)
    
    event_types = ['event_base', 'event_spike', 'event_hiEPSS']
    filtered_panels = {}
    
    
    cwe_stats = panel.groupby('cwe_id').agg({
        't_idx': 'max',
        'total_unique_cves': 'first',
        'epss_mean': 'mean',
        'lev_mean': 'mean'
    }).reset_index()
    cwe_stats['n_weeks'] = cwe_stats['t_idx'] + 1
    
    
    for ev_col in event_types:
        ev_counts = panel.groupby('cwe_id')[ev_col].sum().reset_index()
        ev_counts.columns = ['cwe_id', f'{ev_col}_count']
        cwe_stats = cwe_stats.merge(ev_counts, on='cwe_id', how='left')
        cwe_stats[f'{ev_col}_rate'] = cwe_stats[f'{ev_col}_count'] / cwe_stats['n_weeks']
    
   
    for ev_col in event_types:
        
        min_events = config.MIN_EVENTS_PER_CWE_HIEPSS if 'hiEPSS' in ev_col else config.MIN_EVENTS_PER_CWE
        
        valid_cwes = cwe_stats[
            (cwe_stats['n_weeks'] >= config.MIN_WEEKS_PER_CWE) &
            (cwe_stats[f'{ev_col}_count'] >= min_events)
        ]['cwe_id'].values
        
        filtered_panel = panel[panel['cwe_id'].isin(valid_cwes)].copy()
        
        
        filtered_panel.reset_index(drop=True, inplace=True)
        
        
        if len(filtered_panel) == 0:
            logger.warning(f"{ev_col}: No CWEs meet the filtering criteria")
            logger.warning(f"  Min weeks: {config.MIN_WEEKS_PER_CWE}, Min events: {min_events}")
        else:
            logger.info(f"\n{ev_col}:")
            logger.info(f"  CWEs retained: {len(valid_cwes)}/{panel['cwe_id'].nunique()}")
            if len(valid_cwes) > 0:
                retained_stats = cwe_stats[cwe_stats['cwe_id'].isin(valid_cwes)]
                logger.info(f"  Mean events per CWE: {retained_stats[f'{ev_col}_count'].mean():.1f}")
                logger.info(f"  Mean event rate: {retained_stats[f'{ev_col}_rate'].mean():.3f}")
        
        filtered_panels[ev_col] = filtered_panel
    
    return filtered_panels



def create_counting_process_risk(panel: pd.DataFrame, config: Config, 
                                event_col: str = 'event_spike') -> pd.DataFrame:
   
    logger.info("\n" + "="*60)
    logger.info(f"STEP 5: Creating counting process for risk modeling (event={event_col})")
    logger.info("="*60)
    
    
    if len(panel) == 0:
        logger.warning(f"Empty panel for {event_col}, returning empty counting process")
        return pd.DataFrame()
    
    
    
    if event_col not in panel.columns:
        logger.error(f"Event column '{event_col}' not found in panel!")
        raise ValueError(f"Event column '{event_col}' not found")
    
    cp = panel.copy()
    
    
    cp.reset_index(drop=True, inplace=True)
    
    
    cp['start'] = cp['t_idx'].astype(float)
    cp['stop'] = cp['t_idx'].astype(float) + 1.0
    
   
    base_cols = ['cwe_id', 'week', 'start', 'stop', event_col, 't_idx', 
                 'cwe_maturity_weeks', 'is_landmark_candidate']
    
   
    lag_cols = [col for col in cp.columns if 'lag' in col]
    
    
    rolling_cols = [col for col in cp.columns if f'{event_col}_rate_' in col]
    
    
    general_rolling = [col for col in cp.columns if 'epss_rolling_mean_' in col]
    
    
    risk_cols = ['risk_increasing', 'recent_outbreak', 'high_risk_lag1']
    
    
    v3_cols = [c for c in cp.columns if 'new_hi_epss_cnt_' in c]
    
   
    keep_cols = base_cols + lag_cols + rolling_cols + general_rolling + risk_cols + v3_cols
    keep_cols = list(dict.fromkeys([c for c in keep_cols if c in cp.columns]))
    cp = cp[keep_cols]
    
    
    cp.rename(columns={event_col: 'event'}, inplace=True)
    
    
    numeric_cols = cp.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col not in ['cwe_id', 'week']:
            
            cp[col] = cp[col].replace([np.inf, -np.inf], np.nan)
            
            
            if col in ['event'] or col.endswith('_indicator') or col in risk_cols:
                cp[col] = cp[col].fillna(0)
            elif 'lag' in col or 'rolling' in col or 'rate_' in col:
                cp[col] = cp[col].fillna(cp[col].median())
            
            
            if col not in ['start', 'stop', 'event', 't_idx']:
                q01 = cp[col].quantile(0.01)
                q99 = cp[col].quantile(0.99)
                if not pd.isna(q01) and not pd.isna(q99) and q01 != q99:
                    cp[col] = cp[col].clip(lower=q01, upper=q99)
    
   
    nan_cols = cp.columns[cp.isna().any()].tolist()
    if nan_cols:
        logger.warning(f"Remaining NaN in columns: {nan_cols}")
        cp = cp.fillna(0)
    
    
    n_base = 8  
    logger.info(f"Counting process shape: {cp.shape}")
    logger.info(f"Event type: {event_col}")
    logger.info(f"Event prevalence: {cp['event'].mean():.3f}")
    logger.info(f"Total features: {len(cp.columns) - n_base}")
    logger.info(f"  Lag features: {len(lag_cols)}")
    logger.info(f"  Event-specific rates: {len(rolling_cols)}")
    logger.info(f"  General rolling: {len(general_rolling)}")
    logger.info(f"  Risk indicators: {len([c for c in risk_cols if c in cp.columns])}")
    
    return cp



def create_episode_dataset_risk(panel: pd.DataFrame, config: Config, 
                               event_col: str = 'event_spike') -> pd.DataFrame:
    """Create episode-level dataset with improved efficiency and index handling."""
    logger.info("\n" + "="*60)
    logger.info(f"STEP 6: Creating episode dataset for survival analysis (event={event_col})")
    logger.info("="*60)
    
    
    if event_col not in panel.columns:
        logger.error(f"Event column '{event_col}' not found in panel!")
        raise ValueError(f"Event column '{event_col}' not found")
    
   
    if len(panel) == 0:
        logger.warning(f"Empty panel for {event_col}, returning empty episode dataset")
        return pd.DataFrame()
    
    episodes = []
    
    
    for cwe_id in tqdm(panel['cwe_id'].unique(), desc=f"Creating risk episodes ({event_col})"):
        cwe_data = panel[panel['cwe_id'] == cwe_id].sort_values('week').reset_index(drop=True)
        
        if len(cwe_data) == 0:
            continue
            
        
        event_indices = cwe_data[cwe_data[event_col] == 1]['t_idx'].values
        
        if len(event_indices) == 0:
            
            episode = create_episode_record(
                cwe_id, 0, 0, len(cwe_data) - 1, 
                cwe_data.iloc[0], cwe_data, False, event_col
            )
            if episode:
                episodes.append(episode)
        else:
            
            start_idx = 0
            
            for episode_num, event_idx in enumerate(event_indices):
                if event_idx > start_idx:
                    
                    start_row = cwe_data[cwe_data['t_idx'] == start_idx]
                    if len(start_row) > 0:
                        episode = create_episode_record(
                            cwe_id, episode_num, start_idx, event_idx,
                            start_row.iloc[0], cwe_data, True, event_col
                        )
                        if episode:
                            episodes.append(episode)
                
                start_idx = event_idx + 1
            
            
            if start_idx < len(cwe_data):
                start_row = cwe_data[cwe_data['t_idx'] == start_idx]
                if len(start_row) > 0:
                    episode = create_episode_record(
                        cwe_id, len(event_indices), start_idx, len(cwe_data) - 1,
                        start_row.iloc[0], cwe_data, False, event_col
                    )
                    if episode:
                        episodes.append(episode)
    
    
    if len(episodes) == 0:
        logger.warning(f"No episodes created for {event_col}, returning empty dataset")
        return pd.DataFrame()
    
    
    episode_df = pd.DataFrame(episodes)
    
    
    panel_weeks = panel.groupby(['cwe_id', 't_idx'])['week'].first().reset_index()
    
    if len(panel_weeks) > 0:
        episode_df = episode_df.merge(
            panel_weeks.rename(columns={'t_idx': 'start_idx', 'week': 'episode_week'}),
            on=['cwe_id', 'start_idx'],
            how='left'
        )
    
    
    if 'duration' in episode_df.columns:
        episode_df = episode_df[episode_df['duration'] >= config.MIN_EPISODE_LENGTH]
    
    
    episode_df.reset_index(drop=True, inplace=True)
    
    
    if len(episode_df) > 0:
        logger.info(f"Created {len(episode_df):,} risk episodes for {event_col}")
        logger.info(f"Episodes with events: {episode_df['event'].sum():,} ({episode_df['event'].mean():.3f})")
        logger.info(f"Mean time between events: {episode_df['duration'].mean():.1f} weeks")
        logger.info(f"Median time between events: {episode_df['duration'].median():.1f} weeks")
        
        
        logger.info(f"\nEpisode duration distribution:")
        for percentile in [25, 50, 75, 90, 95]:
            value = episode_df['duration'].quantile(percentile/100)
            logger.info(f"  P{percentile}: {value:.1f} weeks")
    else:
        logger.warning(f"No episodes remaining after filtering for {event_col}")
    
    return episode_df


def create_episode_record(cwe_id, episode_id, start_idx, stop_idx, 
                          start_row, cwe_data, has_event, event_col):
    """Create single episode record with comprehensive risk features."""
   
    episode = {
        'cwe_id': cwe_id,
        'episode_id': episode_id,
        'start_idx': int(start_idx),
        'stop_idx': int(stop_idx),
        'duration': int(stop_idx - start_idx),
        'event': int(has_event)
    }
    
    
    if len(start_row) == 0:
        return None
    
    
    lag_cols = [col for col in start_row.index if 'lag' in col]
    for col in lag_cols:
        col_name = f"{col}_start"
        episode[col_name] = start_row[col]
    
    
    rolling_cols = [col for col in start_row.index if f'{event_col}_rate_' in col]
    for col in rolling_cols:
        col_name = f"{col}_start"
        episode[col_name] = start_row[col]
    
    
    general_rolling = [col for col in start_row.index if 'epss_rolling_mean_' in col]
    for col in general_rolling:
        col_name = f"{col}_start"
        episode[col_name] = start_row[col]
    
    
    for col in ['risk_increasing', 'recent_outbreak', 'high_risk_lag1']:
        if col in start_row.index:
            col_name = f"{col}_start"
            episode[col_name] = start_row[col]
    
    
    for col in start_row.index:
        if 'new_hi_epss_cnt_' in col:
            col_name = f"{col}_start"
            episode[col_name] = start_row[col]
    
   
    if 'cwe_maturity_weeks' in start_row.index:
        episode['maturity_at_start'] = start_row['cwe_maturity_weeks']
    
    
    episode_data = cwe_data[(cwe_data['t_idx'] >= start_idx) & 
                            (cwe_data['t_idx'] <= stop_idx)]
    
    if len(episode_data) > 0:
        
        if 'epss_mean' in episode_data.columns:
            episode['epss_trend_episode'] = episode_data['epss_mean'].iloc[-1] - episode_data['epss_mean'].iloc[0]
        
        
        if 'epss_max' in episode_data.columns:
            episode['max_risk_episode'] = episode_data['epss_max'].max()
    
    return episode



def create_landmark_dataset(cp_df: pd.DataFrame, config: Config, 
                           event_col: str = 'event') -> pd.DataFrame:
    
    logger.info("\n" + "="*60)
    logger.info(f"STEP 7: Creating landmark dataset with quiet periods (event={event_col})")
    logger.info("="*60)
    
   
    if len(cp_df) == 0:
        logger.warning(f"Empty counting process dataframe for {event_col}, returning empty landmark dataset")
        return pd.DataFrame()
    
    
    cp_df = cp_df.sort_values(['cwe_id', 't_idx']).reset_index(drop=True)
    quiet_w = config.LANDMARK_BUFFER_WEEKS
    
    
    cp_df['recent_events_buffer'] = cp_df.groupby('cwe_id')[event_col].transform(
        lambda x: x.rolling(quiet_w, min_periods=quiet_w).sum()
    ).fillna(quiet_w)
    
    
    landmark_points = cp_df[
        (cp_df['is_landmark_candidate'] == True) &
        (cp_df['recent_events_buffer'] == 0)
    ].reset_index(drop=True)
    
    logger.info(f"Found {len(landmark_points)} quiet landmark points (no events in past {quiet_w} weeks)")
    
    if len(landmark_points) == 0:
        logger.warning(f"No quiet landmark points found for {event_col}, returning empty dataset")
        return pd.DataFrame()
    
    landmarks = []
    
    for _, landmark_row in tqdm(landmark_points.iterrows(), 
                                total=len(landmark_points),
                                desc="Creating quiet landmarks"):
        cwe_id = landmark_row['cwe_id']
        landmark_t = landmark_row['t_idx']
        landmark_week = landmark_row['week']
        
        
        cwe_history = cp_df[(cp_df['cwe_id'] == cwe_id) & 
                           (cp_df['t_idx'] <= landmark_t)]
        cwe_future = cp_df[(cp_df['cwe_id'] == cwe_id) & 
                          (cp_df['t_idx'] > landmark_t)]
        
        
        last_event_idx = cwe_history[cwe_history[event_col] == 1]['t_idx'].max()
        if pd.notna(last_event_idx):
            time_since_last_event = landmark_t - last_event_idx
        else:
            time_since_last_event = landmark_t
        
        
        base_record = {
            'cwe_id': cwe_id,
            'landmark_t': landmark_t,
            'landmark_week': landmark_week,
            'time_since_last_event': time_since_last_event
        }
        
       
        for window in [4, 8, 12]:
            recent_history = cwe_history[cwe_history['t_idx'] > landmark_t - window]
            n_events = recent_history[event_col].sum() if len(recent_history) > 0 else 0
            base_record[f'n_events_recent_{window}w'] = n_events
        
        
        for col in landmark_row.index:
            if col not in base_record and col not in ['cwe_id', 'week', 't_idx', event_col, 'recent_events_buffer']:
                if 'lag' in col or 'rolling' in col or 'rate_' in col or col in ['risk_increasing', 'recent_outbreak', 'high_risk_lag1']:
                    base_record[col] = landmark_row[col]
        
        
        for k in config.RISK_HORIZONS:
            horizon_data = cwe_future[cwe_future['t_idx'] <= landmark_t + k]
            
            landmark_record = base_record.copy()
            landmark_record['horizon_k'] = k
            landmark_record['event_in_horizon'] = int(horizon_data[event_col].sum() > 0) if len(horizon_data) > 0 else np.nan
            landmark_record['n_events_in_horizon'] = horizon_data[event_col].sum() if len(horizon_data) > 0 else 0
            landmark_record['follow_up_weeks'] = min(len(cwe_future), k)
            landmark_record['censored'] = len(cwe_future) < k
            
            landmarks.append(landmark_record)
    
    if len(landmarks) == 0:
        logger.warning(f"No landmarks created for {event_col}, returning empty dataset")
        return pd.DataFrame()
    
    landmark_df = pd.DataFrame(landmarks)
    
   
    landmark_df.reset_index(drop=True, inplace=True)
    
    logger.info(f"Created {len(landmark_df):,} landmark observations")
    logger.info(f"Unique landmarks: {landmark_df[['cwe_id', 'landmark_t']].drop_duplicates().shape[0]}")
    logger.info(f"Censored observations: {landmark_df['censored'].sum():,} ({landmark_df['censored'].mean()*100:.1f}%)")
    
    
    logger.info(f"\nEvent rates by prediction horizon:")
    for k in config.RISK_HORIZONS:
        k_data = landmark_df[landmark_df['horizon_k'] == k]
        if len(k_data) > 0:
            event_rate = k_data['event_in_horizon'].mean()
            logger.info(f"  {k:3d} weeks: {event_rate:.3f}")
    
    return landmark_df



def save_risk_datasets(ts_df: pd.DataFrame, panel: pd.DataFrame, 
                      cp_datasets: Dict, episode_datasets: Dict, 
                      landmark_datasets: Dict, config: Config, cwe_metadata: Dict):
    """Save all datasets with comprehensive metadata."""
    logger.info("\n" + "="*60)
    logger.info("STEP 8: Saving risk scoring datasets")
    logger.info("="*60)
    
    
    ts_path = config.OUTPUT_DIR / "timeseries_risk.feather"
    ts_df.to_feather(ts_path)
    logger.info(f"Saved time series to {ts_path}")
    
    
    panel_path = config.OUTPUT_DIR / "weekly_panel_risk.feather"
    panel.to_feather(panel_path)
    logger.info(f"Saved weekly panel to {panel_path}")
    
    
    for event_type, cp_df in cp_datasets.items():
        if len(cp_df) > 0:
            cp_path = config.OUTPUT_DIR / f"cp_risk_{event_type}.feather"
            cp_df.to_feather(cp_path)
            logger.info(f"Saved counting process ({event_type}) to {cp_path}")
        else:
            logger.warning(f"Skipping save for empty counting process ({event_type})")
    
    
    for event_type, episode_df in episode_datasets.items():
        if len(episode_df) > 0:
            episode_path = config.OUTPUT_DIR / f"episode_risk_{event_type}.feather"
            episode_df.to_feather(episode_path)
            logger.info(f"Saved episode dataset ({event_type}) to {episode_path}")
        else:
            logger.warning(f"Skipping save for empty episode dataset ({event_type})")
    
    
    for event_type, landmark_df in landmark_datasets.items():
        if len(landmark_df) > 0:
            landmark_path = config.OUTPUT_DIR / f"landmark_risk_{event_type}.feather"
            landmark_df.to_feather(landmark_path)
            logger.info(f"Saved landmark dataset ({event_type}) to {landmark_path}")
        else:
            logger.warning(f"Skipping save for empty landmark dataset ({event_type})")
    
    
    total_cves_in_data = ts_df['cve_id'].nunique()
    cves_per_cwe = ts_df.groupby('cwe_id')['cve_id'].nunique()
    
    
    metadata = {
        "creation_date": pd.Timestamp.now().isoformat(),
        "version": "V3",
        "purpose": "CWE Risk Scoring - Robust High-Volume Epidemiological Model",
        "primary_constraint": f"Only CWEs with >= {config.MIN_CVES_FOR_INCLUSION} CVEs included",
        "interpretation": {
            "cwe": "Disease type (vulnerability class)",
            "cve": "Disease case (specific vulnerability)",
            "epss": "Probability of exploitation in next 30 days",
            "lev": "Probability of having been exploited in past 30 days",
            "event_base": "Any new CVE occurrence",
            "event_spike": f"Spike above CWE baseline (Q{config.SPIKE_QUANTILE} or median+{config.SPIKE_MAD_MULTIPLIER}*MAD)",
            "event_hiEPSS": f"New CVE with EPSS >= {config.EPSS_HIGH_THRESHOLD}",
            "risk_score": "Probability of event in next K weeks"
        },
        "config": {
            "start_date": config.START_DATE,
            "end_date": config.END_DATE,
            "min_cves_for_inclusion": config.MIN_CVES_FOR_INCLUSION,
            "min_weeks_per_cwe": config.MIN_WEEKS_PER_CWE,
            "min_events_per_cwe": config.MIN_EVENTS_PER_CWE,
            "min_events_per_cwe_hiepss": config.MIN_EVENTS_PER_CWE_HIEPSS,
            "epss_high_threshold": config.EPSS_HIGH_THRESHOLD,
            "spike_quantile": config.SPIKE_QUANTILE,
            "spike_mad_multiplier": config.SPIKE_MAD_MULTIPLIER,
            "landmark_buffer_weeks": config.LANDMARK_BUFFER_WEEKS,
            "landmark_frequency": config.LANDMARK_FREQUENCY,
            "min_variance": config.MIN_VARIANCE,
            "lag_periods": config.LAG_PERIODS,
            "risk_horizons": config.RISK_HORIZONS,
            "primary_horizon": config.PRIMARY_HORIZON
        },
        "statistics": {
            "n_cwes": panel['cwe_id'].nunique(),
            "n_cves_total": total_cves_in_data,
            "mean_cves_per_cwe": float(cves_per_cwe.mean()),
            "median_cves_per_cwe": float(cves_per_cwe.median()),
            "min_cves_per_cwe": int(cves_per_cwe.min()),
            "max_cves_per_cwe": int(cves_per_cwe.max()),
            "n_observations": len(panel),
            "event_prevalence": {
                "base": float(panel['event_base'].mean()),
                "spike": float(panel['event_spike'].mean()),
                "hiEPSS": float(panel['event_hiEPSS'].mean())
            },
            "mean_epss": float(panel['epss_mean'].mean()),
            "mean_lev": float(panel['lev_mean'].mean()),
            "high_risk_cwes": int((panel.groupby('cwe_id')['epss_mean'].mean() > 0.5).sum())
        },
        "v3_improvements": {
            "memory_management": "Chunked processing for large datasets",
            "index_handling": "Consistent reset_index throughout",
            "error_handling": "Robust handling of edge cases",
            "performance": "Vectorized operations where possible",
            "data_validation": "Additional checks at each step"
        }
    }
    
    metadata_path = config.OUTPUT_DIR / "risk_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    logger.info(f"Saved metadata to {metadata_path}")



def prepare_risk_data():
   
    
    
    config = Config()
    config.validate()
    
    
    valid_cwes, cwe_metadata = prefilter_cwes_by_cve_count(config)
    
    if not valid_cwes:
        logger.error(f"No CWEs found with >= {config.MIN_CVES_FOR_INCLUSION} CVEs!")
        return None
    
    
    ts_df, cwe_metadata = load_filtered_timeseries(config, valid_cwes, cwe_metadata)
    
    
    panel = create_weekly_risk_panel(ts_df, config)
    
    
    panel = add_risk_lag_features(panel, config)
    
    
    filtered_panels = apply_secondary_filters_per_event(panel, config)
    
    
    cp_datasets = {}
    for event_type in ['base', 'spike', 'hiEPSS']:
        event_col = f'event_{event_type}'
        filtered_panel = filtered_panels[event_col]
        
        if len(filtered_panel) > 0:
            cp_datasets[event_type] = create_counting_process_risk(
                filtered_panel, config, event_col=event_col
            )
        else:
            logger.warning(f"Skipping counting process for {event_type} - empty panel")
            cp_datasets[event_type] = pd.DataFrame()
    
    
    episode_datasets = {}
    for event_type in ['base', 'spike', 'hiEPSS']:
        event_col = f'event_{event_type}'
        filtered_panel = filtered_panels[event_col]
        
        if len(filtered_panel) > 0:
            episode_datasets[event_type] = create_episode_dataset_risk(
                filtered_panel, config, event_col=event_col
            )
        else:
            logger.warning(f"Skipping episode dataset for {event_type} - empty panel")
            episode_datasets[event_type] = pd.DataFrame()
    
   
    landmark_datasets = {}
    for event_type in ['base', 'spike', 'hiEPSS']:
        if len(cp_datasets[event_type]) > 0:
            landmark_datasets[event_type] = create_landmark_dataset(
                cp_datasets[event_type], config, event_col='event'
            )
        else:
            logger.warning(f"Skipping landmark dataset for {event_type} - empty counting process")
            landmark_datasets[event_type] = pd.DataFrame()
    
    
    save_risk_datasets(ts_df, panel, cp_datasets, episode_datasets, 
                      landmark_datasets, config, cwe_metadata)
    
    return {
        'ts_df': ts_df,
        'panel': panel,
        'cp_datasets': cp_datasets,
        'episode_datasets': episode_datasets,
        'landmark_datasets': landmark_datasets,
        'metadata': cwe_metadata
    }


if __name__ == "__main__":
    prepare_risk_data()