#!/usr/bin/env python3
"""
CVE Exploitation Risk Assessment with CWE Clustering
Version 3
"""

import numpy as np
import pandas as pd
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import joblib
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import lightgbm as lgb
from lifelines.utils import concordance_index
import matplotlib.pyplot as plt


from survival_framework import (
    Config, CVERecord, PersonPeriodFormatter,
    DiscreteTimeHazardModel, MixtureCureModel,
    SurvivalAnalysisPipeline
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


def compute_cwe_risk_scores_standalone(cves: List[CVERecord], 
                                       observation_end: pd.Timestamp) -> Dict[str, float]:
    
    cwe_epss_values = {}
    
    for cve in cves:
        
        if hasattr(cve, 'epss_history') and cve.epss_history:
            valid_epss = [
                epss for date, epss in cve.epss_history.items()
                if date <= observation_end
            ]
            
            if valid_epss and hasattr(cve, 'cwe_id'):
                if cve.cwe_id not in cwe_epss_values:
                    cwe_epss_values[cve.cwe_id] = []
                cwe_epss_values[cve.cwe_id].extend(valid_epss)
    
    
    cwe_risk_scores = {}
    for cwe_id, epss_list in cwe_epss_values.items():
        if epss_list:
            cwe_risk_scores[cwe_id] = np.mean(epss_list)
        else:
            cwe_risk_scores[cwe_id] = np.nan
    
    return cwe_risk_scores



@dataclass
class CWEClusterConfig:
    """Configuration for CWE clustering based on comprehensive taxonomy"""
    
    clusters: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        'memory_corruption': {
            'name': 'Memory Corruption and Buffer Management',
            'cwes': ['119', '120', '121', '122', '123', '124', '125', '126', '127', '131', 
                    '415', '416', '476', '562', '587', '590', '680', '761', '762', '763', 
                    '786', '787', '788', '805', '806', '822', '823', '824', '825', '1260', '1284'],
            'risk_weight': 1.0,
            'description': 'Buffer overflows, use-after-free, null pointer dereferences'
        },
        
        'injection': {
            'name': 'Injection and Code Execution',
            'cwes': ['74', '75', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', 
                    '87', '88', '89', '90', '91', '93', '94', '95', '96', '97', '98', '99', 
                    '113', '117', '470', '471', '564', '610', '643', '652', '917', '943', '1336'],
            'risk_weight': 1.0,
            'description': 'SQL injection, command injection, XSS, and code execution'
        },
        
        'authentication': {
            'name': 'Authentication and Identity Management',
            'cwes': ['287', '288', '290', '294', '302', '305', '306', '307', '309', '384', 
                    '521', '522', '613', '614', '639', '640', '798', '947', '1390', '1391', 
                    '1392', '1393'],
            'risk_weight': 1.0,
            'description': 'Authentication bypasses, weak authentication mechanisms'
        },
        
        'authorization': {
            'name': 'Authorization and Access Control',
            'cwes': ['250', '266', '268', '269', '270', '271', '272', '273', '274', '280', 
                    '284', '285', '352', '441', '566', '732', '862', '863', '918', '1198'],
            'risk_weight': 1.0,
            'description': 'Privilege escalation, CSRF, SSRF, missing authorization'
        },
        
        'cryptographic': {
            'name': 'Cryptographic Weaknesses',
            'cwes': ['261', '310', '311', '312', '313', '314', '315', '316', '317', '318', 
                    '319', '320', '321', '322', '323', '324', '325', '326', '327', '328', 
                    '329', '330', '331', '332', '333', '334', '335', '336', '337', '338', 
                    '339', '340', '347', '523', '757', '759', '760', '916', '1204', '1240', '1241'],
            'risk_weight': 1.0,
            'description': 'Weak crypto, insufficient randomness, key management'
        },
        
        'input_validation': {
            'name': 'Input Validation and Data Type Errors',
            'cwes': ['20', '105', '106', '108', '109', '112', '116', '129', '130', '138', 
                    '159', '162', '164', '170', '172', '173', '174', '176', '177', '178', 
                    '179', '180', '181', '183', '184', '190', '191', '193', '197', '240', 
                    '606', '622', '704', '754', '791', '843', '1173', '1174', '1285', 
                    '1286', '1287', '1288'],
            'risk_weight': 1.0,
            'description': 'Input validation, integer overflows, type confusion'
        },
        
        'path_traversal': {
            'name': 'Path Traversal and File System',
            'cwes': ['22', '23', '24', '25', '26', '27', '28', '29', '30', '31', '32', 
                    '33', '34', '35', '36', '37', '38', '39', '40', '59', '73', '363', 
                    '367', '368', '434', '494', '552', '646', '698', '829'],
            'risk_weight': 1.0,
            'description': 'Directory traversal, path manipulation, file operations'
        },
        
        'web_specific': {
            'name': 'Web Application Specific',
            'cwes': ['295', '296', '297', '298', '299', '370', '444', '451', '502', '527', 
                    '528', '529', '530', '539', '565', '599', '601', '611', '644', '776', 
                    '827', '1004', '1021', '1030', '1034', '1275'],
            'risk_weight': 1.0,
            'description': 'Open redirects, XXE, deserialization, web protocols'
        },
        
        'concurrency': {
            'name': 'Concurrency and Synchronization',
            'cwes': ['362', '364', '366', '385', '386', '421', '479', '543', '557', '567', 
                    '662', '663', '667', '689', '820', '821', '833', '1058', '1096', '1298', '1322'],
            'risk_weight': 1.0,
            'description': 'Race conditions, TOCTOU, deadlocks, thread safety'
        },
        
        'information_disclosure': {
            'name': 'Information Disclosure',
            'cwes': ['200', '201', '202', '203', '204', '205', '206', '208', '209', '210', 
                    '211', '212', '213', '214', '215', '359', '497', '514', '532', '538', 
                    '540', '546', '548', '612', '615', '1230', '1255', '1300'],
            'risk_weight': 1.0,
            'description': 'Error messages, debug info, timing side-channels'
        },
        
        'resource_management': {
            'name': 'Resource Management',
            'cwes': ['400', '401', '404', '770', '771', '772', '773', '774', '775', '776', 
                    '777', '778', '779', '789', '1416'],
            'risk_weight': 1.0,
            'description': 'Resource exhaustion, memory leaks, DoS'
        },
        
        'session_management': {
            'name': 'Session Management',
            'cwes': ['256', '259', '382', '383', '488', '539', '565', '613', '614', '784', 
                    '1018', '1275'],
            'risk_weight': 1.0,
            'description': 'Session fixation, insufficient expiration, cookie security'
        },
        
        'error_handling': {
            'name': 'Error Handling',
            'cwes': ['388', '389', '390', '391', '392', '393', '394', '395', '396', '397', 
                    '544', '746', '1118', '1167'],
            'risk_weight': 1.0,
            'description': 'Missing error handling, unchecked conditions'
        },
        
        'configuration': {
            'name': 'Configuration and Deployment',
            'cwes': ['16', '255', '269', '270', '271', '272', '273', '274', '276', '453', 
                    '454', '455', '456', '459', '665', '732', '909', '933', '1032', '1051', 
                    '1052', '1188', '1349', '1392', '1393', '1419'],
            'risk_weight': 1.0,
            'description': 'Misconfigurations, default credentials, insecure defaults'
        },
        
        'business_logic': {
            'name': 'Business Logic and Design',
            'cwes': ['283', '301', '434', '441', '450', '451', '501', '639', '640', '650', 
                    '657', '676', '691', '693', '696', '708', '749', '782', '826', '837', 
                    '840', '841', '1364', '1397', '1398', '1400'],
            'risk_weight': 1.0,
            'description': 'Trust boundary violations, workflow failures, design issues'
        }
    })
    
   
    default_cluster: str = 'business_logic'
    
    
    min_cves_per_cluster: int = 50
    
   
    use_cluster_features: bool = True
    
    
    use_hierarchical: bool = True


class ClusteredSurvivalAnalysis:
    
    
    def __init__(self, config: Config, cluster_config: CWEClusterConfig):
        self.config = config
        self.cluster_config = cluster_config
        self.cluster_models = {}
        self.cluster_metrics = {}
        self.cwe_to_cluster_map = self._build_cwe_mapping()
        
    def _build_cwe_mapping(self) -> Dict[str, str]:
        
        mapping = {}
        for cluster_name, cluster_info in self.cluster_config.clusters.items():
            for cwe in cluster_info['cwes']:
                mapping[cwe] = cluster_name
        return mapping
    
    def assign_clusters(self, cves: List[CVERecord]) -> pd.DataFrame:
        
        records = []
        cluster_counts = {name: 0 for name in self.cluster_config.clusters.keys()}
        
        for cve in cves:
            
            cwe_num = cve.cwe_id.replace('cwe-', '').replace('CWE-', '').split('-')[0]
            
            
            cluster = self.cwe_to_cluster_map.get(cwe_num, self.cluster_config.default_cluster)
            cluster_counts[cluster] += 1
            
            records.append({
                'cve_id': cve.cve_id,
                'cwe_id': cve.cwe_id,
                'cluster': cluster,
                'cluster_risk_weight': self.cluster_config.clusters[cluster]['risk_weight']
            })
        
        df = pd.DataFrame(records)
        
        
        logger.info("CVE distribution across clusters:")
        for cluster, count in cluster_counts.items():
            pct = 100 * count / len(cves) if cves else 0
            logger.info(f"  {cluster}: {count} ({pct:.1f}%)")
        
        return df
    
    def create_cluster_features(self, df: pd.DataFrame, cluster_name: str) -> pd.DataFrame:
        
        cluster_info = self.cluster_config.clusters[cluster_name]
        
        
        df['cluster_risk_weight'] = cluster_info['risk_weight']
        
        
        if cluster_name == 'memory_corruption':
            df['is_heap_related'] = df['cwe_id'].apply(
                lambda x: 1 if any(s in str(x) for s in ['122', '415', '416']) else 0
            )
            df['is_stack_related'] = df['cwe_id'].apply(
                lambda x: 1 if any(s in str(x) for s in ['121', '787', '805']) else 0
            )
            
        
        elif cluster_name == 'injection':
            df['is_sql_injection'] = df['cwe_id'].apply(lambda x: 1 if '89' in str(x) else 0)
            df['is_command_injection'] = df['cwe_id'].apply(lambda x: 1 if '78' in str(x) else 0)
            df['is_xss'] = df['cwe_id'].apply(
                lambda x: 1 if any(s in str(x) for s in ['79', '80', '81']) else 0
            )
            
       
        elif cluster_name == 'authentication':
            df['has_password_issue'] = df['cwe_id'].apply(
                lambda x: 1 if any(s in str(x) for s in ['521', '798', '307']) else 0
            )
            
        
        elif cluster_name == 'web_specific':
            df['is_deserialization'] = df['cwe_id'].apply(lambda x: 1 if '502' in str(x) else 0)
            df['is_xxe'] = df['cwe_id'].apply(lambda x: 1 if '611' in str(x) else 0)
            
        return df
    
    def train_cluster_model(self, cluster_name: str, cluster_df: pd.DataFrame, 
                           feature_cols: List[str]) -> Dict:
        
        
        
        
        if self.cluster_config.use_cluster_features:
            cluster_df = self.create_cluster_features(cluster_df, cluster_name)
            
            
            cluster_specific_features = [col for col in cluster_df.columns 
                                        if col.startswith('is_') or col.startswith('has_')]
            
            cluster_specific_features = [f for f in cluster_specific_features if f not in feature_cols]
            feature_cols = feature_cols + cluster_specific_features + ['cluster_risk_weight']
        
        
        train_end = pd.to_datetime(self.config.train_end)
        val_end = pd.to_datetime(self.config.val_end)
        
        train_df = cluster_df[cluster_df['observation_date'] < train_end]
        val_df = cluster_df[(cluster_df['observation_date'] >= train_end) & 
                           (cluster_df['observation_date'] < val_end)]
        test_df = cluster_df[cluster_df['observation_date'] >= val_end]
        
       
        min_samples_needed = 100
        if len(train_df) < min_samples_needed:
            logger.warning(f"  Insufficient training data for {cluster_name}: {len(train_df)} samples (need {min_samples_needed})")
            return None
        
        if train_df['event'].sum() < 5:
            logger.warning(f"  Too few events in training data for {cluster_name}: {train_df['event'].sum()} events")
            return None
        
        
        if self.config.use_cure_model:
            model = MixtureCureModel(self.config)
        else:
            model = DiscreteTimeHazardModel(self.config)
        
        
        available_features = [f for f in feature_cols if f in train_df.columns]
        
        model.fit(train_df, available_features)
        
        
        if len(val_df) > 10 and self.config.use_calibration:
            try:
                
                val_df_sorted = val_df.sort_values('observation_date')
                
                if isinstance(model, MixtureCureModel):
                    if val_df['event'].sum() > 0:
                        model.fit_calibrator(val_df_sorted)
                    else:
                        logger.warning(f"  No events in validation set for {cluster_name}, skipping calibration")
                else:
                    model.fit_calibrator(val_df_sorted, val_df_sorted['event'])
            except Exception as e:
                logger.warning(f"  Calibration failed for {cluster_name}: {e}")
        
        
        metrics = {}
        if len(test_df) > 10 and test_df['event'].sum() > 0:
            try:
                if isinstance(model, MixtureCureModel):
                    if hasattr(model, 'latency_model') and model.latency_model is not None:
                        hazards = model.latency_model.predict_hazard(test_df, calibrated=self.config.use_calibration)
                    else:
                        logger.warning(f"  No latency model for {cluster_name}, skipping evaluation")
                        return None
                else:
                    hazards = model.predict_hazard(test_df, calibrated=self.config.use_calibration)
                
                y_true = test_df['event'].values
                
               
                if len(hazards) > 0 and not np.all(np.isnan(hazards)):
                    metrics['auc'] = roc_auc_score(y_true, hazards) if y_true.sum() > 0 and y_true.sum() < len(y_true) else np.nan
                    metrics['prauc'] = average_precision_score(y_true, hazards) if y_true.sum() > 0 else np.nan
                    metrics['brier'] = brier_score_loss(y_true, hazards)
                    metrics['c_index'] = self._calculate_c_index(test_df, hazards)
                    metrics['n_events'] = int(y_true.sum())
                    metrics['n_samples'] = len(test_df)
                    
                    logger.info(f"  Test metrics - AUC: {metrics.get('auc', np.nan):.3f}, C-index: {metrics.get('c_index', np.nan):.3f}")
                else:
                    logger.warning(f"  Invalid predictions for {cluster_name}, skipping metrics")
                    
            except Exception as e:
                logger.warning(f"  Evaluation failed for {cluster_name}: {e}")
                metrics = {'error': str(e)}
        else:
            logger.warning(f"  Insufficient test data for {cluster_name}: {len(test_df)} samples, {test_df['event'].sum() if len(test_df) > 0 else 0} events")
        
        return {
            'model': model,
            'features': available_features,
            'metrics': metrics,
            'n_train': len(train_df),
            'n_val': len(val_df),
            'n_test': len(test_df),
            'test_data': test_df
        }
    
    def _calculate_c_index(self, df: pd.DataFrame, hazards: np.ndarray) -> float:
        """Calculate concordance index with proper indexing"""
        
        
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
    
    def train_all_clusters(self, df: pd.DataFrame, feature_cols: List[str], 
                          cluster_assignments: pd.DataFrame) -> Dict:
        
        df = df.merge(cluster_assignments[['cve_id', 'cluster']], on='cve_id', how='left')
        
        results = {}
        
        for cluster_name in self.cluster_config.clusters.keys():
            cluster_df = df[df['cluster'] == cluster_name]
            
            if len(cluster_df) == 0:
                logger.warning(f"No data for cluster {cluster_name}")
                continue
            
            cluster_result = self.train_cluster_model(cluster_name, cluster_df, feature_cols)
            
            if cluster_result is not None:
                self.cluster_models[cluster_name] = cluster_result['model']
                self.cluster_metrics[cluster_name] = cluster_result['metrics']
                results[cluster_name] = cluster_result
        
        return results
    
    def aggregate_metrics(self) -> Dict:
        """Aggregate metrics across all clusters"""
        
        all_metrics = []
        weights = []
        
        for cluster_name, metrics in self.cluster_metrics.items():
            if metrics and 'n_samples' in metrics:
                all_metrics.append(metrics)
                weights.append(metrics['n_samples'])
        
        if not all_metrics:
            return {}
        
        
        aggregated = {}
        metric_names = ['auc', 'prauc', 'brier', 'c_index']
        
        for metric in metric_names:
            values = [m.get(metric, np.nan) for m in all_metrics]
            valid_values = [(v, w) for v, w in zip(values, weights) if not np.isnan(v)]
            
            if valid_values:
                weighted_sum = sum(v * w for v, w in valid_values)
                total_weight = sum(w for _, w in valid_values)
                aggregated[f'{metric}_weighted'] = weighted_sum / total_weight
                aggregated[f'{metric}_mean'] = np.mean([v for v, _ in valid_values])
                aggregated[f'{metric}_std'] = np.std([v for v, _ in valid_values])
        
        
        for metric in metric_names:
            values = [(cluster, m.get(metric, np.nan)) 
                     for cluster, m in self.cluster_metrics.items()]
            valid_values = [(c, v) for c, v in values if not np.isnan(v)]
            
            if valid_values:
                best_cluster, best_value = max(valid_values, key=lambda x: x[1])
                worst_cluster, worst_value = min(valid_values, key=lambda x: x[1])
                
                aggregated[f'{metric}_best'] = best_value
                aggregated[f'{metric}_best_cluster'] = best_cluster
                aggregated[f'{metric}_worst'] = worst_value
                aggregated[f'{metric}_worst_cluster'] = worst_cluster
        
        return aggregated
    
    def plot_cluster_performance(self, output_dir: Path):
        """Create visualization of cluster-specific performance"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        
        clusters = []
        aucs = []
        c_indices = []
        n_samples = []
        
        for cluster_name, metrics in self.cluster_metrics.items():
            if metrics and 'auc' in metrics:
                clusters.append(cluster_name)
                aucs.append(metrics.get('auc', 0))
                c_indices.append(metrics.get('c_index', 0))
                n_samples.append(metrics.get('n_samples', 0))
        
        if not clusters:
            logger.warning("No cluster metrics to plot")
            return
        
       
        axes[0, 0].barh(clusters, aucs, color='steelblue')
        axes[0, 0].set_xlabel('AUC')
        axes[0, 0].set_title('AUC Performance by Cluster')
        axes[0, 0].axvline(x=0.5, color='red', linestyle='--', alpha=0.5)
        
        
        axes[0, 1].barh(clusters, c_indices, color='forestgreen')
        axes[0, 1].set_xlabel('C-index')
        axes[0, 1].set_title('C-index Performance by Cluster')
        axes[0, 1].axvline(x=0.5, color='red', linestyle='--', alpha=0.5)
        
        
        axes[1, 0].barh(clusters, n_samples, color='coral')
        axes[1, 0].set_xlabel('Number of Test Samples')
        axes[1, 0].set_title('Test Data Distribution by Cluster')
        
        
        axes[1, 1].scatter(n_samples, aucs, s=100, alpha=0.6, label='AUC')
        axes[1, 1].scatter(n_samples, c_indices, s=100, alpha=0.6, label='C-index')
        axes[1, 1].set_xlabel('Number of Test Samples')
        axes[1, 1].set_ylabel('Performance Metric')
        axes[1, 1].set_title('Performance vs Sample Size')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        plot_path = output_dir / 'cluster_performance.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        logger.info(f"Cluster performance plot saved to {plot_path}")
        plt.close()
    
    def save_models(self, output_dir: Path):
        
        
        if not self.cluster_models:
            logger.warning("No cluster models to save")
            return
        
        models_dir = output_dir / 'cluster_models'
        models_dir.mkdir(exist_ok=True)
        
        
        saved_count = 0
        for cluster_name, model in self.cluster_models.items():
            if model is None:
                continue
                
            cluster_dir = models_dir / cluster_name
            cluster_dir.mkdir(exist_ok=True)
            
            try:
                if isinstance(model, MixtureCureModel):
                    if hasattr(model, 'cure_model') and model.cure_model is not None:
                        joblib.dump(model.cure_model, cluster_dir / 'cure_model.pkl')
                    if hasattr(model, 'latency_model') and model.latency_model is not None:
                        if hasattr(model.latency_model, 'model'):
                            joblib.dump(model.latency_model.model, cluster_dir / 'latency_model.pkl')
                        if hasattr(model.latency_model, 'calibrator') and model.latency_model.calibrator is not None:
                            joblib.dump(model.latency_model.calibrator, cluster_dir / 'calibrator.pkl')
                else:
                    if hasattr(model, 'model'):
                        joblib.dump(model.model, cluster_dir / 'hazard_model.pkl')
                    if hasattr(model, 'calibrator') and model.calibrator is not None:
                        joblib.dump(model.calibrator, cluster_dir / 'calibrator.pkl')
                
                saved_count += 1
            except Exception as e:
                logger.warning(f"Failed to save model for cluster {cluster_name}: {e}")
        
        
        with open(models_dir / 'cluster_config.json', 'w') as f:
            config_dict = {
                'clusters': {
                    name: {
                        'name': info['name'],
                        'cwes': info['cwes'],
                        'risk_weight': info['risk_weight'],
                        'description': info['description']
                    }
                    for name, info in self.cluster_config.clusters.items()
                },
                'cwe_to_cluster': self.cwe_to_cluster_map
            }
            json.dump(config_dict, f, indent=2)
        
        
        with open(models_dir / 'cluster_metrics.json', 'w') as f:
            metrics_serializable = {}
            for cluster, metrics in self.cluster_metrics.items():
                metrics_serializable[cluster] = {
                    k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                    for k, v in metrics.items()
                }
            json.dump(metrics_serializable, f, indent=2)
        
        logger.info(f"Cluster models saved to {models_dir}")


def run_clustered_pipeline(generate_visualizations: bool = True):
    
    
    
    config = Config()
    cluster_config = CWEClusterConfig()
    
    
    pipeline = SurvivalAnalysisPipeline(config)
    cves = pipeline.load_data()
    
    
    clustered_analysis = ClusteredSurvivalAnalysis(config, cluster_config)
    
    
    logger.info("\nAssigning CVEs to clusters...")
    cluster_assignments = clustered_analysis.assign_clusters(cves)
    
    
    logger.info("\nComputing CWE risk scores from training data...")
    formatter = PersonPeriodFormatter(config)
    train_end = pd.to_datetime(config.train_end)
    
    
    cwe_risk_scores = compute_cwe_risk_scores_standalone(cves, train_end)
    
    
    logger.info("\nConverting to person-period format...")
    
    
    try:
        df = formatter.create_person_period_data(
            cves,
            pd.Timestamp.now(),
            use_case_base_sampling=config.use_case_base_sampling,
            cwe_risk_scores=cwe_risk_scores
        )
    except TypeError:
       
        logger.warning("PersonPeriodFormatter doesn't accept cwe_risk_scores parameter, computing inline (may have leakage)")
        df = formatter.create_person_period_data(
            cves,
            pd.Timestamp.now(),
            use_case_base_sampling=config.use_case_base_sampling
        )
    
    
    potential_features = [
        'log_time', 'sqrt_time',
        'epss_value', 'epss_hazard', 'epss_logit', 'epss_velocity', 'epss_acceleration',
        'days_since_publish', 'days_to_poc', 'days_to_kev',  
        'cvss_score', 'severity_critical', 'severity_high',
        'cpe_count', 'reference_count',
        'is_remote', 'is_oss',
        'has_kev', 'has_poc', 'is_ransomware',
        'high_cvss_high_epss', 'critical_cvss',
        'epss_change',  
        'day_of_week', 'is_weekend', 'is_patch_tuesday_week',
        'cwe_risk_score'
    ]
    
    
    feature_cols = [f for f in potential_features if f in df.columns]
    
    logger.info(f"Using {len(feature_cols)} features for training")
    
    
    logger.info("\nTraining cluster-specific models...")
    results = clustered_analysis.train_all_clusters(df, feature_cols, cluster_assignments)
    
   
    logger.info("\nAggregating metrics across clusters...")
    aggregated_metrics = clustered_analysis.aggregate_metrics()
    
    logger.info("\nAggregated Performance Metrics:")
    logger.info(f"  Weighted AUC: {aggregated_metrics.get('auc_weighted', 0):.3f}")
    logger.info(f"  Weighted C-index: {aggregated_metrics.get('c_index_weighted', 0):.3f}")
    logger.info(f"  Best cluster (AUC): {aggregated_metrics.get('auc_best_cluster', 'N/A')} "
               f"({aggregated_metrics.get('auc_best', 0):.3f})")
    logger.info(f"  Worst cluster (AUC): {aggregated_metrics.get('auc_worst_cluster', 'N/A')} "
               f"({aggregated_metrics.get('auc_worst', 0):.3f})")
    

    with open(config.output_dir / 'aggregated_metrics.json', 'w') as f:
        json.dump(aggregated_metrics, f, indent=2)
    
    
    
    return results, aggregated_metrics


if __name__ == "__main__":
    results, metrics = run_clustered_pipeline()