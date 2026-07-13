import pandas as pd
import numpy as np
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset
from evidently.ui.workspace import Workspace
from evidently.pipeline.column_mapping import ColumnMapping
import os
import joblib
from datetime import datetime

class ModelMonitor:
    """Monitor model performance using Evidently AI."""
    
    def __init__(self):
        self.column_mapping = ColumnMapping()
        self.workspace = None
        self.project_id = None
        
    def setup_column_mapping(self, target='dropout', prediction='dropout_prediction'):
        """Setup column mapping for Evidently."""
        self.column_mapping.target = target
        self.column_mapping.prediction = prediction
        self.column_mapping.numerical_features = [
            'age', 'high_school_gpa', 'sat_score', 'courses_completed',
            'courses_failed', 'attendance_rate', 'assignment_completion_rate',
            'logins_per_week', 'avg_session_duration', 'forum_posts',
            'video_watch_time_hours', 'tuition_paid_pct', 'work_hours_per_week',
            'academic_advisor_visits', 'tutoring_sessions'
        ]
        self.column_mapping.categorical_features = [
            'gender', 'socioeconomic_status', 'major'
        ]
        
    def detect_data_drift(self, reference_data, current_data):
        """Detect data drift between reference and current datasets."""
        self.setup_column_mapping()
        
        data_drift_report = Report(metrics=[DataDriftPreset()])
        data_drift_report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping
        )
        
        return data_drift_report
    
    def evaluate_model_performance(self, reference_data, current_data):
        """Evaluate model performance metrics."""
        self.setup_column_mapping()
        
        performance_report = Report(metrics=[ClassificationPreset()])
        performance_report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping
        )
        
        return performance_report
    
    def generate_monitoring_report(self, reference_data, current_data, output_path):
        """Generate comprehensive monitoring report."""
        # Data drift report
        drift_report = self.detect_data_drift(reference_data, current_data)
        
        # Performance report
        performance_report = self.evaluate_model_performance(reference_data, current_data)
        
        # Save reports
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        drift_path = output_path.replace('.html', '_drift.html')
        performance_path = output_path.replace('.html', '_performance.html')
        
        drift_report.save_html(drift_path)
        performance_report.save_html(performance_path)
        
        print(f"Data drift report saved to {drift_path}")
        print(f"Performance report saved to {performance_path}")
        
        return drift_report, performance_report
    
    def calculate_drift_score(self, reference_data, current_data, feature):
        """Calculate drift score for a specific feature."""
        ref_values = reference_data[feature].values
        curr_values = current_data[feature].values
        
        # Simple statistical drift detection
        ref_mean = np.mean(ref_values)
        curr_mean = np.mean(curr_values)
        
        ref_std = np.std(ref_values)
        curr_std = np.std(curr_values)
        
        # Calculate z-score for mean difference
        if ref_std > 0:
            z_score = abs(curr_mean - ref_mean) / ref_std
        else:
            z_score = 0
        
        drift_score = min(z_score / 2, 1.0)  # Normalize to 0-1
        
        return {
            'feature': feature,
            'drift_score': drift_score,
            'reference_mean': ref_mean,
            'current_mean': curr_mean,
            'reference_std': ref_std,
            'current_std': curr_std,
            'status': 'drift_detected' if drift_score > 0.5 else 'stable'
        }
    
    def monitor_feature_drift(self, reference_data, current_data):
        """Monitor drift across all features."""
        drift_results = []
        
        numerical_features = [
            'age', 'high_school_gpa', 'sat_score', 'courses_completed',
            'courses_failed', 'attendance_rate', 'assignment_completion_rate',
            'logins_per_week', 'avg_session_duration', 'forum_posts',
            'video_watch_time_hours', 'tuition_paid_pct', 'work_hours_per_week'
        ]
        
        for feature in numerical_features:
            if feature in reference_data.columns and feature in current_data.columns:
                result = self.calculate_drift_score(reference_data, current_data, feature)
                drift_results.append(result)
        
        return pd.DataFrame(drift_results)
    
    def check_model_health(self, reference_data, current_data, model):
        """Check overall model health."""
        # Get predictions
        X_ref = reference_data.drop(columns=['dropout', 'student_id'], errors='ignore')
        X_curr = current_data.drop(columns=['dropout', 'student_id'], errors='ignore')
        
        y_ref = reference_data['dropout']
        y_curr = current_data['dropout']
        
        # Predictions
        ref_pred = model.predict(X_ref)
        curr_pred = model.predict(X_curr)
        
        # Calculate accuracy
        ref_accuracy = (ref_pred == y_ref).mean()
        curr_accuracy = (curr_pred == y_curr).mean()
        
        # Performance degradation
        performance_drop = ref_accuracy - curr_accuracy
        
        health_status = {
            'reference_accuracy': ref_accuracy,
            'current_accuracy': curr_accuracy,
            'performance_drop': performance_drop,
            'health_status': 'healthy' if performance_drop < 0.05 else 'degraded' if performance_drop < 0.15 else 'critical'
        }
        
        return health_status

def create_sample_monitoring_data():
    """Create sample data for monitoring demonstration."""
    # Reference data (training period)
    np.random.seed(42)
    n_samples = 1000
    
    reference_data = {
        'age': np.random.randint(17, 35, n_samples),
        'high_school_gpa': np.random.normal(3.0, 0.5, n_samples),
        'sat_score': np.random.normal(1050, 150, n_samples),
        'courses_completed': np.random.poisson(5, n_samples),
        'courses_failed': np.random.poisson(1, n_samples),
        'attendance_rate': np.random.beta(8, 2, n_samples) * 100,
        'assignment_completion_rate': np.random.beta(7, 3, n_samples) * 100,
        'logins_per_week': np.random.poisson(10, n_samples),
        'avg_session_duration': np.random.exponential(30, n_samples),
        'forum_posts': np.random.poisson(2, n_samples),
        'video_watch_time_hours': np.random.exponential(5, n_samples),
        'tuition_paid_pct': np.random.beta(10, 2, n_samples) * 100,
        'work_hours_per_week': np.random.poisson(10, n_samples),
        'academic_advisor_visits': np.random.poisson(2, n_samples),
        'tutoring_sessions': np.random.poisson(3, n_samples),
        'dropout': np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    }
    
    ref_df = pd.DataFrame(reference_data)
    
    # Current data (with some drift)
    current_data = reference_data.copy()
    current_data['attendance_rate'] = current_data['attendance_rate'] * 0.9  # 10% drop
    current_data['logins_per_week'] = current_data['logins_per_week'] * 0.85  # 15% drop
    current_data['dropout'] = np.random.choice([0, 1], n_samples, p=[0.65, 0.35])  # Higher dropout rate
    
    curr_df = pd.DataFrame(current_data)
    
    return ref_df, curr_df

if __name__ == '__main__':
    # Create sample data
    reference_data, current_data = create_sample_monitoring_data()
    
    # Initialize monitor
    monitor = ModelMonitor()
    
    # Generate monitoring report
    print("Generating monitoring reports...")
    drift_report, performance_report = monitor.generate_monitoring_report(
        reference_data, current_data,
        'reports/monitoring_report.html'
    )
    
    # Monitor feature drift
    print("\nMonitoring feature drift...")
    drift_results = monitor.monitor_feature_drift(reference_data, current_data)
    print(drift_results)
    
    # Save drift results
    os.makedirs('reports', exist_ok=True)
    drift_results.to_csv('reports/feature_drift.csv', index=False)
    print("\nFeature drift results saved to reports/feature_drift.csv")
