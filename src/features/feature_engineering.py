import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
import joblib
import os

class FeatureEngineer:
    """Engineer features for student dropout prediction."""
    
    def __init__(self):
        self.poly_features = PolynomialFeatures(degree=2, include_bias=False)
        self.feature_names = []
        
    def create_academic_features(self, df):
        """Create academic performance features."""
        df['gpa_sat_ratio'] = df['high_school_gpa'] / (df['sat_score'] / 1600 * 4)
        df['course_success_rate'] = df['courses_completed'] / (df['courses_completed'] + df['courses_failed'] + 1)
        df['academic_struggle_score'] = (
            (df['attendance_rate'] < 70).astype(int) +
            (df['assignment_completion_rate'] < 60).astype(int) +
            (df['courses_failed'] > 1).astype(int)
        )
        return df
    
    def create_engagement_features(self, df):
        """Create engagement-based features."""
        df['engagement_index'] = (
            df['logins_per_week'] * 0.3 +
            df['avg_session_duration'] / 60 * 0.2 +
            df['forum_posts'] * 0.2 +
            df['video_watch_time_hours'] * 0.3
        )
        df['engagement_trend_risk'] = (df['engagement_index'] < df['engagement_index'].median()).astype(int)
        df['active_learning_score'] = (
            df['forum_posts'] + 
            df['video_watch_time_hours'] * 2 +
            df['assignment_completion_rate'] / 10
        )
        return df
    
    def create_financial_features(self, df):
        """Create financial stress features."""
        df['financial_stress_score'] = (
            (df['tuition_paid_pct'] < 50).astype(int) * 0.4 +
            (df['work_hours_per_week'] > 20).astype(int) * 0.3 +
            (1 - df['financial_aid']) * 0.3
        )
        df['work_study_balance'] = df['work_hours_per_week'] / (df['logins_per_week'] + 1)
        return df
    
    def create_support_features(self, df):
        """Create support service utilization features."""
        df['support_utilization'] = (
            df['academic_advisor_visits'] +
            df['tutoring_sessions'] * 0.5 +
            df['mental_health_services'] * 2
        )
        df['support_gap_risk'] = (
            (df['support_utilization'] < 2) & 
            (df['academic_struggle_score'] >= 2)
        ).astype(int)
        return df
    
    def create_risk_aggregate_features(self, df):
        """Create aggregate risk scores."""
        df['overall_risk_score'] = (
            df['academic_struggle_score'] * 0.3 +
            df['engagement_trend_risk'] * 0.25 +
            df['financial_stress_score'] * 0.2 +
            df['support_gap_risk'] * 0.15 +
            (df['socioeconomic_status'] == 'Low').astype(int) * 0.1
        )
        return df
    
    def create_interaction_features(self, df):
        """Create interaction between key features."""
        df['attendance_assignment_interaction'] = df['attendance_rate'] * df['assignment_completion_rate']
        df['engagement_gpa_interaction'] = df['engagement_index'] * df['high_school_gpa']
        df['work_academic_interaction'] = df['work_hours_per_week'] * df['courses_failed']
        return df
    
    def fit_transform(self, df):
        """Fit and transform features."""
        df = df.copy()
        
        # Create all feature groups
        df = self.create_academic_features(df)
        df = self.create_engagement_features(df)
        df = self.create_financial_features(df)
        df = self.create_support_features(df)
        df = self.create_risk_aggregate_features(df)
        df = self.create_interaction_features(df)
        
        # Store feature names
        self.feature_names = [col for col in df.columns if col not in ['student_id', 'dropout']]
        
        return df
    
    def transform(self, df):
        """Transform features using fitted parameters."""
        df = df.copy()
        
        # Create all feature groups
        df = self.create_academic_features(df)
        df = self.create_engagement_features(df)
        df = self.create_financial_features(df)
        df = self.create_support_features(df)
        df = self.create_risk_aggregate_features(df)
        df = self.create_interaction_features(df)
        
        return df
    
    def save_feature_engineer(self, path):
        """Save feature engineer configuration."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'feature_names': self.feature_names
        }, path)
    
    def load_feature_engineer(self, path):
        """Load feature engineer configuration."""
        data = joblib.load(path)
        self.feature_names = data['feature_names']

def feature_engineering_pipeline(input_path, output_path):
    """Complete feature engineering pipeline."""
    # Load data
    df = pd.read_csv(input_path)
    print(f"Loaded data: {df.shape}")
    
    # Initialize feature engineer
    engineer = FeatureEngineer()
    
    # Transform features
    df_engineered = engineer.fit_transform(df)
    print(f"Engineered features: {df_engineered.shape}")
    
    # Save engineered data
    df_engineered.to_csv(output_path, index=False)
    
    # Save feature engineer
    engineer.save_feature_engineer(output_path.replace('.csv', '_engineer.pkl'))
    
    print(f"Engineered data saved to {output_path}")
    print(f"New features created: {len(engineer.feature_names)}")
    
    return engineer, df_engineered

if __name__ == '__main__':
    engineer, df_engineered = feature_engineering_pipeline(
        'data/student_data.csv',
        'data/student_data_engineered.csv'
    )
    print("\nNew features:")
    for feature in engineer.feature_names:
        print(f"  - {feature}")
