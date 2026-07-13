import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_student_data(n_students=5000):
    """Generate synthetic student data for dropout prediction."""
    np.random.seed(42)
    
    # Student demographics
    data = {
        'student_id': range(1, n_students + 1),
        'age': np.random.randint(17, 35, n_students),
        'gender': np.random.choice(['M', 'F'], n_students),
        'socioeconomic_status': np.random.choice(['Low', 'Medium', 'High'], n_students, p=[0.3, 0.5, 0.2]),
        'first_generation': np.random.choice([0, 1], n_students, p=[0.7, 0.3]),
        'enrollment_year': np.random.choice([2020, 2021, 2022, 2023], n_students),
    }
    
    df = pd.DataFrame(data)
    
    # Academic performance
    df['high_school_gpa'] = np.random.normal(3.0, 0.5, n_students).clip(1.0, 4.0)
    df['sat_score'] = np.random.normal(1050, 150, n_students).clip(400, 1600)
    df['major'] = np.random.choice(['Computer Science', 'Engineering', 'Business', 'Arts', 'Sciences'], n_students)
    
    # Course engagement metrics
    df['courses_completed'] = np.random.poisson(5, n_students).clip(0, 20)
    df['courses_failed'] = np.random.poisson(1, n_students).clip(0, 10)
    df['attendance_rate'] = np.random.beta(8, 2, n_students) * 100
    df['assignment_completion_rate'] = np.random.beta(7, 3, n_students) * 100
    
    # LMS engagement
    df['logins_per_week'] = np.random.poisson(10, n_students).clip(0, 50)
    df['avg_session_duration'] = np.random.exponential(30, n_students).clip(5, 180)
    df['forum_posts'] = np.random.poisson(2, n_students).clip(0, 30)
    df['video_watch_time_hours'] = np.random.exponential(5, n_students).clip(0, 50)
    
    # Financial factors
    df['tuition_paid_pct'] = np.random.beta(10, 2, n_students) * 100
    df['financial_aid'] = np.random.choice([0, 1], n_students, p=[0.6, 0.4])
    df['work_hours_per_week'] = np.random.poisson(10, n_students).clip(0, 40)
    
    # Support services
    df['academic_advisor_visits'] = np.random.poisson(2, n_students).clip(0, 15)
    df['tutoring_sessions'] = np.random.poisson(3, n_students).clip(0, 20)
    df['mental_health_services'] = np.random.choice([0, 1], n_students, p=[0.85, 0.15])
    
    # Calculate dropout probability based on features
    df['dropout_risk_score'] = (
        (df['attendance_rate'] < 70) * 0.3 +
        (df['assignment_completion_rate'] < 60) * 0.25 +
        (df['courses_failed'] > 2) * 0.2 +
        (df['logins_per_week'] < 5) * 0.15 +
        (df['tuition_paid_pct'] < 50) * 0.2 +
        (df['work_hours_per_week'] > 25) * 0.15 +
        (df['socioeconomic_status'] == 'Low') * 0.1 +
        (df['first_generation'] == 1) * 0.1
    )
    
    # Generate dropout label based on risk score
    df['dropout'] = (df['dropout_risk_score'] > np.random.uniform(0.3, 0.7, n_students)).astype(int)
    
    # Add temporal engagement data for time series
    engagement_data = []
    for student_id in df['student_id'].sample(min(100, n_students)):
        base_engagement = df[df['student_id'] == student_id]['logins_per_week'].values[0]
        for week in range(12):
            trend = -0.5 if df[df['student_id'] == student_id]['dropout'].values[0] else 0.1
            noise = np.random.normal(0, 2)
            engagement = max(0, base_engagement + trend * week + noise)
            engagement_data.append({
                'student_id': student_id,
                'week': week + 1,
                'logins': engagement,
                'session_duration': engagement * 3 + np.random.normal(0, 5),
                'assignments_completed': np.random.poisson(2)
            })
    
    engagement_df = pd.DataFrame(engagement_data)
    
    return df, engagement_df

def save_data(df, engagement_df, output_dir='data'):
    """Save generated data to CSV files."""
    os.makedirs(output_dir, exist_ok=True)
    
    df.to_csv(f'{output_dir}/student_data.csv', index=False)
    engagement_df.to_csv(f'{output_dir}/engagement_timeseries.csv', index=False)
    
    print(f"Data saved to {output_dir}/")
    print(f"Student records: {len(df)}")
    print(f"Engagement records: {len(engagement_df)}")
    print(f"Dropout rate: {df['dropout'].mean():.2%}")

if __name__ == '__main__':
    student_df, engagement_df = generate_student_data(5000)
    save_data(student_df, engagement_df)
