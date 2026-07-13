import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

class StudentClustering:
    """Perform K-Means clustering for student segmentation."""
    
    def __init__(self, n_clusters=4):
        self.n_clusters = n_clusters
        self.kmeans = None
        self.scaler = StandardScaler()
        self.cluster_labels = None
        self.feature_names = []
        
    def prepare_clustering_features(self, df):
        """Prepare features for clustering."""
        # Select relevant features for clustering
        clustering_features = [
            'attendance_rate',
            'assignment_completion_rate',
            'logins_per_week',
            'avg_session_duration',
            'forum_posts',
            'video_watch_time_hours',
            'courses_completed',
            'courses_failed',
            'high_school_gpa',
            'academic_advisor_visits',
            'tutoring_sessions',
            'work_hours_per_week'
        ]
        
        # Filter available features
        available_features = [f for f in clustering_features if f in df.columns]
        self.feature_names = available_features
        
        return df[available_features].copy()
    
    def fit(self, df):
        """Fit K-Means clustering."""
        # Prepare features
        X = self.prepare_clustering_features(df)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit K-Means
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.cluster_labels = self.kmeans.fit_predict(X_scaled)
        
        # Add cluster labels to dataframe
        df_with_clusters = df.copy()
        df_with_clusters['cluster'] = self.cluster_labels
        
        return df_with_clusters
    
    def predict(self, df):
        """Predict cluster labels for new data."""
        X = self.prepare_clustering_features(df)
        X_scaled = self.scaler.transform(X)
        cluster_labels = self.kmeans.predict(X_scaled)
        
        df_with_clusters = df.copy()
        df_with_clusters['cluster'] = cluster_labels
        
        return df_with_clusters
    
    def analyze_clusters(self, df):
        """Analyze cluster characteristics."""
        df_with_clusters = df.copy()
        if 'cluster' not in df_with_clusters.columns:
            df_with_clusters = self.fit(df_with_clusters)
        
        cluster_analysis = []
        
        for cluster_id in range(self.n_clusters):
            cluster_data = df_with_clusters[df_with_clusters['cluster'] == cluster_id]
            
            analysis = {
                'cluster_id': cluster_id,
                'size': len(cluster_data),
                'dropout_rate': cluster_data['dropout'].mean() if 'dropout' in cluster_data.columns else None,
                'avg_attendance': cluster_data['attendance_rate'].mean(),
                'avg_completion': cluster_data['assignment_completion_rate'].mean(),
                'avg_logins': cluster_data['logins_per_week'].mean(),
                'avg_gpa': cluster_data['high_school_gpa'].mean(),
                'avg_courses_failed': cluster_data['courses_failed'].mean()
            }
            
            cluster_analysis.append(analysis)
        
        return pd.DataFrame(cluster_analysis)
    
    def get_cluster_profiles(self, df):
        """Generate descriptive profiles for each cluster."""
        analysis = self.analyze_clusters(df)
        
        profiles = []
        for _, row in analysis.iterrows():
            if row['dropout_rate'] is not None:
                if row['dropout_rate'] > 0.6:
                    risk_level = "High Risk"
                    description = "Students with high dropout probability, low engagement"
                elif row['dropout_rate'] > 0.3:
                    risk_level = "Medium Risk"
                    description = "Students with moderate risk factors"
                else:
                    risk_level = "Low Risk"
                    description = "Students with good engagement and performance"
            else:
                risk_level = "Unknown"
                description = "Cluster without dropout label"
            
            profile = {
                'cluster': row['cluster_id'],
                'profile_name': f"Cluster {row['cluster_id']}",
                'size': row['size'],
                'risk_level': risk_level,
                'description': description,
                'key_characteristics': {
                    'attendance': f"{row['avg_attendance']:.1f}%",
                    'completion': f"{row['avg_completion']:.1f}%",
                    'logins': f"{row['avg_logins']:.1f}/week",
                    'gpa': f"{row['avg_gpa']:.2f}"
                }
            }
            
            profiles.append(profile)
        
        return profiles
    
    def save_model(self, path):
        """Save clustering model."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'kmeans': self.kmeans,
            'scaler': self.scaler,
            'n_clusters': self.n_clusters,
            'feature_names': self.feature_names
        }, path)
        print(f"Clustering model saved to {path}")
    
    def load_model(self, path):
        """Load clustering model."""
        data = joblib.load(path)
        self.kmeans = data['kmeans']
        self.scaler = data['scaler']
        self.n_clusters = data['n_clusters']
        self.feature_names = data['feature_names']
        print(f"Clustering model loaded from {path}")

def find_optimal_clusters(df, max_clusters=10):
    """Find optimal number of clusters using elbow method."""
    X = df.select_dtypes(include=[np.number]).drop(columns=['student_id', 'dropout'], errors='ignore')
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    inertias = []
    for k in range(1, max_clusters + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    
    return inertias

if __name__ == '__main__':
    # Example usage
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data.generate_data import generate_student_data
    
    # Generate sample data
    student_df, _ = generate_student_data(1000)
    
    # Initialize clustering
    clusterer = StudentClustering(n_clusters=4)
    
    # Fit clustering
    df_with_clusters = clusterer.fit(student_df)
    print(f"\nClustered {len(df_with_clusters)} students into {clusterer.n_clusters} clusters")
    
    # Analyze clusters
    cluster_analysis = clusterer.analyze_clusters(student_df)
    print("\nCluster Analysis:")
    print(cluster_analysis)
    
    # Get cluster profiles
    profiles = clusterer.get_cluster_profiles(student_df)
    print("\nCluster Profiles:")
    for profile in profiles:
        print(f"\n{profile['profile_name']}:")
        print(f"  Size: {profile['size']}")
        print(f"  Risk Level: {profile['risk_level']}")
        print(f"  Description: {profile['description']}")
        print(f"  Characteristics: {profile['key_characteristics']}")
    
    # Save model
    clusterer.save_model('models/student_clustering.pkl')
