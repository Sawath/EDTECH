import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

class DataPreprocessor:
    """Handle data preprocessing for student dropout prediction."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.numerical_features = []
        self.categorical_features = []
        
    def load_data(self, filepath):
        """Load data from CSV file."""
        return pd.read_csv(filepath)
    
    def clean_data(self, df):
        """Clean and handle missing values."""
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Handle missing values
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())
        df[categorical_cols] = df[categorical_cols].fillna(df[categorical_cols].mode().iloc[0])
        
        return df
    
    def encode_categorical(self, df, fit=True):
        """Encode categorical variables."""
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col not in self.label_encoders or fit:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col])
                else:
                    # Handle unseen categories
                    le = self.label_encoders[col]
                    df[col] = df[col].apply(lambda x: x if x in le.classes_ else 'unknown')
                    if 'unknown' not in le.classes_:
                        le.classes_ = np.append(le.classes_, 'unknown')
                    df[col] = le.transform(df[col])
            else:
                df[col] = self.label_encoders[col].transform(df[col])
        
        self.categorical_features = list(categorical_cols)
        return df
    
    def scale_numerical(self, df, fit=True):
        """Scale numerical features."""
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col not in ['student_id', 'dropout']]
        
        if fit:
            df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
        else:
            df[numerical_cols] = self.scaler.transform(df[numerical_cols])
        
        self.numerical_features = numerical_cols
        return df
    
    def prepare_features(self, df, fit=True):
        """Prepare features for modeling."""
        # Clean data
        df = self.clean_data(df)
        
        # Encode categorical
        df = self.encode_categorical(df, fit=fit)
        
        # Scale numerical
        df = self.scale_numerical(df, fit=fit)
        
        return df
    
    def split_data(self, df, target_col='dropout', test_size=0.2, random_state=42):
        """Split data into train and test sets."""
        X = df.drop(columns=[target_col, 'student_id'])
        y = df[target_col]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        return X_train, X_test, y_train, y_test
    
    def save_preprocessor(self, path):
        """Save preprocessor objects."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'numerical_features': self.numerical_features,
            'categorical_features': self.categorical_features
        }, path)
    
    def load_preprocessor(self, path):
        """Load preprocessor objects."""
        data = joblib.load(path)
        self.scaler = data['scaler']
        self.label_encoders = data['label_encoders']
        self.numerical_features = data['numerical_features']
        self.categorical_features = data['categorical_features']

def preprocess_pipeline(input_path, output_dir='data/processed'):
    """Complete preprocessing pipeline."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Load data
    df = preprocessor.load_data(input_path)
    print(f"Loaded data: {df.shape}")
    
    # Prepare features
    df_processed = preprocessor.prepare_features(df, fit=True)
    print(f"Processed data: {df_processed.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(df_processed)
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Save processed data
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    train_df.to_csv(f'{output_dir}/train.csv', index=False)
    test_df.to_csv(f'{output_dir}/test.csv', index=False)
    
    # Save preprocessor
    preprocessor.save_preprocessor(f'{output_dir}/preprocessor.pkl')
    
    print(f"Preprocessed data saved to {output_dir}/")
    
    return preprocessor, X_train, X_test, y_train, y_test

if __name__ == '__main__':
    preprocessor, X_train, X_test, y_train, y_test = preprocess_pipeline(
        'data/student_data.csv'
    )
