import pandas as pd
import numpy as np
import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import joblib
import os
from dotenv import load_dotenv

load_dotenv()

class ModelTrainer:
    """Train XGBoost model with MLflow tracking."""
    
    def __init__(self, experiment_name=None):
        self.experiment_name = experiment_name or os.getenv('MLFLOW_EXPERIMENT_NAME', 'student_dropout_prediction')
        self.model = None
        self.feature_names = []
        
    def setup_mlflow(self):
        """Setup MLflow tracking."""
        mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000'))
        mlflow.set_experiment(self.experiment_name)
        
    def train_xgboost(self, X_train, y_train, params=None):
        """Train XGBoost classifier with hyperparameters."""
        if params is None:
            params = {
                'n_estimators': 200,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42,
                'eval_metric': 'logloss',
                'use_label_encoder': False
            }
        
        self.model = XGBClassifier(**params)
        self.model.fit(X_train, y_train)
        self.feature_names = X_train.columns.tolist()
        
        return self.model
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance."""
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_test, y_test, 
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring='f1'
        )
        metrics['cv_f1_mean'] = cv_scores.mean()
        metrics['cv_f1_std'] = cv_scores.std()
        
        return metrics, y_pred, y_pred_proba
    
    def log_to_mlflow(self, metrics, params, model_name='student_dropout_xgboost'):
        """Log model and metrics to MLflow."""
        with mlflow.start_run():
            # Log parameters
            mlflow.log_params(params)
            
            # Log metrics
            mlflow.log_metrics(metrics)
            
            # Log model
            mlflow.xgboost.log_model(
                self.model, 
                'model',
                registered_model_name=model_name
            )
            
            # Log feature names
            mlflow.log_dict({'feature_names': self.feature_names}, 'features.json')
            
            run_id = mlflow.active_run().info.run_id
            print(f"Model logged to MLflow with run_id: {run_id}")
            
            return run_id
    
    def save_model(self, path):
        """Save model locally."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'feature_names': self.feature_names
        }, path)
        print(f"Model saved to {path}")

def train_pipeline(train_path, test_path, model_output_path='models/xgboost_model.pkl'):
    """Complete training pipeline with MLflow tracking."""
    # Load data
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    X_train = train_df.drop(columns=['dropout'])
    y_train = train_df['dropout']
    X_test = test_df.drop(columns=['dropout'])
    y_test = test_df['dropout']
    
    print(f"Training data: {X_train.shape}")
    print(f"Test data: {X_test.shape}")
    
    # Initialize trainer
    trainer = ModelTrainer()
    trainer.setup_mlflow()
    
    # Define hyperparameters
    params = {
        'n_estimators': 200,
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 3,
        'gamma': 0.1,
        'random_state': 42,
        'eval_metric': 'logloss',
        'use_label_encoder': False
    }
    
    # Train model
    print("Training XGBoost model...")
    model = trainer.train_xgboost(X_train, y_train, params)
    
    # Evaluate model
    print("Evaluating model...")
    metrics, y_pred, y_pred_proba = trainer.evaluate_model(X_test, y_test)
    
    print("\nModel Performance:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Log to MLflow
    model_name = os.getenv('MODEL_NAME', 'student_dropout_xgboost')
    run_id = trainer.log_to_mlflow(metrics, params, model_name)
    
    # Save model locally
    trainer.save_model(model_output_path)
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return trainer, metrics, run_id

if __name__ == '__main__':
    trainer, metrics, run_id = train_pipeline(
        'data/processed/train.csv',
        'data/processed/test.csv'
    )
