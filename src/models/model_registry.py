import mlflow
import mlflow.xgboost
from mlflow.tracking import MlflowClient
import os
from dotenv import load_dotenv

load_dotenv()

class ModelRegistry:
    """Manage MLflow Model Registry operations."""
    
    def __init__(self):
        self.tracking_uri = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
        mlflow.set_tracking_uri(self.tracking_uri)
        self.client = MlflowClient(self.tracking_uri)
        
    def register_model(self, run_id, model_name, stage='Staging'):
        """Register a model to MLflow Model Registry."""
        model_uri = f"runs:/{run_id}/model"
        
        # Register model
        registered_model = mlflow.register_model(
            model_uri=model_uri,
            name=model_name
        )
        
        print(f"Model registered: {registered_model.name} version {registered_model.version}")
        
        # Transition to specified stage
        self.client.transition_model_version_stage(
            name=model_name,
            version=registered_model.version,
            stage=stage
        )
        
        print(f"Model transitioned to {stage} stage")
        
        return registered_model
    
    def get_latest_model(self, model_name, stage='Production'):
        """Get the latest model from a specific stage."""
        versions = self.client.get_latest_versions(
            name=model_name,
            stages=[stage]
        )
        
        if not versions:
            raise ValueError(f"No model found in {stage} stage")
        
        latest_version = versions[0]
        model_uri = f"models:/{model_name}/{stage}"
        
        print(f"Loading model: {model_name} version {latest_version.version} from {stage}")
        
        return mlflow.xgboost.load_model(model_uri)
    
    def list_models(self, model_name):
        """List all versions of a model."""
        versions = self.client.get_latest_versions(name=model_name)
        
        print(f"\nModel versions for {model_name}:")
        for version in versions:
            print(f"  Version {version.version}: {version.stage} (run_id: {version.run_id})")
        
        return versions
    
    def transition_stage(self, model_name, version, new_stage):
        """Transition a model version to a new stage."""
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=new_stage
        )
        print(f"Model version {version} transitioned to {new_stage}")
    
    def delete_model_version(self, model_name, version):
        """Delete a specific model version."""
        self.client.delete_model_version(
            name=model_name,
            version=version
        )
        print(f"Model version {version} deleted")

if __name__ == '__main__':
    # Example usage
    registry = ModelRegistry()
    
    model_name = os.getenv('MODEL_NAME', 'student_dropout_xgboost')
    
    # List models
    registry.list_models(model_name)
