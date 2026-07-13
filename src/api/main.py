from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import mlflow
import mlflow.xgboost
import joblib
import os
from typing import List, Dict, Optional
from dotenv import load_dotenv
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.preprocessing import DataPreprocessor
from src.features.feature_engineering import FeatureEngineer

load_dotenv()

app = FastAPI(
    title="Student Dropout Prediction API",
    description="API for predicting student dropout risk using ML",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and preprocessor
model = None
preprocessor = None
feature_engineer = None
feature_names = []

class StudentData(BaseModel):
    """Schema for student data input."""
    age: int
    gender: str
    socioeconomic_status: str
    first_generation: int
    enrollment_year: int
    high_school_gpa: float
    sat_score: int
    major: str
    courses_completed: int
    courses_failed: int
    attendance_rate: float
    assignment_completion_rate: float
    logins_per_week: int
    avg_session_duration: float
    forum_posts: int
    video_watch_time_hours: float
    tuition_paid_pct: float
    financial_aid: int
    work_hours_per_week: int
    academic_advisor_visits: int
    tutoring_sessions: int
    mental_health_services: int

class PredictionResponse(BaseModel):
    """Schema for prediction response."""
    student_id: Optional[int] = None
    dropout_probability: float
    dropout_risk: str
    risk_factors: List[str]
    recommendations: List[str]

class BatchPredictionRequest(BaseModel):
    """Schema for batch prediction."""
    students: List[StudentData]

def load_model():
    """Load model from MLflow or local storage."""
    global model, preprocessor, feature_engineer, feature_names
    
    try:
        # Try loading from MLflow first
        mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000'))
        model_name = os.getenv('MODEL_NAME', 'student_dropout_xgboost')
        model_uri = f"models:/{model_name}/Production"
        
        try:
            model = mlflow.xgboost.load_model(model_uri)
            print(f"Loaded model from MLflow: {model_uri}")
        except:
            # Fallback to local model
            model_path = 'models/xgboost_model.pkl'
            if os.path.exists(model_path):
                model_data = joblib.load(model_path)
                model = model_data['model']
                feature_names = model_data['feature_names']
                print(f"Loaded model from local: {model_path}")
            else:
                raise FileNotFoundError("Model not found in MLflow or local storage")
        
        # Load preprocessor
        preprocessor_path = 'data/processed/preprocessor.pkl'
        if os.path.exists(preprocessor_path):
            preprocessor = DataPreprocessor()
            preprocessor.load_preprocessor(preprocessor_path)
            print("Loaded preprocessor")
        
        # Load feature engineer
        engineer_path = 'data/student_data_engineered_engineer.pkl'
        if os.path.exists(engineer_path):
            feature_engineer = FeatureEngineer()
            feature_engineer.load_feature_engineer(engineer_path)
            print("Loaded feature engineer")
        
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def get_risk_factors(student_data, probability):
    """Extract key risk factors based on student data."""
    risk_factors = []
    
    if student_data['attendance_rate'] < 70:
        risk_factors.append("Low attendance rate")
    if student_data['assignment_completion_rate'] < 60:
        risk_factors.append("Low assignment completion")
    if student_data['courses_failed'] > 2:
        risk_factors.append("Multiple course failures")
    if student_data['logins_per_week'] < 5:
        risk_factors.append("Low LMS engagement")
    if student_data['tuition_paid_pct'] < 50:
        risk_factors.append("Financial concerns")
    if student_data['work_hours_per_week'] > 25:
        risk_factors.append("High work hours")
    if student_data['academic_advisor_visits'] < 2:
        risk_factors.append("Low advisor contact")
    
    return risk_factors

def get_recommendations(risk_factors):
    """Generate recommendations based on risk factors."""
    recommendations = []
    
    if "Low attendance rate" in risk_factors:
        recommendations.append("Implement attendance monitoring and intervention")
    if "Low assignment completion" in risk_factors:
        recommendations.append("Provide assignment support and deadline extensions")
    if "Multiple course failures" in risk_factors:
        recommendations.append("Offer academic tutoring and study skills workshops")
    if "Low LMS engagement" in risk_factors:
        recommendations.append("Increase interactive content and gamification")
    if "Financial concerns" in risk_factors:
        recommendations.append("Connect with financial aid office")
    if "High work hours" in risk_factors:
        recommendations.append("Discuss course load adjustment options")
    if "Low advisor contact" in risk_factors:
        recommendations.append("Schedule regular advisor check-ins")
    
    if not recommendations:
        recommendations.append("Continue current academic support")
    
    return recommendations

@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    load_model()

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Student Dropout Prediction API",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_dropout(student_data: StudentData):
    """Predict dropout risk for a single student."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame([student_data.dict()])
        
        # Add temporary student_id
        df['student_id'] = 1
        
        # Apply preprocessing
        if preprocessor:
            df = preprocessor.prepare_features(df, fit=False)
        
        # Apply feature engineering
        if feature_engineer:
            df = feature_engineer.transform(df)
        
        # Get features for prediction
        if feature_names:
            X = df[feature_names]
        else:
            X = df.drop(columns=['student_id'])
        
        # Make prediction
        probability = model.predict_proba(X)[0, 1]
        
        # Determine risk level
        if probability < 0.3:
            risk_level = "Low"
        elif probability < 0.6:
            risk_level = "Medium"
        else:
            risk_level = "High"
        
        # Get risk factors and recommendations
        student_dict = student_data.dict()
        risk_factors = get_risk_factors(student_dict, probability)
        recommendations = get_recommendations(risk_factors)
        
        return PredictionResponse(
            dropout_probability=round(probability, 4),
            dropout_risk=risk_level,
            risk_factors=risk_factors,
            recommendations=recommendations
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch")
async def predict_batch(request: BatchPredictionRequest):
    """Predict dropout risk for multiple students."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        results = []
        
        for idx, student_data in enumerate(request.students):
            # Convert to DataFrame
            df = pd.DataFrame([student_data.dict()])
            df['student_id'] = idx + 1
            
            # Apply preprocessing
            if preprocessor:
                df = preprocessor.prepare_features(df, fit=False)
            
            # Apply feature engineering
            if feature_engineer:
                df = feature_engineer.transform(df)
            
            # Get features for prediction
            if feature_names:
                X = df[feature_names]
            else:
                X = df.drop(columns=['student_id'])
            
            # Make prediction
            probability = model.predict_proba(X)[0, 1]
            
            # Determine risk level
            if probability < 0.3:
                risk_level = "Low"
            elif probability < 0.6:
                risk_level = "Medium"
            else:
                risk_level = "High"
            
            # Get risk factors and recommendations
            student_dict = student_data.dict()
            risk_factors = get_risk_factors(student_dict, probability)
            recommendations = get_recommendations(risk_factors)
            
            results.append({
                "student_id": idx + 1,
                "dropout_probability": round(probability, 4),
                "dropout_risk": risk_level,
                "risk_factors": risk_factors,
                "recommendations": recommendations
            })
        
        return {"predictions": results}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/model/reload")
async def reload_model():
    """Reload the model."""
    success = load_model()
    if success:
        return {"message": "Model reloaded successfully"}
    else:
        raise HTTPException(status_code=500, detail="Failed to reload model")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
