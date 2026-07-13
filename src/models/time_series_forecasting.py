import pandas as pd
import numpy as np
from prophet import Prophet
import matplotlib.pyplot as plt
import joblib
import os
from datetime import datetime, timedelta

class EngagementForecaster:
    """Forecast student engagement trends using Prophet."""
    
    def __init__(self):
        self.model = None
        self.forecast = None
        
    def prepare_data(self, df, student_id=None):
        """Prepare time series data for Prophet."""
        # Filter by student_id if provided
        if student_id is not None:
            df = df[df['student_id'] == student_id].copy()
        
        # Ensure date column exists
        if 'date' not in df.columns and 'week' in df.columns:
            # Create synthetic dates from week numbers
            base_date = datetime.now() - timedelta(weeks=12)
            df['date'] = df['week'].apply(lambda x: base_date + timedelta(weeks=x-1))
        
        # Prepare Prophet format
        prophet_df = df[['date', 'logins']].copy()
        prophet_df.columns = ['ds', 'y']
        
        return prophet_df
    
    def fit(self, df, student_id=None):
        """Fit Prophet model for engagement forecasting."""
        # Prepare data
        prophet_df = self.prepare_data(df, student_id)
        
        # Initialize and fit Prophet model
        self.model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=True,
            daily_seasonality=False,
            interval_width=0.95
        )
        
        self.model.fit(prophet_df)
        
        return self.model
    
    def predict(self, periods=4):
        """Make future predictions."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=periods, freq='W')
        
        # Make predictions
        self.forecast = self.model.predict(future)
        
        return self.forecast
    
    def plot_forecast(self, save_path=None):
        """Plot the forecast."""
        if self.forecast is None:
            raise ValueError("No forecast available. Call predict() first.")
        
        fig = self.model.plot(self.forecast)
        plt.title('Student Engagement Forecast')
        plt.xlabel('Date')
        plt.ylabel('Logins per Week')
        
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
    
    def plot_components(self, save_path=None):
        """Plot forecast components."""
        if self.forecast is None:
            raise ValueError("No forecast available. Call predict() first.")
        
        fig = self.model.plot_components(self.forecast)
        
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
    
    def get_risk_assessment(self, forecast_df):
        """Assess engagement risk based on forecast."""
        if forecast_df is None:
            raise ValueError("No forecast available.")
        
        # Get predicted values for future periods
        future_predictions = forecast_df[forecast_df['ds'] > forecast_df['ds'].max() - pd.Timedelta(weeks=4)]
        
        if len(future_predictions) == 0:
            return {"risk": "Unknown", "trend": "stable", "avg_predicted_logins": 0}
        
        avg_predicted = future_predictions['yhat'].mean()
        trend = future_predictions['yhat'].iloc[-1] - future_predictions['yhat'].iloc[0]
        
        # Risk assessment
        if avg_predicted < 5 or trend < -2:
            risk = "High"
        elif avg_predicted < 8 or trend < -1:
            risk = "Medium"
        else:
            risk = "Low"
        
        return {
            "risk": risk,
            "trend": "declining" if trend < -0.5 else "increasing" if trend > 0.5 else "stable",
            "avg_predicted_logins": avg_predicted,
            "trend_change": trend
        }
    
    def save_model(self, path):
        """Save Prophet model."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        print(f"Prophet model saved to {path}")
    
    def load_model(self, path):
        """Load Prophet model."""
        self.model = joblib.load(path)
        print(f"Prophet model loaded from {path}")

def forecast_multiple_students(df, student_ids, periods=4):
    """Forecast engagement for multiple students."""
    results = {}
    
    for student_id in student_ids:
        try:
            forecaster = EngagementForecaster()
            forecaster.fit(df, student_id)
            forecast = forecaster.predict(periods)
            risk_assessment = forecaster.get_risk_assessment(forecast)
            
            results[student_id] = {
                'forecast': forecast,
                'risk_assessment': risk_assessment
            }
        except Exception as e:
            print(f"Error forecasting for student {student_id}: {e}")
            results[student_id] = None
    
    return results

def aggregate_engagement_forecast(df, periods=4):
    """Forecast aggregate engagement across all students."""
    # Aggregate by date
    agg_df = df.groupby('date')['logins'].mean().reset_index()
    agg_df.columns = ['ds', 'y']
    
    # Fit Prophet
    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=False
    )
    model.fit(agg_df)
    
    # Predict
    future = model.make_future_dataframe(periods=periods, freq='W')
    forecast = model.predict(future)
    
    return model, forecast

if __name__ == '__main__':
    # Example usage
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data.generate_data import generate_student_data
    
    # Generate sample data
    student_df, engagement_df = generate_student_data(100)
    
    # Initialize forecaster
    forecaster = EngagementForecaster()
    
    # Fit model for first student
    forecaster.fit(engagement_df, student_id=1)
    
    # Make predictions
    forecast = forecaster.predict(periods=4)
    
    print("\nForecast Results:")
    print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(4))
    
    # Risk assessment
    risk = forecaster.get_risk_assessment(forecast)
    print(f"\nRisk Assessment: {risk}")
    
    # Save model
    forecaster.save_model('models/engagement_forecast.pkl')
