#!/bin/bash

# Student Dropout Prediction Platform - Setup Script
# This script sets up the complete environment for the platform

echo "🎓 Setting up Student Dropout Prediction Platform..."

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null; then
    echo "❌ Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

# Create virtual environment
echo "📦 Creating Python virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📥 Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo "📁 Creating necessary directories..."
mkdir -p data/processed
mkdir -p models
mkdir -p mlruns
mkdir -p reports
mkdir -p logs

# Generate sample data
echo "🔢 Generating sample student data..."
python src/data/generate_data.py

# Preprocess data
echo "🔧 Preprocessing data..."
python src/data/preprocessing.py

# Engineer features
echo "⚙️ Engineering features..."
python src/features/feature_engineering.py

# Train model
echo "🤖 Training XGBoost model..."
python src/models/train_model.py

# Train clustering model
echo "🎯 Training clustering model..."
python src/models/clustering.py

# Train forecasting model
echo "📈 Training forecasting model..."
python src/models/time_series_forecasting.py

# Generate monitoring reports
echo "📊 Generating monitoring reports..."
python src/monitoring/model_monitoring.py

echo "✅ Setup complete!"
echo ""
echo "🚀 To start the platform:"
echo "   docker-compose up -d"
echo ""
echo "📊 Access dashboards:"
echo "   - Streamlit: http://localhost:8501"
echo "   - MLflow: http://localhost:5000"
echo "   - API: http://localhost:8000"
echo "   - API Docs: http://localhost:8000/docs"
