# Student Dropout Prediction Platform - Setup Script (Windows PowerShell)
# This script sets up the complete environment for the platform

Write-Host "🎓 Setting up Student Dropout Prediction Platform..." -ForegroundColor Green

# Check if Docker is installed
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host "❌ Docker is not installed. Please install Docker first." -ForegroundColor Red
    exit 1
}

# Check if Docker Compose is installed
if (-not (Get-Command docker-compose -ErrorAction SilentlyContinue)) {
    Write-Host "❌ Docker Compose is not installed. Please install Docker Compose first." -ForegroundColor Red
    exit 1
}

# Create virtual environment
Write-Host "📦 Creating Python virtual environment..." -ForegroundColor Yellow
python -m venv venv

# Activate virtual environment
Write-Host "🔧 Activating virtual environment..." -ForegroundColor Yellow
& venv\Scripts\Activate.ps1

# Install dependencies
Write-Host "📥 Installing Python dependencies..." -ForegroundColor Yellow
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
Write-Host "📁 Creating necessary directories..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path data\processed
New-Item -ItemType Directory -Force -Path models
New-Item -ItemType Directory -Force -Path mlruns
New-Item -ItemType Directory -Force -Path reports
New-Item -ItemType Directory -Force -Path logs

# Generate sample data
Write-Host "🔢 Generating sample student data..." -ForegroundColor Yellow
python src\data\generate_data.py

# Preprocess data
Write-Host "🔧 Preprocessing data..." -ForegroundColor Yellow
python src\data\preprocessing.py

# Engineer features
Write-Host "⚙️ Engineering features..." -ForegroundColor Yellow
python src\features\feature_engineering.py

# Train model
Write-Host "🤖 Training XGBoost model..." -ForegroundColor Yellow
python src\models\train_model.py

# Train clustering model
Write-Host "🎯 Training clustering model..." -ForegroundColor Yellow
python src\models\clustering.py

# Train forecasting model
Write-Host "📈 Training forecasting model..." -ForegroundColor Yellow
python src\models\time_series_forecasting.py

# Generate monitoring reports
Write-Host "📊 Generating monitoring reports..." -ForegroundColor Yellow
python src\monitoring\model_monitoring.py

Write-Host "✅ Setup complete!" -ForegroundColor Green
Write-Host ""
Write-Host "🚀 To start the platform:" -ForegroundColor Cyan
Write-Host "   docker-compose up -d" -ForegroundColor White
Write-Host ""
Write-Host "📊 Access dashboards:" -ForegroundColor Cyan
Write-Host "   - Streamlit: http://localhost:8501" -ForegroundColor White
Write-Host "   - MLflow: http://localhost:5000" -ForegroundColor White
Write-Host "   - API: http://localhost:8000" -ForegroundColor White
Write-Host "   - API Docs: http://localhost:8000/docs" -ForegroundColor White
