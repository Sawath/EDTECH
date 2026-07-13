# 🎓 Student Dropout Prediction Platform

A comprehensive Data Science + MLOps platform for predicting student dropout risk using machine learning, featuring real-time predictions, multi-role dashboards, and advanced analytics.

## 🚀 Features

- **ML Pipeline**: Complete data preprocessing, feature engineering, and model training with XGBoost
- **MLOps**: MLflow Tracking & Registry for experiment management and model versioning
- **Real-time API**: FastAPI backend for dropout risk predictions
- **Multi-role Dashboards**: Streamlit interfaces for Students, Teachers, and Administrators
- **Advanced Analytics**: K-Means clustering, Prophet time-series forecasting
- **Model Monitoring**: Evidently AI integration for data drift and performance monitoring
- **Docker Orchestration**: Complete containerization with Docker Compose
- **Database**: PostgreSQL for data storage and management

## 🏗️ Architecture

```
Dataset → Preprocessing (Pandas) → Feature Engineering → XGBoost → MLflow → FastAPI → Streamlit → User
                                      ↓
                                 PostgreSQL
                                      ↓
                                   Docker
```

### Components

1. **Data Pipeline**
   - Synthetic data generation
   - Data preprocessing with Pandas
   - Feature engineering (academic, engagement, financial, support metrics)

2. **ML Pipeline**
   - XGBoost classifier training
   - MLflow experiment tracking
   - Model registry management

3. **API Layer**
   - FastAPI REST endpoints
   - Single and batch predictions
   - Risk factor analysis

4. **Frontend**
   - Student dashboard (personal risk assessment)
   - Teacher dashboard (class overview)
   - Administrator dashboard (system analytics)

5. **Advanced Analytics**
   - Student segmentation (K-Means)
   - Engagement forecasting (Prophet)
   - Model monitoring (Evidently AI)

## 📋 Requirements

- Docker & Docker Compose
- Python 3.11+
- 4-5 CPU cores
- 8-12GB RAM
- 20GB storage

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd student-dropout-prediction
```

### 2. Environment Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
# Copy .env file
cp .env.example .env

# Edit .env with your configuration
# Default values are provided
```

### 4. Start Services with Docker

```bash
# Start all services
docker-compose up -d

# Check service status
docker-compose ps

# View logs
docker-compose logs -f
```

Services will be available at:
- **MLflow UI**: http://localhost:5000
- **FastAPI**: http://localhost:8000
- **Streamlit App**: http://localhost:8501
- **PostgreSQL**: localhost:5432

## 📊 Usage

### Data Generation

```bash
# Generate synthetic student data
python src/data/generate_data.py
```

This creates:
- `data/student_data.csv` - Main student dataset
- `data/engagement_timeseries.csv` - Time-series engagement data

### Data Preprocessing

```bash
# Preprocess data for training
python src/data/preprocessing.py
```

Output:
- `data/processed/train.csv` - Training set
- `data/processed/test.csv` - Test set
- `data/processed/preprocessor.pkl` - Preprocessor object

### Feature Engineering

```bash
# Engineer features
python src/features/feature_engineering.py
```

Output:
- `data/student_data_engineered.csv` - Engineered features
- `data/student_data_engineered_engineer.pkl` - Feature engineer object

### Model Training

```bash
# Train XGBoost model with MLflow tracking
python src/models/train_model.py
```

This will:
- Train XGBoost classifier
- Log metrics to MLflow
- Register model in MLflow Registry
- Save model locally

### Model Registry Management

```bash
# List model versions
python src/models/model_registry.py
```

### Start API Server

```bash
# Start FastAPI server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

API Documentation: http://localhost:8000/docs

### Start Streamlit App

```bash
# Start Streamlit dashboard
streamlit run app/streamlit_app.py
```

### Advanced Analytics

```bash
# Student clustering
python src/models/clustering.py

# Engagement forecasting
python src/models/time_series_forecasting.py

# Model monitoring
python src/monitoring/model_monitoring.py
```

## 🔌 API Endpoints

### Health Check
```
GET /health
```

### Single Prediction
```
POST /predict
Content-Type: application/json

{
  "age": 20,
  "gender": "M",
  "socioeconomic_status": "Medium",
  "first_generation": 0,
  "enrollment_year": 2023,
  "high_school_gpa": 3.2,
  "sat_score": 1100,
  "major": "Computer Science",
  "courses_completed": 5,
  "courses_failed": 1,
  "attendance_rate": 85.0,
  "assignment_completion_rate": 90.0,
  "logins_per_week": 12,
  "avg_session_duration": 35.0,
  "forum_posts": 3,
  "video_watch_time_hours": 6.0,
  "tuition_paid_pct": 95.0,
  "financial_aid": 1,
  "work_hours_per_week": 15,
  "academic_advisor_visits": 3,
  "tutoring_sessions": 4,
  "mental_health_services": 0
}
```

### Batch Prediction
```
POST /predict/batch
Content-Type: application/json

{
  "students": [
    { ...student_data... },
    { ...student_data... }
  ]
}
```

### Reload Model
```
POST /model/reload
```

## 📈 MLflow Tracking

Access MLflow UI at http://localhost:5000

Features:
- Experiment tracking
- Model comparison
- Hyperparameter logging
- Artifact storage
- Model registry

## 🎯 Dashboards

### Student Dashboard
- Personal risk assessment
- Academic profile input
- Risk factor identification
- Personalized recommendations
- Engagement metrics visualization

### Teacher Dashboard
- Class overview
- Risk distribution
- Student monitoring
- Individual student analysis
- Engagement profiles

### Administrator Dashboard
- System-wide metrics
- Model performance
- Demographic analysis
- Intervention effectiveness
- System health monitoring

## 🔬 Model Performance

Expected metrics on test set:
- **Accuracy**: ~87%
- **Precision**: ~85%
- **Recall**: ~82%
- **F1-Score**: ~84%
- **ROC-AUC**: ~91%

## 📁 Project Structure

```
student-dropout-prediction/
├── app/
│   └── streamlit_app.py          # Streamlit dashboards
├── data/
│   ├── student_data.csv          # Raw student data
│   └── engagement_timeseries.csv # Time-series data
├── data/processed/
│   ├── train.csv                 # Training set
│   ├── test.csv                  # Test set
│   └── preprocessor.pkl          # Preprocessor object
├── models/
│   ├── xgboost_model.pkl         # Trained model
│   ├── student_clustering.pkl    # Clustering model
│   └── engagement_forecast.pkl   # Forecasting model
├── src/
│   ├── api/
│   │   └── main.py               # FastAPI application
│   ├── data/
│   │   ├── generate_data.py      # Data generation
│   │   └── preprocessing.py      # Data preprocessing
│   ├── features/
│   │   └── feature_engineering.py # Feature engineering
│   ├── models/
│   │   ├── train_model.py        # Model training
│   │   ├── model_registry.py     # MLflow registry
│   │   ├── clustering.py         # K-Means clustering
│   │   └── time_series_forecasting.py # Prophet forecasting
│   ├── monitoring/
│   │   └── model_monitoring.py   # Evidently monitoring
│   └── utils/
├── mlruns/                       # MLflow artifacts
├── reports/                      # Monitoring reports
├── tests/                        # Unit tests
├── presentation/                 # Presentation materials
├── docker-compose.yml            # Docker orchestration
├── Dockerfile.api                # API container
├── Dockerfile.app                # App container
├── requirements.txt              # Python dependencies
├── .env                          # Environment variables
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

## 🔧 Configuration

Environment variables in `.env`:

```env
DATABASE_URL=postgresql://admin:admin123@localhost:5432/student_dropout
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=student_dropout_prediction
MODEL_NAME=student_dropout_xgboost
API_HOST=0.0.0.0
API_PORT=8000
APP_PORT=8501
```

## 🧪 Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=src tests/
```

## 📝 Development Workflow

1. **Data Preparation**
   ```bash
   python src/data/generate_data.py
   python src/data/preprocessing.py
   python src/features/feature_engineering.py
   ```

2. **Model Training**
   ```bash
   python src/models/train_model.py
   ```

3. **Model Evaluation**
   - Check MLflow UI for metrics
   - Review model performance
   - Analyze feature importance

4. **Deployment**
   ```bash
   docker-compose up -d
   ```

5. **Monitoring**
   ```bash
   python src/monitoring/model_monitoring.py
   ```

## 🎓 Key Technologies

- **Data Processing**: Pandas, NumPy
- **Machine Learning**: XGBoost, scikit-learn
- **Clustering**: K-Means
- **Time Series**: Prophet
- **MLOps**: MLflow
- **API**: FastAPI, Uvicorn
- **Dashboard**: Streamlit, Plotly
- **Monitoring**: Evidently AI
- **Database**: PostgreSQL
- **Orchestration**: Docker, Docker Compose

## 📊 Features in Detail

### Feature Engineering
- Academic performance metrics
- Engagement indices
- Financial stress scores
- Support utilization metrics
- Risk aggregate scores
- Interaction features

### Student Segmentation
- K-Means clustering (4 clusters)
- Cluster profiling
- Risk-based segmentation
- Targeted intervention strategies

### Engagement Forecasting
- Prophet time-series models
- 4-week ahead predictions
- Trend analysis
- Risk assessment based on forecasts

### Model Monitoring
- Data drift detection
- Performance monitoring
- Feature-level drift analysis
- Automated reporting

## 🚀 Deployment

### Docker Deployment

```bash
# Build and start all services
docker-compose up -d --build

# Scale services
docker-compose up -d --scale api=3

# Stop services
docker-compose down

# Remove volumes
docker-compose down -v
```

### Production Considerations

- Use secrets management for sensitive data
- Enable HTTPS/TLS for API
- Implement authentication/authorization
- Set up monitoring and alerting
- Configure backup strategies
- Use load balancing for API

## 📈 Performance Optimization

- Model caching in API
- Batch prediction support
- Database connection pooling
- Async API endpoints
- CDN for static assets

## 🔐 Security

- Input validation
- SQL injection prevention
- CORS configuration
- Rate limiting (implement as needed)
- Environment variable management

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 👥 Team

Data Science + MLOps Team

## 🙏 Acknowledgments

- MLflow team for excellent MLOps tools
- Evidently AI for monitoring capabilities
- Streamlit for rapid dashboard development

## 📞 Support

For issues and questions:
- Open an issue on GitHub
- Check MLflow documentation
- Review API docs at /docs endpoint

## 🎯 Future Enhancements

- Real-time data integration with LMS
- Mobile application
- Advanced recommendation system
- Fairness and bias detection
- Multi-institution deployment
- Advanced NLP for forum analysis
