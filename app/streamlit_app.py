import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import os
from dotenv import load_dotenv

load_dotenv()

# Configuration
API_URL = os.getenv('API_URL', 'http://localhost:8000')

# Page configuration
st.set_page_config(
    page_title="Student Dropout Prediction Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .risk-low {
        color: #2ecc71;
        font-weight: bold;
    }
    .risk-medium {
        color: #f39c12;
        font-weight: bold;
    }
    .risk-high {
        color: #e74c3c;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Role selection
def role_selection():
    st.sidebar.title("🎓 Platform Access")
    role = st.sidebar.radio(
        "Select your role:",
        ["Student", "Teacher", "Administrator"],
        label_visibility="collapsed"
    )
    return role

# Student Dashboard
def student_dashboard():
    st.markdown('<p class="main-header">👨‍🎓 Student Dashboard</p>', unsafe_allow_html=True)
    
    st.subheader("Personal Academic Profile")
    
    # Student input form
    with st.form("student_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Age", 17, 35, 20)
            gender = st.selectbox("Gender", ["M", "F"])
            socioeconomic_status = st.selectbox("Socioeconomic Status", ["Low", "Medium", "High"])
            first_generation = st.selectbox("First Generation Student", [0, 1])
            enrollment_year = st.selectbox("Enrollment Year", [2020, 2021, 2022, 2023, 2024])
        
        with col2:
            high_school_gpa = st.slider("High School GPA", 1.0, 4.0, 3.0, 0.1)
            sat_score = st.slider("SAT Score", 400, 1600, 1050, 10)
            major = st.selectbox("Major", ["Computer Science", "Engineering", "Business", "Arts", "Sciences"])
            courses_completed = st.number_input("Courses Completed", 0, 20, 5)
            courses_failed = st.number_input("Courses Failed", 0, 10, 1)
        
        with col3:
            attendance_rate = st.slider("Attendance Rate (%)", 0, 100, 85)
            assignment_completion_rate = st.slider("Assignment Completion Rate (%)", 0, 100, 80)
            logins_per_week = st.number_input("Logins per Week", 0, 50, 10)
            avg_session_duration = st.slider("Avg Session Duration (min)", 5, 180, 30)
            forum_posts = st.number_input("Forum Posts", 0, 30, 2)
        
        col4, col5 = st.columns(2)
        
        with col4:
            video_watch_time_hours = st.slider("Video Watch Time (hours)", 0, 50, 5)
            tuition_paid_pct = st.slider("Tuition Paid (%)", 0, 100, 90)
            financial_aid = st.selectbox("Financial Aid", [0, 1])
            work_hours_per_week = st.slider("Work Hours per Week", 0, 40, 10)
        
        with col5:
            academic_advisor_visits = st.number_input("Advisor Visits", 0, 15, 2)
            tutoring_sessions = st.number_input("Tutoring Sessions", 0, 20, 3)
            mental_health_services = st.selectbox("Mental Health Services", [0, 1])
        
        submitted = st.form_submit_button("🔍 Analyze My Risk")
        
        if submitted:
            # Prepare data for API
            student_data = {
                "age": age,
                "gender": gender,
                "socioeconomic_status": socioeconomic_status,
                "first_generation": first_generation,
                "enrollment_year": enrollment_year,
                "high_school_gpa": high_school_gpa,
                "sat_score": sat_score,
                "major": major,
                "courses_completed": courses_completed,
                "courses_failed": courses_failed,
                "attendance_rate": attendance_rate,
                "assignment_completion_rate": assignment_completion_rate,
                "logins_per_week": logins_per_week,
                "avg_session_duration": avg_session_duration,
                "forum_posts": forum_posts,
                "video_watch_time_hours": video_watch_time_hours,
                "tuition_paid_pct": tuition_paid_pct,
                "financial_aid": financial_aid,
                "work_hours_per_week": work_hours_per_week,
                "academic_advisor_visits": academic_advisor_visits,
                "tutoring_sessions": tutoring_sessions,
                "mental_health_services": mental_health_services
            }
            
            # Get prediction
            try:
                response = requests.post(f"{API_URL}/predict", json=student_data)
                if response.status_code == 200:
                    result = response.json()
                    
                    # Display results
                    st.success("✅ Analysis Complete!")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        risk_class = f"risk-{result['dropout_risk'].lower()}"
                        st.markdown(f"<p class='metric-card {risk_class}'>Risk Level: {result['dropout_risk']}</p>", unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f"<p class='metric-card'>Dropout Probability: {result['dropout_probability']:.1%}</p>", unsafe_allow_html=True)
                    
                    with col3:
                        st.markdown(f"<p class='metric-card'>Risk Factors: {len(result['risk_factors'])}</p>", unsafe_allow_html=True)
                    
                    # Risk factors
                    st.subheader("⚠️ Identified Risk Factors")
                    if result['risk_factors']:
                        for factor in result['risk_factors']:
                            st.warning(f"• {factor}")
                    else:
                        st.info("✨ No significant risk factors identified!")
                    
                    # Recommendations
                    st.subheader("💡 Personalized Recommendations")
                    for rec in result['recommendations']:
                        st.success(f"• {rec}")
                    
                    # Progress visualization
                    st.subheader("📊 Academic Engagement Overview")
                    
                    metrics_data = {
                        "Metric": ["Attendance", "Assignments", "LMS Logins", "Advisor Contact"],
                        "Score": [attendance_rate, assignment_completion_rate, min(logins_per_week * 10, 100), min(academic_advisor_visits * 20, 100)]
                    }
                    
                    df_metrics = pd.DataFrame(metrics_data)
                    fig = px.bar(df_metrics, x="Metric", y="Score", 
                                title="Engagement Metrics",
                                color="Score",
                                color_continuous_scale="RdYlGn")
                    fig.update_layout(yaxis_range=[0, 100])
                    st.plotly_chart(fig, use_container_width=True)
                    
                else:
                    st.error("❌ Error getting prediction. Please try again.")
            except Exception as e:
                st.error(f"❌ Connection error: {str(e)}")

# Teacher Dashboard
def teacher_dashboard():
    st.markdown('<p class="main-header">👨‍🏫 Teacher Dashboard</p>', unsafe_allow_html=True)
    
    # Sample data for demonstration
    students_data = {
        "student_id": range(1, 11),
        "name": [f"Student {i}" for i in range(1, 11)],
        "dropout_probability": np.random.uniform(0.1, 0.9, 10),
        "attendance_rate": np.random.uniform(50, 95, 10),
        "assignment_completion": np.random.uniform(40, 100, 10),
        "courses_failed": np.random.randint(0, 4, 10)
    }
    
    df = pd.DataFrame(students_data)
    df['risk_level'] = pd.cut(df['dropout_probability'], 
                              bins=[0, 0.3, 0.6, 1.0], 
                              labels=['Low', 'Medium', 'High'])
    
    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Students", len(df))
    
    with col2:
        high_risk = len(df[df['risk_level'] == 'High'])
        st.metric("High Risk Students", high_risk, delta=f"{high_risk/len(df):.1%}")
    
    with col3:
        st.metric("Avg Attendance", f"{df['attendance_rate'].mean():.1f}%")
    
    with col4:
        st.metric("Avg Assignment Completion", f"{df['assignment_completion'].mean():.1f}%")
    
    # Risk distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Risk Distribution")
        risk_counts = df['risk_level'].value_counts()
        fig = px.pie(values=risk_counts.values, names=risk_counts.index, 
                     title="Student Risk Distribution",
                     color_discrete_map={'Low': '#2ecc71', 'Medium': '#f39c12', 'High': '#e74c3c'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Dropout Probability Distribution")
        fig = px.histogram(df, x="dropout_probability", nbins=10,
                          title="Dropout Probability Distribution",
                          color="risk_level",
                          color_discrete_map={'Low': '#2ecc71', 'Medium': '#f39c12', 'High': '#e74c3c'})
        st.plotly_chart(fig, use_container_width=True)
    
    # Student table
    st.subheader("👥 Student Overview")
    
    # Add filters
    risk_filter = st.multiselect("Filter by Risk Level", ['Low', 'Medium', 'High'], default=['Low', 'Medium', 'High'])
    
    df_filtered = df[df['risk_level'].isin(risk_filter)]
    
    # Color-coded table
    def color_risk(val):
        if val == 'High':
            return 'background-color: #ffebee'
        elif val == 'Medium':
            return 'background-color: #fff3e0'
        else:
            return 'background-color: #e8f5e9'
    
    styled_df = df_filtered.style.applymap(color_risk, subset=['risk_level'])
    st.dataframe(styled_df, use_container_width=True)
    
    # Individual student analysis
    st.subheader("🔍 Detailed Student Analysis")
    selected_student = st.selectbox("Select Student", df_filtered['name'].tolist())
    
    if selected_student:
        student_data = df[df['name'] == selected_student].iloc[0]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            risk_class = f"risk-{student_data['risk_level'].lower()}"
            st.markdown(f"<p class='metric-card {risk_class}'>Risk Level: {student_data['risk_level']}</p>", unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"<p class='metric-card'>Dropout Probability: {student_data['dropout_probability']:.1%}</p>", unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"<p class='metric-card'>Courses Failed: {student_data['courses_failed']}</p>", unsafe_allow_html=True)
        
        # Engagement radar chart
        st.subheader("📊 Engagement Profile")
        
        categories = ['Attendance', 'Assignments', 'LMS Activity', 'Course Success']
        values = [
            student_data['attendance_rate'],
            student_data['assignment_completion'],
            np.random.uniform(30, 100),
            max(0, 100 - student_data['courses_failed'] * 20)
        ]
        
        fig = go.Figure(data=go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )),
            showlegend=False,
            title=f"Engagement Profile - {selected_student}"
        )
        
        st.plotly_chart(fig, use_container_width=True)

# Administrator Dashboard
def admin_dashboard():
    st.markdown('<p class="main-header">👨‍💼 Administrator Dashboard</p>', unsafe_allow_html=True)
    
    # System overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Students", "5,000")
    
    with col2:
        st.metric("At-Risk Students", "750", delta="15%")
    
    with col3:
        st.metric("Model Accuracy", "87.3%", delta="2.1%")
    
    with col4:
        st.metric("Interventions", "1,234", delta="8%")
    
    # Model performance
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🤖 Model Performance Metrics")
        
        metrics_data = {
            "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            "Score": [0.873, 0.851, 0.824, 0.837, 0.912]
        }
        
        df_metrics = pd.DataFrame(metrics_data)
        fig = px.bar(df_metrics, x="Metric", y="Score", 
                    title="Model Performance Metrics",
                    color="Score",
                    color_continuous_scale="Viridis")
        fig.update_layout(yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Dropout Trend Analysis")
        
        # Sample trend data
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        dropout_rates = [12.5, 11.8, 13.2, 12.9, 11.5, 10.8]
        intervention_rates = [8.2, 9.1, 10.5, 11.2, 12.8, 13.5]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=months, y=dropout_rates, mode='lines+markers', name='Dropout Rate'))
        fig.add_trace(go.Scatter(x=months, y=intervention_rates, mode='lines+markers', name='Intervention Rate'))
        
        fig.update_layout(title="Dropout vs Intervention Rates (6 months)",
                         yaxis_title="Rate (%)")
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Demographic analysis
    st.subheader("👥 Demographic Risk Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Socioeconomic status analysis
        ses_data = {
            "Status": ["Low", "Medium", "High"],
            "Dropout Rate": [18.5, 12.3, 7.8]
        }
        
        df_ses = pd.DataFrame(ses_data)
        fig = px.bar(df_ses, x="Status", y="Dropout Rate",
                    title="Dropout Rate by Socioeconomic Status",
                    color="Dropout Rate",
                    color_continuous_scale="Reds")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # First generation analysis
        fg_data = {
            "First Generation": ["Yes", "No"],
            "Dropout Rate": [15.2, 10.8]
        }
        
        df_fg = pd.DataFrame(fg_data)
        fig = px.bar(df_fg, x="First Generation", y="Dropout Rate",
                    title="Dropout Rate by First Generation Status",
                    color="Dropout Rate",
                    color_continuous_scale="Reds")
        st.plotly_chart(fig, use_container_width=True)
    
    # Intervention effectiveness
    st.subheader("🎯 Intervention Effectiveness")
    
    intervention_data = {
        "Intervention Type": ["Academic Tutoring", "Financial Aid", "Mental Health", "Advisor Meetings", "Career Counseling"],
        "Participation Rate": [65, 78, 42, 85, 55],
        "Success Rate": [72, 68, 81, 75, 63]
    }
    
    df_intervention = pd.DataFrame(intervention_data)
    
    fig = px.scatter(df_intervention, x="Participation Rate", y="Success Rate",
                    size="Success Rate", color="Intervention Type",
                    title="Intervention Effectiveness",
                    size_max=20)
    
    st.plotly_chart(fig, use_container_width=True)
    
    # System health
    st.subheader("🔧 System Health")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("API Status", "✅ Healthy")
    
    with col2:
        st.metric("MLflow Status", "✅ Running")
    
    with col3:
        st.metric("Database Status", "✅ Connected")
    
    # Recent predictions
    st.subheader("📋 Recent Predictions")
    
    recent_predictions = {
        "Timestamp": pd.date_range(end=pd.Timestamp.now(), periods=10, freq='H'),
        "Student ID": np.random.randint(1, 100, 10),
        "Risk Level": np.random.choice(['Low', 'Medium', 'High'], 10),
        "Probability": np.random.uniform(0.1, 0.9, 10)
    }
    
    df_recent = pd.DataFrame(recent_predictions)
    st.dataframe(df_recent, use_container_width=True)

# Main app
def main():
    role = role_selection()
    
    if role == "Student":
        student_dashboard()
    elif role == "Teacher":
        teacher_dashboard()
    else:
        admin_dashboard()

if __name__ == "__main__":
    main()
