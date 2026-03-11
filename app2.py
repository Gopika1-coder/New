import streamlit as st
import numpy as np
import joblib

# Page configuration
st.set_page_config(page_title="Placement Prediction", page_icon="🎓")

# Background color CSS
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F3E8FF;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Load saved files
model = joblib.load("placement_model.pkl")
scaler = joblib.load("SCALER.pkl")
encoders = joblib.load("LABEL_ENCODERS.pkl")
target_encoder = joblib.load("TARGET_ENCODERS.pkl")

st.title("Student Placement Prediction App 🎓")

st.write("Enter student details to predict placement status")

# Placement Image
st.image("https://img.freepik.com/free-vector/job-interview-concept-illustration_114360-24598.jpg", 
         caption="Campus Placement Prediction", 
         use_container_width=True)

# User Inputs
gender = st.selectbox("Gender", encoders['gender'].classes_)
branch = st.selectbox("Branch", encoders['branch'].classes_)
cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, step=0.1)
internship_count = st.number_input("Internship Count", min_value=0)
projects = st.number_input("Projects Completed", min_value=0)
workshops = st.number_input("Workshops Attended", min_value=0)
aptitude_score = st.number_input("Aptitude Score", min_value=0)
soft_skills = st.number_input("Soft Skills Rating", min_value=0)
coding = st.slider("Coding Skills Score", 0, 100)
communication = st.slider("Communication Skills Score", 0, 100)


# Encode categorical values
gender = encoders['gender'].transform([gender])[0]
branch = encoders['branch'].transform([branch])[0]

# Create feature array
features = np.array([[gender, branch, cgpa, internship_count,
                      projects, workshops, aptitude_score, soft_skills,coding,communication]])

# Scale features
features = scaler.transform(features)

# Prediction
if st.button("Predict Placement"):
    prediction = model.predict(features)
    result = target_encoder.inverse_transform(prediction)

    st.success(f"Placement Status: {result[0]}")


import streamlit as st
import numpy as np
import joblib

