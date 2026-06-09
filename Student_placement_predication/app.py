import streamlit as st
import pandas as pd
import joblib

# Load Model
model = joblib.load("placement_model.pkl")

st.set_page_config(
    page_title="Student Placement Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Placement Prediction System")
st.write("Enter student details and predict placement probability.")

# Inputs
cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.0)
internships = st.number_input("Internships", min_value=0, value=1)
projects = st.number_input("Projects", min_value=0, value=2)

aptitude = st.slider("Aptitude Score", 0, 100, 70)
communication = st.slider("Communication Score", 0, 100, 70)
attendance = st.slider("Attendance (%)", 0, 100, 80)

backlogs = st.number_input("Backlogs", min_value=0, value=0)

python_skill = st.selectbox("Python Skill", ["No", "Yes"])
sql_skill = st.selectbox("SQL Skill", ["No", "Yes"])
ml_skill = st.selectbox("ML Skill", ["No", "Yes"])

# Convert Yes/No to 1/0
python_skill = 1 if python_skill == "Yes" else 0
sql_skill = 1 if sql_skill == "Yes" else 0
ml_skill = 1 if ml_skill == "Yes" else 0

# Prediction
if st.button("Predict Placement"):

    student = pd.DataFrame([{
        "CGPA": cgpa,
        "Internships": internships,
        "Projects": projects,
        "AptitudeScore": aptitude,
        "CommunicationScore": communication,
        "Attendance": attendance,
        "Backlogs": backlogs,
        "PythonSkill": python_skill,
        "SQLSkill": sql_skill,
        "MLSkill": ml_skill
    }])

    prediction = model.predict(student)[0]
    probability = model.predict_proba(student)[0][1] * 100

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("✅ Student is likely to be Placed")
    else:
        st.error("❌ Student is likely NOT to be Placed")

    st.metric(
        label="Placement Probability",
        value=f"{probability:.2f}%"
    )

    st.progress(min(int(probability), 100))

    st.write("### Student Details")
    st.dataframe(student)