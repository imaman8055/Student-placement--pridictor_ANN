import streamlit as st
import numpy as np
import joblib
import tensorflow as tf


st.title(
    "Student Placement Prediction"
)

st.write(
    "Enter student details to predict placement probability."
)



model = tf.keras.models.load_model(
    "placement_ann_model.keras"
)




scaler = joblib.load(
    "scaler.pkl"
)




cgpa = st.number_input(
    "CGPA",
    min_value=0.0,
    max_value=10.0,
    value=7.5
)


internships = st.number_input(
    "Number of Internships",
    min_value=0,
    max_value=10,
    value=1
)


projects = st.number_input(
    "Number of Projects",
    min_value=0,
    max_value=20,
    value=2
)


coding_score = st.number_input(
    "Coding Score",
    min_value=0,
    max_value=100,
    value=60
)


aptitude_score = st.number_input(
    "Aptitude Score",
    min_value=0,
    max_value=100,
    value=60
)




if st.button(
    "Predict Placement"
):


   

    student_data = np.array([[
        cgpa,
        internships,
        projects,
        coding_score,
        aptitude_score
    ]])


   

    student_scaled = scaler.transform(
        student_data
    )


   

    probability = model.predict(
        student_scaled,
        verbose=0
    )[0][0]


    st.write(
        "Placement Probability:",
        round(
            float(probability) * 100,
            2
        ),
        "%"
    )


   

    if probability >= 0.5:

        st.success(
            "Student is likely to be Placed 🎉"
        )

    else:

        st.error(
            "Student is likely to be Not Placed"
        )