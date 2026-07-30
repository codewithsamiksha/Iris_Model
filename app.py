import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load('Model/best_iris_model.pkl')
target_names = ['Setosa', 'Versicolor', 'Virginica']

st.title("🌸 Iris Flower Species Predictor")
st.write("Adjust the sliders below to predict the Iris species:")

# Feature Inputs
sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8)
sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0)
petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.35)
petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.3)

if st.button("Predict"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Species: **{target_names[prediction]}**")