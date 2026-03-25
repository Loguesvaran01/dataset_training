import streamlit as st
import requests

st.title("Bone Fracture Detection System")

uploaded_file = st.file_uploader("Upload X-ray Image", type=["jpg","png","jpeg"])

if uploaded_file is not None:

    st.image(uploaded_file, caption="Uploaded Image")

    if st.button("Predict"):

        files = {"file": uploaded_file.getvalue()}
        response = requests.post("http://127.0.0.1:8000/predict", files={"file": uploaded_file})

        result = response.json()["prediction"]

        if result == "FRACTURE":
            st.error("⚠ FRACTURE DETECTED")
        else:
            st.success("✅ NORMAL BONE")