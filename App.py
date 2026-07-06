# app.py

import streamlit as st

st.set_page_config(page_title="Smart Agri Advisor", layout="centered")

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Choose a module", ["Home", "Crop Recommendation", "Fertilizer Recommendation", "Nutrient Deficiency Detection"])

# Home Page
if page == "Home":
    st.title("🌾 Smart Agriculture Advisor")
    st.write("""
    Welcome to the Smart Agri System!

    Select a module from the sidebar to get started:
    - Recommend suitable crops based on soil and weather.
    - Suggest fertilizers based on current soil nutrient values.
    - Detect nutrient deficiencies using deep learning.
    """)

# Crop Recommendation
elif page == "Crop Recommendation":
    import pickle
    model = pickle.load(open("Crop_Recommendation_System.pkl", "rb"))

    st.header("🌱 Crop Recommendation System")

    N = st.number_input("Nitrogen", 0, 140, key="crop_N")
    P = st.number_input("Phosphorus", 5, 145, key="crop_P")
    K = st.number_input("Potassium", 5, 205, key="crop_K")
    temperature = st.slider("Temperature (°C)", 10.0, 45.0, key="crop_temp")
    humidity = st.slider("Humidity (%)", 10.0, 100.0, key="crop_humidity")
    ph = st.slider("pH", 3.5, 9.5, key="crop_ph")
    rainfall = st.slider("Rainfall (mm)", 20.0, 300.0, key="crop_rainfall")

    if st.button("Predict Crop"):
        input_data = [[N, P, K, temperature, humidity, ph, rainfall]]
        result = model.predict(input_data)
        st.success(f"✅ Recommended Crop: **{result[0]}**")

# Fertilizer Recommendation
elif page == "Fertilizer Recommendation":
    import numpy as np
    import pickle

    st.header("🧪 Fertilizer Recommendation System")

    try:
        # Load encoders and model
        le_crop = pickle.load(open("fertilizer_model/crop_label_encoder.pkl", "rb"))
        crop_options = list(le_crop.classes_)  # Defined safely inside the block
        model = pickle.load(open("fertilizer_model/fertilizer_model.pkl", "rb"))
        le_fert = pickle.load(open("fertilizer_model/fertilizer_label_encoder.pkl", "rb"))

        # Selectbox for crop input
        crop = st.selectbox("Select Crop", crop_options)

        # Nutrient inputs
        N = st.number_input("Nitrogen", 0, 140, key="fert_N")
        P = st.number_input("Phosphorus", 5, 145, key="fert_P")
        K = st.number_input("Potassium", 5, 205, key="fert_K")
        ph = st.slider("pH", 3.5, 9.5, key="fert_ph")

        if st.button("Recommend Fertilizer"):
            crop_encoded = le_crop.transform([crop])[0]
            input_data = np.array([[crop_encoded, N, P, K, ph]])
            pred = model.predict(input_data)
            predicted_fertilizer = le_fert.inverse_transform(pred)[0]
            st.success(f"✅ Recommended Fertilizer: **{predicted_fertilizer}**")

    except Exception as e:
        st.error(f"❌ Error: {e}")


# Nutrient Deficiency Detection
elif page == "Nutrient Deficiency Detection":
    import pickle
    import numpy as np
    from tensorflow.keras.models import load_model

    scaler = pickle.load(open("Nutrient_Deficiency_Model/scaler.pkl", "rb"))
    pca = pickle.load(open("Nutrient_Deficiency_Model/pca.pkl", "rb"))
    nn_model = load_model("Nutrient_Deficiency_Model/Nutrient_Deficiency_Model.h5")

    st.header("🧬 Nutrient Deficiency Detection")

    N = st.number_input("Nitrogen", 0, 140, key="def_N")
    P = st.number_input("Phosphorus", 5, 145, key="def_P")
    K = st.number_input("Potassium", 5, 205, key="def_K")
    temperature = st.slider("Temperature (°C)", 10.0, 45.0, key="def_temp")
    humidity = st.slider("Humidity (%)", 10.0, 100.0, key="def_humidity")
    ph = st.slider("pH", 3.5, 9.5, key="def_ph")
    rainfall = st.slider("Rainfall (mm)", 20.0, 300.0, key="def_rainfall")

    if st.button("Detect Deficiency"):
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        scaled = scaler.transform(input_data)
        reduced = pca.transform(scaled)
        prediction = nn_model.predict(reduced)
        class_label = np.argmax(prediction, axis=1)[0]

        labels = ['No Deficiency', 'Nitrogen Deficiency', 'Phosphorus Deficiency', 'Potassium Deficiency']
        st.info(f"🧬 Detected: **{labels[class_label]}**")
