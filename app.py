import streamlit as st
import pandas as pd
import joblib

model = joblib.load('models/best_model.pkl')
selected_features = joblib.load('models/selected_features.pkl')
encoder = joblib.load('models/onehot_encoder.pkl')

st.title("EcoType - Forest Cover Type Prediction")
st.write("Enter the cartographic features below to predict the forest cover type.")

col1, col2 = st.columns(2)

with col1:
    elevation = st.number_input("Elevation (meters)", min_value=0, max_value=4000, value=2500)
    aspect = st.number_input("Aspect (degrees)", min_value=0, max_value=360, value=180)
    slope = st.number_input("Slope (degrees)", min_value=0, max_value=90, value=10)
    h_hydro = st.number_input("Horizontal Distance To Hydrology", min_value=0, max_value=2000, value=200)
    v_hydro = st.number_input("Vertical Distance To Hydrology", min_value=-500, max_value=1000, value=50)
    h_road = st.number_input("Horizontal Distance To Roadways", min_value=0, max_value=8000, value=1000)

with col2:
    h_fire = st.number_input("Horizontal Distance To Fire Points", min_value=0, max_value=8000, value=1000)
    shade_9 = st.number_input("Hillshade 9am (0-255)", min_value=0, max_value=255, value=200)
    shade_noon = st.number_input("Hillshade Noon (0-255)", min_value=0, max_value=255, value=220)
    shade_3 = st.number_input("Hillshade 3pm (0-255)", min_value=0, max_value=255, value=140)
    wilderness = st.selectbox("Wilderness Area", [1, 2, 3, 4])
    soil = st.selectbox("Soil Type", list(range(1, 41)))

if st.button("Predict Cover Type"):
    input_df = pd.DataFrame({
        'Elevation': [elevation], 'Aspect': [aspect], 'Slope': [slope],
        'Horizontal_Distance_To_Hydrology': [h_hydro],
        'Vertical_Distance_To_Hydrology': [v_hydro],
        'Horizontal_Distance_To_Roadways': [h_road],
        'Hillshade_9am': [shade_9], 'Hillshade_Noon': [shade_noon], 'Hillshade_3pm': [shade_3],
        'Horizontal_Distance_To_Fire_Points': [h_fire],
        'Wilderness_Area': [wilderness], 'Soil_Type': [soil]
    })

    cat_encoded = encoder.transform(input_df[['Wilderness_Area', 'Soil_Type']])
    cat_encoded_df = pd.DataFrame(
        cat_encoded,
        columns=encoder.get_feature_names_out(['Wilderness_Area', 'Soil_Type'])
    )

    full_input = pd.concat(
        [input_df.drop(columns=['Wilderness_Area', 'Soil_Type']), cat_encoded_df],
        axis=1
    )

    for col in selected_features:
        if col not in full_input.columns:
            full_input[col] = 0

    final_input = full_input[selected_features]

    prediction = model.predict(final_input)[0]
    st.success(f"Predicted Cover Type: **{prediction}**")