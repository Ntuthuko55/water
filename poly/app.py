import gradio as gr
import joblib
import numpy as np

# Load the trained Polynomial Regression pipeline
model = joblib.load("polynomial_regression_spi3_model.pkl")


def predict_spi3(
    rainfall,
    rainfall_anomaly,
    rain_intensity,
    min_temp,
    max_temp,
    mean_temp,
    temp_anomaly,
    pet,
    et0,
    humidity,
    solar,
    wind,
    seasonal3,
    seasonal6
):

    features = np.array([[
        rainfall,
        rainfall_anomaly,
        rain_intensity,
        min_temp,
        max_temp,
        mean_temp,
        temp_anomaly,
        pet,
        et0,
        humidity,
        solar,
        wind,
        seasonal3,
        seasonal6
    ]])

    prediction = model.predict(features)[0]

    return f"Predicted SPI-3 = {prediction:.4f}"


demo = gr.Interface(
    fn=predict_spi3,

    inputs=[
        gr.Number(label="Daily Rainfall (mm)"),
        gr.Number(label="Rainfall Anomaly (mm)"),
        gr.Number(label="Rain Intensity (mm/h)"),
        gr.Number(label="Minimum Temperature (°C)"),
        gr.Number(label="Maximum Temperature (°C)"),
        gr.Number(label="Mean Temperature (°C)"),
        gr.Number(label="Temperature Anomaly (°C)"),
        gr.Number(label="Potential Evapotranspiration (mm/day)"),
        gr.Number(label="Reference Evapotranspiration (mm/day)"),
        gr.Number(label="Daily Relative Humidity (%)"),
        gr.Number(label="Solar Radiation (W/m²)"),
        gr.Number(label="Wind Speed at 2 m (m/s)"),
        gr.Number(label="Seasonal Rainfall (3 Months)"),
        gr.Number(label="Seasonal Rainfall (6 Months)")
    ],

    outputs=gr.Textbox(label="Predicted SPI-3"),

    title="Polynomial Regression (Degree 2) - SPI-3 Prediction",

    description="Enter the climate variables below to predict the SPI-3 drought index using a Polynomial Regression model."
)

demo.launch()