import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt

# Load Model & Scaler

model = tf.keras.models.load_model("bitcoin_lstm_model.keras")
scaler = joblib.load("scaler.save")


st.title("CryptoCast - Bitcoin Price Prediction")

uploaded_file = st.file_uploader(
    "Upload Bitcoin CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    # Load Dataset

    df = pd.read_csv(uploaded_file)

    # Data Cleaning
   
    df["Price"] = (
        df["Price"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

    # Convert Date
    df["Date"] = pd.to_datetime(
        df["Date"],
        format="%d-%m-%Y"
    )

    # Sort oldest -> latest
    df = df.sort_values("Date")
    df = df.reset_index(drop=True)


    # Dataset Preview

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # Prepare Data

    data = df[["Price"]]

    scaled_data = scaler.transform(data)

    # Last 60 Days
    last_60_days = scaled_data[-60:]

    X_test = np.reshape(
        last_60_days,
        (1, 60, 1)
    )


    # Prediction
   
    prediction = model.predict(
        X_test,
        verbose=0
    )

    prediction = scaler.inverse_transform(
        prediction
    )

 
    # Display Prediction

    st.subheader("Next Day Prediction")

    st.success(
        f"Predicted Bitcoin Price: ${prediction[0][0]:,.2f}"
    )


    # Latest Price

    latest_price = df["Price"].iloc[-1]

    st.info(
        f"Latest Bitcoin Price: ${latest_price:,.2f}"
    )

    # Trend Graph

    st.subheader("Bitcoin Price Trend")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        df["Date"],
        df["Price"]
    )

    ax.set_title("Bitcoin Price History")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")

    st.pyplot(fig)

   
    # Last 10 Records
   
    st.subheader("Latest Records")

    st.dataframe(
        df.tail(10)
    )