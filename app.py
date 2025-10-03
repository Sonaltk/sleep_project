import streamlit as st
import librosa
import numpy as np
import pickle
import os

# -------------------------------
# Load Trained Model
# -------------------------------
# (After training your Logistic Regression or any model, save it with pickle)
# Example:
# import pickle
# with open("snore_model.pkl", "wb") as f:
#     pickle.dump(model, f)

with open("snore_model.pkl", "rb") as f:
    model = pickle.load(f)

# -------------------------------
# Feature Extraction Function
# -------------------------------
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)  # shape (13,)
    return mfcc_mean.reshape(1, -1)    # reshape for model input

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("😴 Snoring Detection App")
st.write("Upload an audio file (WAV) to check if it's **Snore** or **Non-Snore**.")

uploaded_file = st.file_uploader("Upload Audio", type=["wav"])

if uploaded_file is not None:
    # Save uploaded file temporarily
    temp_path = "temp.wav"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Extract features
    features = extract_features(temp_path)

    # Predict
    prediction = model.predict(features)[0]
    label = "Snore 💤" if prediction == 1 else "Non-Snore 😌"

    st.success(f"Prediction: **{label}**")

    # Optionally play the audio
    st.audio(uploaded_file)
