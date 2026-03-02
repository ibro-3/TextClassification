import streamlit as st
import numpy as np
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Load models
lstm_model = tf.keras.models.load_model("lstm_model.h5")
rf_model = joblib.load("random_forest_pipeline.pkl")
nb_model = joblib.load("naive_bayes_pipeline.pkl")

# Load tokenizers/vectorizers
tokenizer = joblib.load("tokenizer.pkl")

# App title
st.title("Mental Health Text Classification")

# Input
text = st.text_area("Enter your message", height=150)

# Choose model
model_choice = st.selectbox("Select model", ["LSTM", "Random Forest", "Naive Bayes"])

# Preprocess and Predict

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Define a preprocessing function
def preprocess_text(text):
    # Lowercase
    text = text.lower()

    # Remove URLs and @mentions
    text = re.sub(r'http\S+|www\S+|@\w+', '', text)

    # Remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords and lemmatize
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]

    # Rejoin tokens into cleaned string
    return ' '.join(tokens)

def predict_lstm(text):
    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequence, maxlen=100)
    prediction = lstm_model.predict(padded)
    return np.argmax(prediction), np.max(prediction)

def predict_ml(text, model):
    prediction = model.predict([text])
    proba = model.predict_proba([text]).max()
    return prediction[0], proba

# Trigger
if st.button("Classify"):
    if text.strip() == "":
        st.warning("Please enter some text.")
    else:
        text = preprocess_text(text) 
        if model_choice == "LSTM":
            label, conf = predict_lstm(text)
        elif model_choice == "Random Forest":
            label, conf = predict_ml(text, rf_model)
        else:
            label, conf = predict_ml(text, nb_model)

        if label == 0 : 
            st.success(f"Predicted Class: You have Stress (Confidence: {conf:.2f})")
        elif label == 1 : 
            st.success(f"Predicted Class: You have Depression (Confidence: {conf:.2f})")
        elif label == 2 :
            st.success(f"Predicted Class: You have Bipolar Disorder (Confidence: {conf:.2f})")
        elif label == 3 :
            st.success(f"Predicted Class: You have Personality disorder (Confidence: {conf:.2f})")
        elif label == 4 :
            st.success(f"Predicted Class: You have Anxiety (Confidence: {conf:.2f})")