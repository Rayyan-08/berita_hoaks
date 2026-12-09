
import os
import json
import joblib
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences


# Lokasi folder model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")


# Memuat konfigurasi
with open(os.path.join(MODEL_DIR, "config.json"), "r") as file:
    config = json.load(file)


# Memuat model BiLSTM
model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "bilstm_model.keras")
)


# Memuat tokenizer
tokenizer = joblib.load(
    os.path.join(MODEL_DIR, "tokenizer.pkl")
)


# Mengambil konfigurasi
MAX_LEN = config["MAX_LEN"]
OOV_INDEX = config["OOV_INDEX"]
THRESHOLD = config["threshold"]


def prediksi_berita(judul):
    # Mengubah teks menjadi sequence
    sequence = tokenizer.texts_to_sequences([judul])

    # Menangani teks yang tidak menghasilkan token
    if len(sequence[0]) == 0:
        sequence = [[OOV_INDEX]]

    # Padding sequence
    padded = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    # Prediksi model
    probability = float(
        model.predict(padded, verbose=0)[0][0]
    )

    # Menentukan label
    if probability >= THRESHOLD:
        label = "Hoaks"
    else:
        label = "Valid"

    return label, probability
