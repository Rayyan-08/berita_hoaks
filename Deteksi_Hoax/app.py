
import streamlit as st

from utils.preprocessing import preprocessing_title
from utils.model import prediksi_berita


st.set_page_config(
    page_title="Deteksi Berita Hoaks",
    page_icon="🔎",
    layout="centered"
)

st.title("Deteksi Berita Hoaks")
st.write("Masukkan judul berita yang ingin diperiksa.")

judul = st.text_area(
    "Judul Berita",
    placeholder="Masukkan judul berita di sini..."
)

if st.button("Periksa Berita"):
    if not judul.strip():
        st.warning("Masukkan judul berita terlebih dahulu.")

    else:
        # Preprocessing judul
        judul_bersih = preprocessing_title(judul)

        # Prediksi menggunakan BiLSTM
        label, probability = prediksi_berita(judul_bersih)

        st.subheader("Hasil Prediksi")

        if label == "Hoaks":
            st.error("Berita terindikasi HOAKS")
        else:
            st.success("Berita terindikasi VALID")

        st.write(f"Probabilitas Hoaks: {probability:.2%}")
