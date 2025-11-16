# main.py

import streamlit as st
from PIL import Image

from models.helper import detect_plate

# Title
st.title("🏎️ Plate Reading System 🏎️")

# Header
st.header("Upload an Image")

# Dosya yükleme
file = st.file_uploader("Bir resim seçin", type=["png", "jpg", "jpeg"])

# YOLO model yolu
model_path = "models/plate_reading.pt"

if file is not None:
    # Orijinal resim
    image = Image.open(file).convert("RGB")

    st.header("Original Image")
    st.image(image, use_container_width=True)

    # Tespit
    st.header("Detection Result")
    detection_result, is_detected = detect_plate(image, model_path)

    # Eğer plaka/karakter tespit edildiyse
    if is_detected:
        st.success("Plaka (karakterler) tespit edildi.")
        # Üzerine kutu ve harf/sayı yazılmış final görüntü
        st.image(detection_result, use_container_width=True)
    else:
        # Sadece mesaj, resim göstermiyoruz
        st.error("Plaka yok.")
else:
    st.info("Lütfen bir resim yükleyin.")
