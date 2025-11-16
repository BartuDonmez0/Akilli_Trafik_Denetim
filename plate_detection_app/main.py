# main.py

import cv2
from PIL import Image
import streamlit as st

from models.helper import detect_plate

# Title
st.title("🏎️ Plate Recognition System 🏎️")

# Header
st.header("Upload an Image")

# Dosya yükleme
file = st.file_uploader("Bir resim seçin", type=["png", "jpg", "jpeg"])

# YOLO model yolu
model_path = "models/plate_detection.pt"

if file is not None:
    # Orijinal resim
    image = Image.open(file).convert("RGB")

    st.header("Original Image")
    st.image(image, use_container_width=True)

    # Tespit
    st.header("Detection Result")
    detection_result, cropped_image, is_detected = detect_plate(image, model_path)

    # Eğer plaka tespit edildiyse
    if is_detected != 0 and cropped_image is not None:
        st.success("Plaka tespit edildi.")
        st.image(detection_result, use_container_width=True)
        st.image(cropped_image, use_container_width=True)

    # Plaka yoksa: sadece 'yok' yaz, görüntü gösterme
    else:
        st.error("Plaka yok.")
else:
    st.info("Lütfen bir resim yükleyin.")
