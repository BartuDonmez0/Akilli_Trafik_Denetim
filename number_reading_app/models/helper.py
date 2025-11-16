# models/helper.py

import cv2
import numpy as np
from ultralytics import YOLO


def detect_plate(image, model_path, threshold: float = 0.5):
    """
    image      : PIL.Image (main.py'de Image.open ile gelen)
    model_path : YOLO modelinin .pt dosyası
    threshold  : tespit için minimum güven skoru
    """

    print("[INFO] Image is loading!")
    # PIL -> numpy array
    image_array = np.asarray(image).copy()
    color = (0, 255, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    print("[INFO] Processing is started!")
    model = YOLO(model_path)
    results = model(image_array)[0]  # ilk sonuç

    boxes = results.boxes
    is_detected = False  # bool olsun, daha temiz

    if len(boxes) != 0:
        for box in boxes:
            # Güven skoru ve sınıf
            score = float(box.conf[0])
            if score < threshold:
                continue  # düşük güvendekileri atla

            class_id = int(box.cls[0])
            # Modeldeki class isimleri harf/rakam olmalı: "0","1","A","B" vs.
            class_name = str(results.names.get(class_id, "?"))

            # Kutu koordinatları
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Plakanın üzerindeki karakteri çerçevele
            cv2.rectangle(image_array, (x1, y1), (x2, y2), color, 2)

            # Üzerine sadece karakteri yaz (oran yok!)
            cv2.putText(
                image_array,
                class_name,          # sadece harf/sayı
                (x1, y1 - 10),
                font,
                0.8,
                color,
                2,
                cv2.LINE_AA,
            )

            is_detected = True

    # Hiç tespit yoksa resme yazı yazmıyoruz, Streamlit tarafı "Plaka yok" diyecek.
    return image_array, is_detected
