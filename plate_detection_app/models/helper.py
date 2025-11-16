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
    is_detected = len(boxes)
    cropped_image = None

    if is_detected != 0:
        for box in boxes:
            # Kutu koordinatları
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Güven skoru ve sınıf
            score = float(box.conf[0])
            class_id = int(box.cls[0])

            if score >= threshold:
                # Plakayı kırp
                cropped_image = image_array[y1:y2, x1:x2]

                # Kutu çiz
                cv2.rectangle(image_array, (x1, y1), (x2, y2), color, 2)

                # Etiket yaz
                class_name = results.names[class_id]
                score_percent = score * 100
                text = f"{class_name}: %{score_percent:.2f}"
                cv2.putText(
                    image_array,
                    text,
                    (x1, y1 - 10),
                    font,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

    # Hiç kutu yoksa veya threshold altında kaldıysa
    if is_detected == 0 or cropped_image is None:
        text = "No Detection"
        cv2.putText(
            image_array,
            text,
            (10, 30),
            font,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    return image_array, cropped_image, is_detected
