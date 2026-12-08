import cv2
import mediapipe as mp
import time
import pandas as pd
import numpy as np
import joblib
from collections import deque

"""
Run this to start the program.

Click Q when finished.
"""

model = joblib.load("expression_model.pkl")

history = deque(maxlen=10)

options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="face_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    output_face_blendshapes=True
)

detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)

while True:
    success, frame = camera.read()

    if not success:
        break

    # Convert BGR to RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = time.monotonic_ns() // 1_000_000

    result = detector.detect_for_video(image, timestamp)


    if result.face_landmarks:
        height, width = frame.shape[:2]

        for landmark in result.face_landmarks[0]:
            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

    if result.face_blendshapes:

        features = {}

        for feature in result.face_blendshapes[0]:
            features[feature.category_name] = feature.score

        X_live = pd.DataFrame([features])

        X_live = X_live[model.feature_names_in_]

        probabilities = model.predict_proba(X_live)[0]

        history.append(probabilities)
        average = np.mean(history, axis=0)

        prediction = model.classes_[np.argmax(average)]
        confidence = np.max(average)

        if confidence < 0.65:
            prediction = "Uncertain"

        cv2.putText(
            frame,
            f"{prediction}: {confidence:.1%}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    else:
        history.clear()

    cv2.imshow("Live Expression Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
detector.close()
cv2.destroyAllWindows()