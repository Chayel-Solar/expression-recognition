import cv2
import mediapipe as mp
import time
import joblib
import pandas as pd

""" 
Change labels and run to train model on expressions.
A graph will appear displaying the importance of each major facial position.
There will also be a summary of the data with the dimensions and precision report.

Click Q when finished.
"""

options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="face_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    output_face_blendshapes=True
)

detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)

dataset = []

"""
Change/add labels and corresponding keys to track other expressions
"""

labels = {
    ord("h"): "happy",
    ord("s"): "surprised",
    ord("n"): "neutral"
}

while True:
    success, frame = camera.read()

    if not success:
        break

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
        for feature in result.face_blendshapes[0]:
            print(feature.category_name, feature.score)

    cv2.imshow("Face Tracker", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key in labels and result.face_blendshapes:

        row = {}

        for feature in result.face_blendshapes[0]:
            row[feature.category_name] = feature.score

        row["label"] = labels[key]

        dataset.append(row)

        print("Recorded:", labels[key], len(dataset))

df = pd.DataFrame(dataset)

df.to_csv("expressions.csv", index=False)

print(df.shape)

camera.release()
detector.close()
cv2.destroyAllWindows()