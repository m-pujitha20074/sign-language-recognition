import os
import time
import urllib.request

import cv2
import mediapipe as mp

MODEL_PATH = "models/hand_landmarker.task"
MODEL_URL = ("https://huggingface.co/litert-community/"
             "MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task")

# Download the hand model once (a few MB)
if not os.path.exists(MODEL_PATH):
    print("Downloading hand model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
)

# Which of the 21 points are joined by lines
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
               (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

        if result.hand_landmarks:
            pts = result.hand_landmarks[0]            # the 21 points
            xy = [(int(p.x * w), int(p.y * h)) for p in pts]
            for a, b in CONNECTIONS:
                cv2.line(frame, xy[a], xy[b], (0, 255, 0), 2)
            for pt in xy:
                cv2.circle(frame, pt, 5, (0, 0, 255), -1)
            wrist = pts[0]
            cv2.putText(frame, f"21 points found. Wrist x={wrist.x:.2f} y={wrist.y:.2f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No hand found", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("MediaPipe test (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()