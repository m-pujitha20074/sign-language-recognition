import json
import time
from collections import Counter, deque

import cv2
import keras
import mediapipe as mp
import numpy as np

model = keras.models.load_model("models/landmark_mlp.keras")
with open("models/landmark_labels.json") as f:
    letters = json.load(f)

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
)

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
               (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def normalise(pts, w, h, mirror):
    """Same recipe as extract_landmarks.py, but in pixel units so the
    wide camera frame doesn't stretch the hand."""
    wrist = pts[0]
    xs = [(p.x - wrist.x) * w for p in pts]
    ys = [(p.y - wrist.y) * h for p in pts]
    zs = [(p.z - wrist.z) * w for p in pts]
    size = (xs[9] ** 2 + ys[9] ** 2) ** 0.5 or 1e-6
    out = []
    for x, y, z in zip(xs, ys, zs):
        if mirror:
            x = -x
        out += [x / size, y / size, z / size]
    return out


cap = cv2.VideoCapture(0)
history = deque(maxlen=7)     # smooths flicker between frames
mirror = False

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]

        # Predict on the raw (un-flipped) frame, then flip only for display
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))
        display = cv2.flip(frame, 1)

        label = "No hand found"
        if result.hand_landmarks:
            pts = result.hand_landmarks[0]
            xy = [(int(w - p.x * w), int(p.y * h)) for p in pts]
            for a, b in CONNECTIONS:
                cv2.line(display, xy[a], xy[b], (0, 255, 0), 2)
            for pt in xy:
                cv2.circle(display, pt, 4, (0, 0, 255), -1)

            feats = np.array(normalise(pts, w, h, mirror), dtype="float32").reshape(1, -1)
            probs = model(feats, training=False).numpy()[0]
            idx = int(np.argmax(probs))
            history.append(idx)
            best = Counter(history).most_common(1)[0][0]
            label = f"{letters[best]}  (now: {letters[idx]} {probs[idx] * 100:.0f}%)"
        else:
            history.clear()

        cv2.putText(display, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
        cv2.putText(display, f"mirror input: {mirror} (m = toggle, q = quit)",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("Landmark sign demo", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("m"):
            mirror = not mirror

cap.release()
cv2.destroyAllWindows()
