import csv
import os
import random
import sys
import time

import mediapipe as mp

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/asl_alphabet"
PER_CLASS = int(sys.argv[2]) if len(sys.argv) > 2 else 500
OUT = "data/landmarks.csv"
MODEL_PATH = "models/hand_landmarker.task"
SKIP = {"J", "Z"}                      # these two letters need motion
IMG_EXT = (".jpg", ".jpeg", ".png")

# Find the letter folders (A, B, C, ...) anywhere under ROOT
class_dirs = {}
for folder, subdirs, files in os.walk(ROOT):
    name = os.path.basename(folder)
    if len(name) == 1 and name.isalpha() and name.isupper() and name not in SKIP:
        if any(f.lower().endswith(IMG_EXT) for f in files):
            class_dirs[name] = folder

if not class_dirs:
    sys.exit(f"No letter folders found under {ROOT}. Check the path.")
print("Letters found:", "".join(sorted(class_dirs)))


def normalise(pts):
    """Move the wrist to (0,0) and scale by hand size, so position and distance don't matter."""
    wrist = pts[0]
    xs = [p.x - wrist.x for p in pts]
    ys = [p.y - wrist.y for p in pts]
    zs = [p.z - wrist.z for p in pts]
    size = (xs[9] ** 2 + ys[9] ** 2) ** 0.5 or 1e-6   # wrist to middle finger base
    out = []
    for x, y, z in zip(xs, ys, zs):
        out += [x / size, y / size, z / size]
    return out


options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3,
)

random.seed(0)
start = time.time()
total_found = total_tried = 0

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker, \
        open(OUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["label"] + [f"f{i}" for i in range(63)])

    for letter in sorted(class_dirs):
        folder = class_dirs[letter]
        images = [x for x in os.listdir(folder) if x.lower().endswith(IMG_EXT)]
        random.shuffle(images)
        found = 0
        for name in images[:PER_CLASS]:
            image = mp.Image.create_from_file(os.path.join(folder, name))
            result = landmarker.detect(image)
            if result.hand_landmarks:
                writer.writerow([letter] + normalise(result.hand_landmarks[0]))
                found += 1
        tried = min(len(images), PER_CLASS)
        total_found += found
        total_tried += tried
        print(f"{letter}: hand found in {found}/{tried} images")

print(f"\nDone: {total_found}/{total_tried} images gave landmarks "
      f"in {time.time() - start:.0f} s. Saved to {OUT}")