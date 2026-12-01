import cv2
import numpy as np
import keras

model = keras.models.load_model("models/cnn_augmented_v2.keras")

# Labels 0-24 map to A-Y, skipping J (label 9)
label_to_letter = {label: chr(65 + label) for label in range(25) if label != 9}

cap = cv2.VideoCapture(0)
x1, y1, x2, y2 = 100, 100, 400, 400   # the box where you show your hand

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)          # mirror view, like a selfie

    # Crop the box, make it grayscale, shrink to 28x28 like the dataset
    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (28, 28)) / 255.0
    cv2.imshow("model input", cv2.resize((small * 255).astype("uint8"), (280, 280)))
    
    probs = model.predict(small.reshape(1, 28, 28, 1), verbose=0)[0]
    pred = int(np.argmax(probs))
    letter = label_to_letter.get(pred, "?")
    confidence = probs[pred] * 100

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, f"{letter} ({confidence:.0f}%)", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Sign language demo (press q to quit)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()