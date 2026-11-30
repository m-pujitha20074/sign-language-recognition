import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
from sklearn.metrics import confusion_matrix, classification_report

# Model name comes from the command line, e.g. cnn_baseline or cnn_augmented
model_name = sys.argv[1] if len(sys.argv) > 1 else "cnn_baseline"

# Labels 0-24 map to A-Y, skipping J (label 9), because J and Z need motion
label_to_letter = {label: chr(65 + label) for label in range(25) if label != 9}

# Load test data and the saved model
test = pd.read_csv("data/sign_mnist_test.csv")
y_true = test["label"].values
X_test = test.drop("label", axis=1).values.reshape(-1, 28, 28, 1) / 255.0

model = keras.models.load_model(f"models/{model_name}.keras")
y_pred = np.argmax(model.predict(X_test), axis=1)

# Only the 24 labels that actually occur
used = sorted(label_to_letter.keys())
names = [label_to_letter[l] for l in used]

print(f"Model: {model_name}")
print(classification_report(y_true, y_pred, labels=used, target_names=names, zero_division=0))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=used)
fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(names)))
ax.set_yticks(range(len(names)))
ax.set_xticklabels(names)
ax.set_yticklabels(names)
ax.set_xlabel("Predicted letter")
ax.set_ylabel("True letter")
ax.set_title(f"Confusion matrix: {model_name}")
fig.colorbar(im)
plt.tight_layout()

os.makedirs("results", exist_ok=True)
plt.savefig(f"results/confusion_matrix_{model_name}.png", dpi=150)
plt.show()