import json

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras import layers
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

df = pd.read_csv("data/landmarks.csv")
letters = sorted(df["label"].unique())
y = df["label"].map({l: i for i, l in enumerate(letters)}).values
X = df.drop("label", axis=1).values.astype("float32")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 1) Random forest (a simple, quick comparison model)
rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
print("Random forest test accuracy:", round(accuracy_score(y_test, rf.predict(X_test)), 3))

# 2) Small neural network, weighting rare classes (like N) more
weights = compute_class_weight("balanced", classes=np.arange(len(letters)), y=y_train)
model = keras.Sequential([
    layers.Input((63,)),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dense(len(letters), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.fit(X_train, y_train, epochs=60, batch_size=64, validation_split=0.1,
          class_weight=dict(enumerate(weights)), verbose=2)

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Neural net test accuracy: {acc:.3f}")

y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
print(classification_report(y_test, y_pred, target_names=letters, zero_division=0))

# Confusion matrix picture for the report
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(letters)))
ax.set_yticks(range(len(letters)))
ax.set_xticklabels(letters)
ax.set_yticklabels(letters)
ax.set_xlabel("Predicted letter")
ax.set_ylabel("True letter")
ax.set_title("Confusion matrix: landmark neural network")
fig.colorbar(im)
plt.tight_layout()
plt.savefig("results/confusion_matrix_landmark_mlp.png", dpi=150)

model.save("models/landmark_mlp.keras")
with open("models/landmark_labels.json", "w") as f:
    json.dump(letters, f)
print("Saved model and label list.")