import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers

# Load data: first column is the label, the other 784 are pixels
train = pd.read_csv("data/sign_mnist_train.csv")
test = pd.read_csv("data/sign_mnist_test.csv")

y_train = train["label"].values
X_train = train.drop("label", axis=1).values.reshape(-1, 28, 28, 1) / 255.0
y_test = test["label"].values
X_test = test.drop("label", axis=1).values.reshape(-1, 28, 28, 1) / 255.0

# Small CNN (25 classes: J and Z are missing because they need motion)
model = keras.Sequential([
    layers.Input((28, 28, 1)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dense(25, activation="softmax"),
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

model.fit(X_train, y_train, epochs=10, batch_size=64, validation_split=0.1)

loss, acc = model.evaluate(X_test, y_test)
print(f"Test accuracy: {acc:.3f}")

model.save("models/cnn_baseline.keras")