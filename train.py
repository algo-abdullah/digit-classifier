"""
Train a simple dense neural network on MNIST and save it as model.h5
Run this once locally: python train.py
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---- 1. Load data ----
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize pixel values to [0, 1] and flatten 28x28 -> 784
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# ---- 2. Build the model ----
model = keras.Sequential([
    layers.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax"),  # 10 digit classes
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ---- 3. Train ----
history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=128,
    validation_split=0.1,
)

# ---- 4. Evaluate ----
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"\nTest accuracy: {test_acc:.4f}")

# ---- 5. Save ----
model.save("model.h5")
print("Saved trained model to model.h5")
