# ======================================
# Train Emotion Detection Model (CNN)
# ======================================

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.optimizers import Adam
import os

# -------------------------------
# Dataset Path
# -------------------------------
train_dir = "mooddataset/train"
test_dir = "mooddataset/test"

if not os.path.exists(train_dir):
    raise FileNotFoundError("❌ 'train' folder not found inside mooddataset/")
if not os.path.exists(test_dir):
    raise FileNotFoundError("❌ 'test' folder not found inside mooddataset/")

# -------------------------------
# Data Preprocessing
# -------------------------------
train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(48, 48),
    batch_size=64,
    color_mode="grayscale",
    class_mode="categorical"
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(48, 48),
    batch_size=64,
    color_mode="grayscale",
    class_mode="categorical"
)

# -------------------------------
# CNN Model
# -------------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')  # 7 emotions
])

# -------------------------------
# Compile & Train
# -------------------------------
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

epochs = 30
history = model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=epochs
)

# -------------------------------
# Save Model
# -------------------------------
os.makedirs("models", exist_ok=True)
model.save("models/emotion_model.keras")

print("✅ Model trained and saved successfully at 'models/emotion_model.keras'")
