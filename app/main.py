
import os
import time

import cv2
import torch
import numpy as np
from PIL import Image
from torch import nn
from torchvision import models, transforms

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "model",
    "custom_vision_model.pth"
)

LABEL_PATH = os.path.join(
    PROJECT_DIR,
    "model",
    "labels.txt"
)

CLASS_NAMES = []

CONFIDENCE_THRESHOLD = 0.50

CAMERA_WIDTH = 960
CAMERA_HEIGHT = 720

WINDOW_NAME = "Custom Vision AI"

IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)

# Debug settings
DEBUG_MODE = True
DEBUG_INTERVAL = 1.0
TOP_K = 3


# ==========================================
# LOAD MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        "Train your model first."
    )

if not os.path.exists(LABEL_PATH):
    raise FileNotFoundError(
        f"Labels not found: {LABEL_PATH}\n"
        "Train your model first."
    )

with open(LABEL_PATH, "r", encoding="utf-8") as file:
    CLASS_NAMES = [
        line.strip()
        for line in file
        if line.strip()
    ]

if not CLASS_NAMES:
    raise ValueError("labels.txt contains no class names.")

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

if checkpoint.get("architecture") != "mobilenet_v2":
    raise ValueError(
        "Unsupported model architecture in checkpoint."
    )

if checkpoint.get("class_names") != CLASS_NAMES:
    raise ValueError(
        "Model class order does not match labels.txt."
    )

INPUT_HEIGHT = checkpoint.get("input_size")

if not isinstance(INPUT_HEIGHT, int) or INPUT_HEIGHT <= 0:
    raise ValueError("Invalid input size in model checkpoint.")

INPUT_WIDTH = INPUT_HEIGHT

model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.last_channel,
    len(CLASS_NAMES)
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

input_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop((INPUT_HEIGHT, INPUT_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGE_MEAN, IMAGE_STD)
])

print("\n========== MODEL INFORMATION ==========")

print("Model loaded successfully.")
print("Architecture: MobileNetV2")
print("Classes:", CLASS_NAMES)
print("Number of classes:", len(CLASS_NAMES))
print("Input dimensions:", INPUT_WIDTH, "x", INPUT_HEIGHT)
print("Inference device:", device)
print("Debug mode:", DEBUG_MODE)


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_frame(frame):

    image = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(image)

    return input_transform(image)


# ==========================================
# INPUT DIAGNOSTICS
# ==========================================

def inspect_input(image):

    print("\n========== INPUT DIAGNOSTICS ==========")

    print("Tensor shape:", tuple(image.shape))
    print("Data type:", image.dtype)
    print("Minimum value:", image.min().item())
    print("Maximum value:", image.max().item())
    print("Mean value:", image.mean().item())
    print("Standard deviation:", image.std().item())


# ==========================================
# PREDICTION
# ==========================================

def predict(frame):

    image = preprocess_frame(frame)

    image = image.unsqueeze(0).to(device)

    start_time = time.perf_counter()

    with torch.inference_mode():

        logits = model(image)

        probabilities = torch.softmax(
            logits[0],
            dim=0
        )

        confidence, predicted_index = probabilities.max(dim=0)

        confidence = float(confidence.item())
        predicted_index = int(predicted_index.item())

    inference_time = (
        time.perf_counter() - start_time
    ) * 1000

    # Debug information
    if DEBUG_MODE:

        print("\n========== LIVE PREDICTION ==========")

        top_count = min(TOP_K, len(CLASS_NAMES))

        top_values, top_indices = torch.topk(
            probabilities,
            top_count
        )

        print("All class probabilities:")

        for index, class_name in enumerate(CLASS_NAMES):

            print(
                f"{class_name}: "
                f"{probabilities[index].item():.4%}"
            )

        print("\nTop predictions:")

        for rank in range(top_count):

            class_index = int(top_indices[rank].item())

            print(
                f"{rank + 1}. "
                f"{CLASS_NAMES[class_index]} - "
                f"{top_values[rank].item():.4%}"
            )

        print("\nPredicted class:", CLASS_NAMES[predicted_index])
        print(f"Confidence: {confidence:.4%}")
        print(f"Inference time: {inference_time:.2f} ms")

    if predicted_index >= len(CLASS_NAMES):
        return "Unknown", confidence

    if confidence < CONFIDENCE_THRESHOLD:
        return "Unknown", confidence

    return CLASS_NAMES[predicted_index], confidence


# ==========================================
# HUD
# ==========================================

def draw_hud(frame, label, confidence, fps):

    height, width, _ = frame.shape

    # Top information panel
    cv2.rectangle(
        frame,
        (0, 0),
        (width, 90),
        (25, 25, 25),
        -1
    )

    # Application title
    cv2.putText(
        frame,
        "CUSTOM VISION AI",
        (25, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # Prediction
    prediction_text = f"OBJECT: {label.upper()}"

    cv2.putText(
        frame,
        prediction_text,
        (25, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 150),
        2
    )

    # Confidence
    confidence_text = (
        f"CONFIDENCE: {confidence * 100:.1f}%"
    )

    cv2.putText(
        frame,
        confidence_text,
        (width - 300, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    # FPS
    fps_text = f"FPS: {fps:.1f}"

    cv2.putText(
        frame,
        fps_text,
        (width - 300, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 150),
        2
    )

    # Bottom panel
    cv2.rectangle(
        frame,
        (0, height - 40),
        (width, height),
        (25, 25, 25),
        -1
    )

    cv2.putText(
        frame,
        "Q: QUIT     F: FULLSCREEN",
        (25, height - 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1
    )

    return frame


# ==========================================
# CAMERA SETUP
# ==========================================

camera = cv2.VideoCapture(0)

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    CAMERA_WIDTH
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    CAMERA_HEIGHT
)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    1100,
    800
)


# ==========================================
# MAIN LOOP
# ==========================================

previous_time = time.perf_counter()

last_debug_time = 0

input_inspected = False

print("\nCustom Vision AI is running.")
print("Press Q to quit.")
print("Press F for fullscreen.")

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read camera frame.")
            break

        # Prediction
        label, confidence = predict(frame)

        # Inspect input only once
        if DEBUG_MODE and not input_inspected:

            image_tensor = preprocess_frame(frame)

            inspect_input(image_tensor)

            input_inspected = True

        # FPS calculation
        current_time = time.perf_counter()

        elapsed = current_time - previous_time

        fps = 1 / elapsed if elapsed > 0 else 0

        previous_time = current_time

        # Draw HUD
        frame = draw_hud(
            frame,
            label,
            confidence,
            fps
        )

        # Display camera
        cv2.imshow(
            WINDOW_NAME,
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("f"):

            current_mode = cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN
            )

            if current_mode == cv2.WINDOW_FULLSCREEN:

                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_NORMAL
                )

            else:

                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN
                )

finally:

    camera.release()

    cv2.destroyAllWindows()

    print("\nCamera closed.")
