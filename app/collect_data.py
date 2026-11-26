import cv2
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"

# Classification classes
CLASSES = {
    "1": "mouse",
    "2": "phone",
    "3": "bottle"
}

# Create dataset folders if they don't exist
for class_name in CLASSES.values():
    (DATASET_DIR / class_name).mkdir(parents=True, exist_ok=True)


def get_image_count(class_name):
    folder = DATASET_DIR / class_name
    return len(list(folder.glob("*.jpg")))


# Start webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open webcam.")
    exit()

selected_class = None
space_pressed = False

print("=== CUSTOM VISION DATA COLLECTOR ===")
print("1 - Mouse")
print("2 - Phone")
print("3 - Bottle")
print("SPACE - Capture image")
print("Q - Quit")

while True:
    success, frame = camera.read()

    if not success:
        print("Error reading webcam.")
        break

    display = frame.copy()

    # Display selected class
    if selected_class:
        count = get_image_count(selected_class)

        cv2.putText(
            display,
            f"Class: {selected_class.upper()}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"Images: {count}/100",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
    else:
        cv2.putText(
            display,
            "Select a class: 1 / 2 / 3",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

    cv2.imshow("Custom Vision - Data Collection", display)

    key = cv2.waitKey(1) & 0xFF

    # Select classification class
    if key in [ord("1"), ord("2"), ord("3")]:
        selected_class = CLASSES[chr(key)]
        print(f"Selected: {selected_class}")

    # Capture one image per spacebar press
    if key == ord(" ") and not space_pressed:
        space_pressed = True

        if selected_class:
            folder = DATASET_DIR / selected_class
            count = get_image_count(selected_class)

            if count < 100:
                filename = folder / f"{selected_class}_{count + 1:04d}.jpg"

                cv2.imwrite(str(filename), frame)

                print(f"Saved: {filename.name} ({count + 1}/100)")
            else:
                print(f"{selected_class} already has 100 images.")

        else:
            print("Select a class first!")

    # Reset spacebar state after release
    if key != ord(" "):
        space_pressed = False

    # Quit
    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Data collection session ended.")
