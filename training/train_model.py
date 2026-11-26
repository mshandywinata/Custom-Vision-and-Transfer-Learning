
from pathlib import Path

from mediapipe_model_maker import image_classifier

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset_split"

TRAIN_DIR = DATASET_DIR / "train"
VALIDATION_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

EXPORT_DIR = PROJECT_DIR / "model"

CLASSES = ["mouse", "phone", "bottle"]


def check_dataset():
    for split_dir in [TRAIN_DIR, VALIDATION_DIR, TEST_DIR]:
        for class_name in CLASSES:
            folder = split_dir / class_name

            if not folder.exists():
                raise FileNotFoundError(
                    f"Missing dataset folder: {folder}"
                )

            images = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))

            if not images:
                raise ValueError(
                    f"No images found in {folder}"
                )


def main():
    print("Checking dataset...")
    check_dataset()

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading training dataset...")
    train_data = image_classifier.Dataset.from_folder(
        dirname=str(TRAIN_DIR)
    )

    print("Loading validation dataset...")
    validation_data = image_classifier.Dataset.from_folder(
        dirname=str(VALIDATION_DIR)
    )

    print("Loading testing dataset...")
    test_data = image_classifier.Dataset.from_folder(
        dirname=str(TEST_DIR)
    )

    print("Configuring transfer learning...")

    model_spec = image_classifier.SupportedModels.MOBILENET_V2

    hparams = image_classifier.HParams(
        epochs=20,
        batch_size=16,
        learning_rate=0.001,
        export_dir=str(EXPORT_DIR)
    )

    options = image_classifier.ImageClassifierOptions(
        supported_model=model_spec,
        hparams=hparams
    )

    print("Starting model training...")

    model = image_classifier.ImageClassifier.create(
        train_data=train_data,
        validation_data=validation_data,
        options=options
    )

    print("\nTraining completed!")

    print("Evaluating model on test dataset...")

    loss, accuracy = model.evaluate(test_data)

    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")

    print("\nExporting TensorFlow Lite model...")

    model.export_model(
        model_name="custom_vision_model.tflite"
    )

    print("\nModel exported successfully!")
    print(f"Export directory: {EXPORT_DIR}")


if __name__ == "__main__":
    main()
