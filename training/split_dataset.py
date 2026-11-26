
import random
import shutil
from pathlib import Path

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "dataset_split"

CLASSES = ["mouse", "phone", "bottle"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

random.seed(42)


def split_images(images):
    random.shuffle(images)

    total = len(images)

    train_end = int(total * 0.8)
    val_end = int(total * 0.9)

    return {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }


def main():

    # Prevent accidental duplicate splitting
    if OUTPUT_DIR.exists():
        print("Error: dataset_split already exists.")
        print("Remove it before running this script again.")
        return

    for class_name in CLASSES:

        class_folder = SOURCE_DIR / class_name

        if not class_folder.exists():
            print(f"Missing folder: {class_name}")
            return

        images = [
            file for file in class_folder.iterdir()
            if file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if len(images) < 10:
            print(f"Not enough images in {class_name}")
            return

        splits = split_images(images)

        print(f"\n{class_name.upper()}")

        for split_name, split_images_list in splits.items():

            destination = OUTPUT_DIR / split_name / class_name
            destination.mkdir(parents=True, exist_ok=True)

            for image_path in split_images_list:
                shutil.copy2(image_path, destination / image_path.name)

            print(f"{split_name}: {len(split_images_list)} images")

    print("\nDataset splitting completed!")


if __name__ == "__main__":
    main()
