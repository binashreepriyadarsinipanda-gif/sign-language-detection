from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
MODEL_PATH = PROJECT_DIR / "sign_language_model2.pkl"
IMAGE_SIZE = (64, 64)
CLASSES = ("hello", "i_love_you", "no", "thank_you", "yes")


def load_data():
    images = []
    labels = []

    for label in CLASSES:
        class_directory = DATASET_DIR / label
        image_paths = sorted(class_directory.glob("*.jpg"))

        if not image_paths:
            print(f"Warning: no JPG images found in {class_directory}")
            continue

        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Warning: could not read {image_path}")
                continue

            image = cv2.resize(image, IMAGE_SIZE)
            images.append(image.flatten())
            labels.append(label)

    if not images:
        raise RuntimeError("No valid training images were found in the dataset directory.")

    return np.asarray(images), np.asarray(labels)


def train_model():
    features, labels = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, predictions, zero_division=0))

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
