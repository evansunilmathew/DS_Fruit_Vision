from pathlib import Path
import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from cnn_features import extract_cnn_embedding_from_pil

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "images"
MODEL_PATH = BASE_DIR / "fruit_image_model.pkl"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def augment_pil_image(img: Image.Image) -> list[Image.Image]:
    """Generate light training-only variations."""
    rgb = img.convert("RGB")
    variants = [
        rgb,
        ImageOps.mirror(rgb),
        rgb.rotate(-12, resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255)),
        rgb.rotate(12, resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255)),
    ]
    return variants


def collect_image_paths(root_dir: Path):
    paths, labels = [], []
    if not root_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {root_dir}")

    for class_dir in sorted(root_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        for file_path in sorted(class_dir.iterdir()):
            if file_path.suffix.lower() in VALID_EXTS:
                paths.append(file_path)
                labels.append(label)

    return paths, np.asarray(labels)


def main():
    print("Scanning images from:", DATA_DIR)
    paths, labels = collect_image_paths(DATA_DIR)

    if len(paths) == 0:
        raise RuntimeError(
            "No images found. Check that DATA_DIR points to a folder containing fruit subfolders."
        )

    print(f"Found {len(paths)} images across {len(np.unique(labels))} classes: {list(np.unique(labels))}")

    indices = np.arange(len(paths))
    class_counts = {c: int((labels == c).sum()) for c in np.unique(labels)}
    can_stratify = all(cnt >= 2 for cnt in class_counts.values())

    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=labels if can_stratify else None,
    )

    X_train, y_train = [], []
    print("Extracting augmented MobileNetV2 embeddings for training set...")
    for idx in train_idx:
        p = paths[idx]
        y_val_label = labels[idx]
        try:
            with Image.open(p) as img:
                for aug_img in augment_pil_image(img):
                    X_train.append(extract_cnn_embedding_from_pil(aug_img))
                    y_train.append(y_val_label)
        except Exception as exc:
            print(f"Skipping unreadable training image {p}: {exc}")

    X_val, y_val = [], []
    print("Extracting MobileNetV2 embeddings for validation set...")
    for idx in val_idx:
        p = paths[idx]
        y_val_label = labels[idx]
        try:
            with Image.open(p) as img:
                X_val.append(extract_cnn_embedding_from_pil(img.convert("RGB")))
                y_val.append(y_val_label)
        except Exception as exc:
            print(f"Skipping unreadable validation image {p}: {exc}")

    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val)

    base_clf = LinearSVC(C=2.0, random_state=42)
    clf = CalibratedClassifierCV(estimator=base_clf, cv=3, method="sigmoid")

    print("Training classifier...")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"\nValidation Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_val, y_pred, digits=3, zero_division=0))

    joblib.dump(clf, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
