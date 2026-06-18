import os
import numpy as np
from PIL import Image

import torch

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
VAL_DIR = R"C:\Users\harin\Downloads\aptos2019-blindness-detection\split_dataset_folderclasses\val"   # folder: 0,1,2,3,4
IMG_SIZE = 224
ZOOM_FACTOR = 0.1
FILL_THRESHOLD = 10

# ─────────────────────────────────────────────
# 1. CONSTANT FILLING (remove black regions)
# ─────────────────────────────────────────────
def constant_filling(img, threshold=FILL_THRESHOLD):
    img_array = np.array(img, dtype=np.float32)

    # mean color excluding dark pixels
    valid_pixels = img_array[img_array.mean(axis=-1) > threshold]

    if len(valid_pixels) == 0:
        mean_color = np.array([128, 128, 128])
    else:
        mean_color = valid_pixels.mean(axis=0)

    mask = img_array.mean(axis=-1) <= threshold
    img_array[mask] = mean_color

    return Image.fromarray(img_array.astype(np.uint8))


# ─────────────────────────────────────────────
# 2. IMAGE ZOOM (center crop + resize)
# ─────────────────────────────────────────────
def image_zoom(img, zoom_factor=ZOOM_FACTOR):
    w, h = img.size

    crop_w = int(w * zoom_factor / 2)
    crop_h = int(h * zoom_factor / 2)

    img = img.crop((crop_w, crop_h, w - crop_w, h - crop_h))

    return img.resize((w, h), Image.LANCZOS)


# ─────────────────────────────────────────────
# 3. FULL PREPROCESS FUNCTION
# ─────────────────────────────────────────────
def preprocess_image(path):
    img = Image.open(path).convert("RGB")

    # Step 1: Constant Filling
    img = constant_filling(img)

    # Step 2: Resize (LANCZOS)
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    # Step 3: Zoom
    img = image_zoom(img)

    # Step 4: Final resize
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    # Step 5: Normalize
    img = np.array(img, dtype=np.float32) / 255.0

    # Convert to PyTorch format (C, H, W)
    img = torch.tensor(img).permute(2, 0, 1)

    return img


# ─────────────────────────────────────────────
# 4. LOAD VALIDATION DATASET
# ─────────────────────────────────────────────
def load_validation_dataset(val_dir):
    images = []
    labels = []

    supported_ext = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

    for class_name in sorted(os.listdir(val_dir)):
        class_path = os.path.join(val_dir, class_name)

        if not os.path.isdir(class_path):
            continue

        label = int(class_name)
        files = [f for f in os.listdir(class_path) if f.lower().endswith(supported_ext)]

        print(f"Class {label}: {len(files)} images")

        for file in files:
            path = os.path.join(class_path, file)

            try:
                img = preprocess_image(path)
                images.append(img)
                labels.append(label)
            except Exception as e:
                print(f"Error: {file} {e}")

    X = torch.stack(images)   # (N, 3, 224, 224)
    y = torch.tensor(labels)  # (N,)

    print(f"\nTotal images loaded: {len(X)}")

    return X, y


# ─────────────────────────────────────────────
# 5. RUN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    X_val, y_val = load_validation_dataset(VAL_DIR)

    print("X shape:", X_val.shape)
    print("y shape:", y_val.shape)