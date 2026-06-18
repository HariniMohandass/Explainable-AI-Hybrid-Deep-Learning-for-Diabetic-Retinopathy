import os
import cv2
import numpy as np
from PIL import Image, ImageFilter
import random
import shutil


TRAIN_DIR  = r"C:\Users\harin\Downloads\aptos2019-blindness-detection\split_dataset_folderclasses\train"
OUTPUT_DIR = r"C:\Users\harin\Downloads\aptos2019-blindness-detection\augmented_dataset\train"


CLASS_MULTIPLIERS = {
    "0": 3,   # 1444 × 3  = ~4332
    "1": 15,  # 296  × 15 = ~4440
    "2": 6,   # 799  × 6  = ~4794
    "3": 30,  # 154  × 30 = ~4620
    "4": 20,  # 236  × 20 = ~4720  ← changed from ×16 to ×20
}
IMG_SIZE = 224  

def constant_filling(img: Image.Image) -> Image.Image:
    
    img_np = np.array(img)
    gray   = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(mask)
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    cropped = img_np[y:y+h, x:x+w]
    return Image.fromarray(cropped)

def resize_lanczos(img: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    
    return img.resize((size, size), resample=Image.LANCZOS)

def zoom_image(img: Image.Image, zoom_factor: float = None) -> Image.Image:
   
    if zoom_factor is None:
        zoom_factor = random.uniform(1.05, 1.25)
    w, h = img.size
    new_w = int(w / zoom_factor)
    new_h = int(h / zoom_factor)
    left  = (w - new_w) // 2
    top   = (h - new_h) // 2
    img   = img.crop((left, top, left + new_w, top + new_h))
    return img.resize((w, h), resample=Image.LANCZOS)

def preprocess_image(img: Image.Image) -> Image.Image:
    
    img = constant_filling(img)       # iv) remove black borders
    img = resize_lanczos(img, IMG_SIZE)  # ii) LANCZOS resample
    return img



def horizontal_flip(img: Image.Image) -> Image.Image:
    return img.transpose(Image.FLIP_LEFT_RIGHT)

def vertical_flip(img: Image.Image) -> Image.Image:
    return img.transpose(Image.FLIP_TOP_BOTTOM)

def random_rotation(img: Image.Image) -> Image.Image:
    """Random Rotation 0–360° clockwise (paper technique i)."""
    angle = random.uniform(0, 360)
    return img.rotate(-angle, expand=False, fillcolor=(0, 0, 0))

def apply_zoom(img: Image.Image) -> Image.Image:
    return zoom_image(img)


AUGMENTATION_POOL = [
    horizontal_flip,
    vertical_flip,
    random_rotation,
    apply_zoom,
    lambda img: horizontal_flip(random_rotation(img)),  # combined
    lambda img: vertical_flip(random_rotation(img)),    # combined
]

def augment_image(img: Image.Image) -> Image.Image:
    """Apply one random augmentation from the paper's pool."""
    fn = random.choice(AUGMENTATION_POOL)
    return fn(img)



def augment_class(class_label: str, multiplier: int):
    src_dir = os.path.join(TRAIN_DIR, class_label)
    dst_dir = os.path.join(OUTPUT_DIR, class_label)
    os.makedirs(dst_dir, exist_ok=True)

    image_files = [f for f in os.listdir(src_dir) if f.lower().endswith('.png')]
    original_count = len(image_files)

    print(f"\nClass {class_label}  Original: {original_count}  {multiplier}  Target: {original_count * multiplier}")

    saved = 0

    
    for fname in image_files:
        src_path = os.path.join(src_dir, fname)
        img = Image.open(src_path).convert("RGB")
        img = preprocess_image(img)
        img.save(os.path.join(dst_dir, fname))
        saved += 1

    
    target = original_count * multiplier
    aug_idx = 0

    while saved < target:
        fname    = random.choice(image_files)
        src_path = os.path.join(src_dir, fname)
        img      = Image.open(src_path).convert("RGB")
        img      = preprocess_image(img)   # preprocess first
        img      = augment_image(img)      # then augment

        base = os.path.splitext(fname)[0]
        out_name = f"{base}_aug{aug_idx:04d}.png"
        img.save(os.path.join(dst_dir, out_name))
        saved  += 1
        aug_idx += 1

    print(f"   Saved {saved} images {dst_dir}")
    return saved

if __name__ == "__main__":
    total = 0
    summary = {}

    for cls, mult in CLASS_MULTIPLIERS.items():
        count = augment_class(cls, mult)
        summary[cls] = count
        total += count

    print("\n" + "="*50)
    print("AUGMENTATION COMPLETE")
    print("="*50)
    CLASS_NAMES = {"0":"No DR", "1":"Mild", "2":"Moderate", "3":"Severe", "4":"PDR"}
    for cls, count in summary.items():
        print(f"  Class {cls} ({CLASS_NAMES[cls]:>10}): {count:>5} images")
    print(f"  {'TOTAL':>16}: {total:>5} images")
    print("="*50)