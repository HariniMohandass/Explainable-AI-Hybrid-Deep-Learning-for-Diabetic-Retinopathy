import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# =========================
# CONFIG
# =========================
CSV_PATH = "data.csv"              # your csv file
IMAGE_DIR = "images"              # folder with all images
OUTPUT_DIR = "output_dataset"     # where split data will be saved

IMAGE_COL = "image"               # column name in csv
LABEL_COL = "label"               # column name in csv

# =========================
# LOAD CSV
# =========================
df = pd.read_csv(CSV_PATH)

# Optional: shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# =========================
# SPLIT DATA (80/10/10)
# =========================
train_df, temp_df = train_test_split(
    df, test_size=0.2, stratify=df[LABEL_COL], random_state=42
)

val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df[LABEL_COL], random_state=42
)

print("Train:", len(train_df))
print("Val:", len(val_df))
print("Test:", len(test_df))

# =========================
# CREATE FOLDERS
# =========================
def create_folders(base_path):
    for split in ["train", "val", "test"]:
        for cls in range(5):   # classes 0-4
            path = os.path.join(base_path, split, str(cls))
            os.makedirs(path, exist_ok=True)

create_folders(OUTPUT_DIR)

# =========================
# COPY IMAGES FUNCTION
# =========================
def copy_images(df, split_name):
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Copying {split_name}"):
        img_name = str(row[IMAGE_COL])
        label = str(row[LABEL_COL])

        src = os.path.join(IMAGE_DIR, img_name)
        dst = os.path.join(OUTPUT_DIR, split_name, label, img_name)

        if os.path.exists(src):
            shutil.copy(src, dst)
        else:
            print(f"Missing: {src}")

# =========================
# COPY DATA
# =========================
copy_images(train_df, "train")
copy_images(val_df, "val")
copy_images(test_df, "test")

print("\n✅ Dataset split completed successfully!")