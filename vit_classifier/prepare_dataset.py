
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import json

# Dataset location
IMAGE_ROOT = Path(r"C:\Dataset\images")

# Output directory
OUTPUT_DIR = Path(__file__).resolve().parent / "splits"
OUTPUT_DIR.mkdir(exist_ok=True)

SELECTED_BREEDS = [
    "n02086240-Shih-Tzu",
    "n02093256-Staffordshire_bullterrier",
    "n02099267-flat-coated_retriever",
    "n02099429-curly-coated_retriever",
    "n02099601-golden_retriever",
    "n02099712-Labrador_retriever",
    "n02100236-German_short-haired_pointer",
    "n02106550-Rottweiler",
    "n02106662-German_shepherd",
    "n02107142-Doberman",
    "n02108422-bull_mastiff",
    "n02108915-French_bulldog",
    "n02110185-Siberian_husky",
    "n02110958-pug",
    "n02112018-Pomeranian",
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Create label mappings
label2id = {
    breed: idx for idx, breed in enumerate(SELECTED_BREEDS)
}
id2label = {
    idx: breed for breed, idx in label2id.items()
}

# Collect image paths and labels
records = []

for breed in SELECTED_BREEDS:
    folder = IMAGE_ROOT / breed

    if not folder.exists():
        raise FileNotFoundError(f"Missing breed folder: {folder}")

    for image_path in folder.iterdir():
        if image_path.is_file() and image_path.suffix.lower() in EXTENSIONS:
            records.append({
                "image_path": str(image_path),
                "label": label2id[breed],
                "breed": breed
            })

df = pd.DataFrame(records)

print("Total images:", len(df))
print("Total classes:", df["label"].nunique())

# First split: 85% train+validation, 15% test
train_val_df, test_df = train_test_split(
    df,
    test_size=0.15,
    stratify=df["label"],
    random_state=42
)

# Second split: 70% train, 15% validation overall
train_df, val_df = train_test_split(
    train_val_df,
    test_size=0.15 / 0.85,
    stratify=train_val_df["label"],
    random_state=42
)

# Save split files
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# Save class mappings
with open(OUTPUT_DIR / "class_mapping.json", "w") as f:
    json.dump({
        "label2id": label2id,
        "id2label": id2label
    }, f, indent=4)

# Display split sizes
print("\nSPLIT SUMMARY")
print("--------------------")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))
print("Total:", len(train_df) + len(val_df) + len(test_df))

print("\nTraining distribution:")
print(train_df["breed"].value_counts().sort_index())

print("\nValidation distribution:")
print(val_df["breed"].value_counts().sort_index())

print("\nTesting distribution:")
print(test_df["breed"].value_counts().sort_index())

print("\nDataset splits saved successfully!")
