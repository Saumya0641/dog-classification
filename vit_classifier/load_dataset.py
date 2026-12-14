
from pathlib import Path
import pandas as pd
from datasets import Dataset, DatasetDict, Image

# Locate split CSV files
SCRIPT_DIR = Path(__file__).resolve().parent
SPLIT_DIR = SCRIPT_DIR / "splits"

# Load CSV files
train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "validation.csv")
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

# Keep only image paths and labels
train_df = train_df[["image_path", "label"]]
val_df = val_df[["image_path", "label"]]
test_df = test_df[["image_path", "label"]]

# Convert to Hugging Face datasets
train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
val_dataset = Dataset.from_pandas(val_df, preserve_index=False)
test_dataset = Dataset.from_pandas(test_df, preserve_index=False)

# Convert image paths into decoded image features
train_dataset = train_dataset.cast_column("image_path", Image())
val_dataset = val_dataset.cast_column("image_path", Image())
test_dataset = test_dataset.cast_column("image_path", Image())

# Rename image_path to image
train_dataset = train_dataset.rename_column("image_path", "image")
val_dataset = val_dataset.rename_column("image_path", "image")
test_dataset = test_dataset.rename_column("image_path", "image")

# Combine datasets
dataset = DatasetDict({
    "train": train_dataset,
    "validation": val_dataset,
    "test": test_dataset
})

# Display information
print(dataset)

print("\nDataset sizes:")
for split in dataset:
    print(f"{split}: {len(dataset[split])}")

print("\nFirst training example:")
sample = dataset["train"][0]
print("Image:", sample["image"])
print("Label:", sample["label"])

print("\nHugging Face dataset loaded successfully!")
