
import json
from pathlib import Path
from transformers import AutoModelForImageClassification

CHECKPOINT = "google/vit-base-patch16-224-in21k"
NUM_LABELS = 15

SCRIPT_DIR = Path(__file__).resolve().parent
MAPPING_PATH = SCRIPT_DIR / "splits" / "class_mapping.json"

with open(MAPPING_PATH, "r") as file:
    mapping = json.load(file)

# Convert JSON keys to integers for Hugging Face
id2label = {
    int(key): value
    for key, value in mapping["id2label"].items()
}

label2id = {
    key: int(value)
    for key, value in mapping["label2id"].items()
}

assert len(id2label) == NUM_LABELS, "Expected exactly 15 classes"

model = AutoModelForImageClassification.from_pretrained(
    CHECKPOINT,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True
)

if __name__ == "__main__":
    print("Pretrained ViT model loaded successfully!")
    print("Number of classes:", model.config.num_labels)
    print("Model checkpoint:", CHECKPOINT)
    print("\nClass mapping:")

    for class_id, breed in id2label.items():
        print(f"{class_id}: {breed}")
