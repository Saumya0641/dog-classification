
import torch
from transformers import AutoImageProcessor
from load_dataset import dataset

CHECKPOINT = "google/vit-base-patch16-224-in21k"

image_processor = AutoImageProcessor.from_pretrained(CHECKPOINT)


def transform(examples):
    images = examples["image"]

    inputs = image_processor(
        images=images,
        return_tensors="pt"
    )

    return {
        "pixel_values": inputs["pixel_values"],
        "labels": torch.tensor(examples["label"], dtype=torch.long)
    }


# Apply on-the-fly transformations
for split in dataset:
    dataset[split].set_transform(transform)


if __name__ == "__main__":
    batch = dataset["train"][:4]

    print("Preprocessing successful!")
    print("Pixel values:", batch["pixel_values"].shape)
    print("Labels:", batch["labels"].shape)
    print("Label values:", batch["labels"])
