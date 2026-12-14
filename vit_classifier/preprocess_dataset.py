
import torch
from torchvision import transforms
from transformers import AutoImageProcessor
from load_dataset import dataset

CHECKPOINT = "google/vit-base-patch16-224-in21k"

image_processor = AutoImageProcessor.from_pretrained(CHECKPOINT)

# Training-only augmentation
train_augmentation = transforms.Compose([
    transforms.RandomResizedCrop(
        size=(224, 224),
        scale=(0.8, 1.0)
    ),
    transforms.RandomHorizontalFlip(p=0.5),
])

# Validation and test: deterministic preprocessing
def process_images(images):
    inputs = image_processor(
        images=images,
        return_tensors="pt"
    )
    return inputs["pixel_values"]


def train_transform(examples):
    augmented_images = [
        train_augmentation(image.convert("RGB"))
        for image in examples["image"]
    ]

    pixel_values = process_images(augmented_images)

    return {
        "pixel_values": pixel_values,
        "labels": torch.tensor(examples["label"], dtype=torch.long)
    }


def evaluation_transform(examples):
    images = [
        image.convert("RGB")
        for image in examples["image"]
    ]

    pixel_values = process_images(images)

    return {
        "pixel_values": pixel_values,
        "labels": torch.tensor(examples["label"], dtype=torch.long)
    }


# Apply the appropriate transformation to each split
dataset["train"].set_transform(train_transform)
dataset["validation"].set_transform(evaluation_transform)
dataset["test"].set_transform(evaluation_transform)


if __name__ == "__main__":
    train_batch = dataset["train"][:4]
    val_batch = dataset["validation"][:4]
    test_batch = dataset["test"][:4]

    print("Preprocessing and augmentation successful!")

    print("\nTraining batch:")
    print("Pixel values:", train_batch["pixel_values"].shape)
    print("Labels:", train_batch["labels"].shape)

    print("\nValidation batch:")
    print("Pixel values:", val_batch["pixel_values"].shape)

    print("\nTest batch:")
    print("Pixel values:", test_batch["pixel_values"].shape)

    print("\nAll three splits processed successfully!")
