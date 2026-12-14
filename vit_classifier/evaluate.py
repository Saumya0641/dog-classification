
import json
from pathlib import Path

import numpy as np
import torch

from datasets import DatasetDict
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    Trainer,
    TrainingArguments,
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from load_dataset import dataset


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent

MODEL_DIR = SCRIPT_DIR / "final_model"
MAPPING_PATH = SCRIPT_DIR / "splits" / "class_mapping.json"
OUTPUT_DIR = SCRIPT_DIR / "evaluation_results"

BATCH_SIZE = 8


# --------------------------------------------------
# LOAD CLASS MAPPING
# --------------------------------------------------

with open(MAPPING_PATH, "r") as file:
    mapping = json.load(file)

id2label = {
    int(key): value
    for key, value in mapping["id2label"].items()
}

target_names = [
    id2label[index]
    for index in range(len(id2label))
]


# --------------------------------------------------
# LOAD SAVED IMAGE PROCESSOR
# --------------------------------------------------

print("\nLoading saved image processor...")

image_processor = AutoImageProcessor.from_pretrained(
    MODEL_DIR
)

print("Image processor loaded successfully!")


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

print("\nLoading trained ViT model...")

model = AutoModelForImageClassification.from_pretrained(
    MODEL_DIR
)

print("Trained model loaded successfully!")
print("Number of classes:", model.config.num_labels)


# --------------------------------------------------
# PREPROCESS VALIDATION AND TEST DATA
# --------------------------------------------------

def evaluation_transform(examples):

    images = [
        image.convert("RGB")
        for image in examples["image"]
    ]

    inputs = image_processor(
        images=images,
        return_tensors="pt"
    )

    return {
        "pixel_values": inputs["pixel_values"],
        "labels": torch.tensor(
            examples["label"],
            dtype=torch.long
        )
    }


dataset["validation"].set_transform(evaluation_transform)
dataset["test"].set_transform(evaluation_transform)


# --------------------------------------------------
# CREATE EVALUATION TRAINER
# --------------------------------------------------

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    per_device_eval_batch_size=BATCH_SIZE,
    fp16=torch.cuda.is_available(),
    dataloader_num_workers=0,
    remove_unused_columns=False,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
)


# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_split(split_name, split_dataset):

    print("\n" + "=" * 65)
    print(f"EVALUATING {split_name.upper()} DATASET")
    print("=" * 65)

    predictions_output = trainer.predict(split_dataset)

    logits = predictions_output.predictions
    true_labels = predictions_output.label_ids

    predictions = np.argmax(logits, axis=1)

    accuracy = accuracy_score(
        true_labels,
        predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            true_labels,
            predictions,
            average="weighted",
            zero_division=0
        )
    )

    print("\nOverall Metrics:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nClassification Report:\n")

    report = classification_report(
        true_labels,
        predictions,
        labels=list(range(len(target_names))),
        target_names=target_names,
        zero_division=0
    )

    print(report)

    matrix = confusion_matrix(
        true_labels,
        predictions,
        labels=list(range(len(target_names)))
    )

    print("\nConfusion Matrix:")
    print(matrix)

    # Save evaluation outputs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savetxt(
        OUTPUT_DIR / f"{split_name.lower()}_confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d"
    )

    with open(
        OUTPUT_DIR / f"{split_name.lower()}_report.txt",
        "w"
    ) as file:
        file.write(f"{split_name} Evaluation\n\n")
        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(f"Precision: {precision:.4f}\n")
        file.write(f"Recall: {recall:.4f}\n")
        file.write(f"F1 Score: {f1:.4f}\n\n")
        file.write(report)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# --------------------------------------------------
# RUN EVALUATION
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)
    print("GOOGLE ViT - DOG BREED CLASSIFICATION EVALUATION")
    print("=" * 65)

    print("\nCUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nValidation images:", len(dataset["validation"]))
    print("Test images:", len(dataset["test"]))

    validation_metrics = evaluate_split(
        "Validation",
        dataset["validation"]
    )

    test_metrics = evaluate_split(
        "Test",
        dataset["test"]
    )

    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    print("\nValidation Metrics:")
    for key, value in validation_metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nTest Metrics:")
    for key, value in test_metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nEvaluation completed successfully!")
    print("Results saved in:", OUTPUT_DIR)
