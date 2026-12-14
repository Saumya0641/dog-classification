
import torch
from transformers import (
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    default_data_collator
)

from preprocess_dataset import dataset
from model import model
from metrics import compute_metrics


# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT_DIR = "./vit_classifier/checkpoints"
FINAL_MODEL_DIR = "./vit_classifier/final_model"

BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 2

EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

EARLY_STOPPING_PATIENCE = 2


# ==========================================
# 2. TRAINING ARGUMENTS
# ==========================================

training_args = TrainingArguments(

    # Output directory
    output_dir=OUTPUT_DIR,

    # Training configuration
    num_train_epochs=EPOCHS,

    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,

    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,

    warmup_ratio=0.1,

    # Evaluation
    eval_strategy="epoch",

    # Checkpoint saving
    save_strategy="epoch",
    save_total_limit=2,

    # Best model selection
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    greater_is_better=True,

    # Logging
    logging_strategy="steps",
    logging_steps=25,
    logging_dir="./vit_classifier/logs",

    # Mixed precision
    fp16=torch.cuda.is_available(),

    # Data loading
    dataloader_num_workers=0,

    # Hugging Face dataset already contains pixel_values
    remove_unused_columns=False,

    # Disable external experiment tracking
    report_to="none"
)


# ==========================================
# 3. INITIALIZE TRAINER
# ==========================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=dataset["train"],

    eval_dataset=dataset["validation"],

    data_collator=default_data_collator,

    compute_metrics=compute_metrics,

    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
            early_stopping_threshold=0.001
        )
    ]
)


# ==========================================
# 4. START TRAINING
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("GOOGLE ViT - DOG BREED CLASSIFICATION")
    print("=" * 60)

    print("\nHardware Information")

    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():

        print("GPU:", torch.cuda.get_device_name(0))

        print(
            "VRAM:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / 1024**3,
                2
            ),
            "GB"
        )

    print("\nDataset Information")

    print("Training images:", len(dataset["train"]))
    print("Validation images:", len(dataset["validation"]))
    print("Test images:", len(dataset["test"]))

    print("\nTraining Configuration")

    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Gradient accumulation:", GRADIENT_ACCUMULATION_STEPS)
    print("Effective batch size:", BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)
    print("Mixed precision:", training_args.fp16)

    print("\nStarting model training...")

    # Train the model
    train_result = trainer.train()

    print("\nTraining completed!")

    print("\nTraining metrics:")

    for key, value in train_result.metrics.items():
        print(f"{key}: {value}")

    # Save best model
    trainer.save_model(FINAL_MODEL_DIR)

    # Save image processor alongside model
    from preprocess_dataset import image_processor

    image_processor.save_pretrained(FINAL_MODEL_DIR)

    print("\nBest checkpoint:")
    print(trainer.state.best_model_checkpoint)

    print("\nFinal model saved at:")
    print(FINAL_MODEL_DIR)

    print("\nAll done!")
