
from transformers import AutoImageProcessor
from PIL import Image

CHECKPOINT = "google/vit-base-patch16-224-in21k"

# Load Google's pretrained image processor
image_processor = AutoImageProcessor.from_pretrained(CHECKPOINT)

print("Image processor loaded successfully!")
print("\nProcessor configuration:")
print(image_processor)

# Test with one image from our dataset
from load_dataset import dataset

sample_image = dataset["train"][0]["image"]

# Process the image
inputs = image_processor(images=sample_image, return_tensors="pt")

print("\nProcessed image:")
print("Pixel values shape:", inputs["pixel_values"].shape)
print("Data type:", inputs["pixel_values"].dtype)
print("Image mode:", sample_image.mode)
