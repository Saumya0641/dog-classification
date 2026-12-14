
from pathlib import Path
from PIL import Image
from collections import Counter

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_ROOT = Path(r"C:\Dataset\images")

# Our 15 selected breeds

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

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

total_images = 0
total_corrupt = 0

print("\nDATASET INSPECTION\n")

for breed in SELECTED_BREEDS:
    breed_path = IMAGE_ROOT / breed

    if not breed_path.exists():
        print(f"MISSING FOLDER: {breed}")
        continue

    images = [
        p for p in breed_path.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]

    corrupt = []

    for image_path in images:
        try:
            with Image.open(image_path) as img:
                img.verify()
        except Exception:
            corrupt.append(image_path.name)

    valid_count = len(images) - len(corrupt)
    total_images += valid_count
    total_corrupt += len(corrupt)

    print(f"{breed}")
    print(f"  Images found: {len(images)}")
    print(f"  Valid images: {valid_count}")
    print(f"  Corrupt images: {len(corrupt)}")

print("\nSUMMARY")
print(f"Total valid images: {total_images}")
print(f"Total corrupt images: {total_corrupt}")
