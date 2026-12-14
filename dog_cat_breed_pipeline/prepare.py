import hashlib
import shutil
from pathlib import Path

import kagglehub
from torchvision.datasets import OxfordIIITPet

from breeds import KEY, TARGETS, norm

RAW = Path("raw")
RAW.mkdir(parents=True, exist_ok=True)


def save_pil_image(image, breed: str, filename: str) -> None:
    folder = RAW / breed
    folder.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(folder / filename, format="JPEG", quality=95)


def prepare_oxford() -> None:
    print("\n=== Oxford-IIIT Pet ===")
    for split in ("trainval", "test"):
        dataset = OxfordIIITPet(root="oxford", split=split, download=True)
        matched = 0

        for index, (image, label) in enumerate(dataset):
            source_name = dataset.classes[label]
            breed = KEY.get(norm(source_name))
            if breed is None:
                continue

            save_pil_image(image, breed, f"ox_{split}_{index}.jpg")
            matched += 1

        print(f"Oxford {split}: saved {matched} mapped images")


def prepare_stanford() -> None:
    print("\n=== Stanford Dogs (Kaggle) ===")
    root = Path(kagglehub.dataset_download("jessicali9530/stanford-dogs-dataset"))
    print(f"Downloaded dataset location: {root}")

    matched_breeds = set()
    copied = 0

    # Stanford Dogs commonly has folders like n02085620-Chihuahua.
    for folder in root.rglob("*"):
        if not folder.is_dir():
            continue

        name = folder.name
        if "-" not in name or not name.startswith("n"):
            continue

        source_breed = name.split("-", 1)[1]
        breed = KEY.get(norm(source_breed))
        if breed is None:
            continue

        images = list(folder.glob("*.jpg")) + list(folder.glob("*.JPEG")) + list(folder.glob("*.jpeg"))
        if not images:
            continue

        destination = RAW / breed
        destination.mkdir(parents=True, exist_ok=True)

        for image_path in images:
            try:
                # Content hash avoids collisions when different source folders reuse filenames.
                digest = hashlib.md5(image_path.read_bytes()).hexdigest()
                target = destination / f"sd_{digest}.jpg"
                if target.exists():
                    continue
                shutil.copy2(image_path, target)
                copied += 1
            except OSError as exc:
                print(f"Could not copy {image_path}: {exc}")

        matched_breeds.add(breed)

    print(f"Stanford images copied: {copied}")
    print(f"Stanford target breeds matched: {len(matched_breeds)}")
    for breed in sorted(matched_breeds):
        print(" -", breed)


def print_raw_summary() -> None:
    print("\n=== RAW DATA SUMMARY ===")
    for breed in TARGETS:
        folder = RAW / breed
        count = sum(1 for p in folder.iterdir() if p.is_file()) if folder.exists() else 0
        print(f"{breed:36s} {count:6d}")


if __name__ == "__main__":
    prepare_oxford()
    try:
        prepare_stanford()
    except Exception as exc:
        print("\nStanford Dogs download failed.")
        print("Check Kaggle credentials and dataset access.")
        print(f"Details: {exc}")

    print_raw_summary()
