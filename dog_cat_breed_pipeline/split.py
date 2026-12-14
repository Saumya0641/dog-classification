import csv
import random
import shutil
from pathlib import Path

SRC = Path("clean")
DST = Path("dataset")

MIN_IMAGES = 150
SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError("clean/ not found. Run clean_crop.py first.")

    if abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) > 1e-9:
        raise ValueError("Train, validation and test ratios must sum to 1.")

    # Rebuild output to avoid stale class folders from previous runs.
    if DST.exists():
        shutil.rmtree(DST)

    kept = []
    dropped = []

    for class_dir in sorted(p for p in SRC.iterdir() if p.is_dir()):
        images = sorted(class_dir.glob("*.jpg"))
        count = len(images)

        if count < MIN_IMAGES:
            dropped.append((class_dir.name, count))
            continue

        rng = random.Random(f"{SEED}-{class_dir.name}")
        rng.shuffle(images)

        n_train = int(count * TRAIN_RATIO)
        n_val = int(count * VAL_RATIO)

        partitions = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }

        for split_name, split_images in partitions.items():
            output_dir = DST / split_name / class_dir.name
            output_dir.mkdir(parents=True, exist_ok=True)
            for image_path in split_images:
                shutil.copy2(image_path, output_dir / image_path.name)

        kept.append((
            class_dir.name,
            count,
            len(partitions["train"]),
            len(partitions["val"]),
            len(partitions["test"]),
        ))

    report_path = Path("reports")
    report_path.mkdir(exist_ok=True)
    csv_path = report_path / "split_report.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["breed", "total", "train", "val", "test", "status"])
        for row in kept:
            writer.writerow([*row, "KEPT"])
        for breed, count in dropped:
            writer.writerow([breed, count, 0, 0, 0, "DROPPED"])

    print("\n=== KEPT CLASSES ===")
    for breed, total, train, val, test in kept:
        print(f"{breed:36s} total={total:5d} train={train:5d} val={val:5d} test={test:5d}")

    print("\n=== DROPPED CLASSES ===")
    for breed, count in dropped:
        print(f"{breed:36s} images={count}")

    print("\n=== SUMMARY ===")
    print(f"Retained classes: {len(kept)}")
    print(f"Dropped classes:  {len(dropped)}")
    print(f"Total images:     {sum(row[1] for row in kept)}")
    print(f"Training:         {sum(row[2] for row in kept)}")
    print(f"Validation:       {sum(row[3] for row in kept)}")
    print(f"Testing:          {sum(row[4] for row in kept)}")
    print(f"Report saved:     {csv_path}")


if __name__ == "__main__":
    main()
