from pathlib import Path
from PIL import Image, UnidentifiedImageError

DATASET = Path("dataset")
SPLITS = ("train", "val", "test")


def main() -> None:
    if not DATASET.exists():
        raise FileNotFoundError("dataset/ not found. Run split.py first.")

    all_classes = set()
    problems = []
    total = 0

    for split in SPLITS:
        split_dir = DATASET / split
        if not split_dir.exists():
            print(f"Missing split folder: {split_dir}")
            continue

        class_dirs = {p.name for p in split_dir.iterdir() if p.is_dir()}
        all_classes.update(class_dirs)

        split_total = 0
        print(f"\n=== {split.upper()} ===")

        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            count = 0
            for path in class_dir.iterdir():
                if not path.is_file():
                    continue
                try:
                    with Image.open(path) as image:
                        image.verify()
                    count += 1
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    problems.append((str(path), str(exc)))
            split_total += count
            print(f"{class_dir.name:36s} {count:6d}")

        total += split_total
        print(f"Split total: {split_total}")

    print("\n=== SUMMARY ===")
    print(f"Classes found across splits: {len(all_classes)}")
    print(f"Readable images: {total}")
    print(f"Corrupt/unreadable files: {len(problems)}")

    if problems:
        report = Path("reports")
        report.mkdir(exist_ok=True)
        report_path = report / "corrupt_images.txt"
        with report_path.open("w", encoding="utf-8") as file:
            for path, error in problems:
                file.write(f"{path}\t{error}\n")
        print(f"Problem list saved to: {report_path}")

    # Check that every split has the same class set.
    class_sets = []
    for split in SPLITS:
        folder = DATASET / split
        class_sets.append(
            {p.name for p in folder.iterdir() if p.is_dir()} if folder.exists() else set()
        )

    if class_sets and not all(classes == class_sets[0] for classes in class_sets):
        print("WARNING: Class folders are not identical across train/val/test.")
    else:
        print("Class-folder consistency: OK")


if __name__ == "__main__":
    main()
