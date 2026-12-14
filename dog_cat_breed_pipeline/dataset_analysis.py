import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

from breeds import TARGETS

RAW = Path("raw")
CLEAN = Path("clean")
REPORTS = Path("reports")
SHEET_DIR = REPORTS / "contact_sheets"
SAMPLES_PER_CLASS = 8
THUMB_SIZE = (150, 120)


def count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(1 for p in folder.iterdir() if p.is_file())


def make_contact_sheet(breed: str, folder: Path) -> None:
    images = sorted(folder.glob("*.jpg"))
    if not images:
        return

    random.seed(42)
    selected = random.sample(images, min(SAMPLES_PER_CLASS, len(images)))

    cols = 4
    rows = (len(selected) + cols - 1) // cols
    cell_w, cell_h = 180, 155
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)

    for index, path in enumerate(selected):
        try:
            with Image.open(path) as opened:
                thumb = opened.convert("RGB")
                thumb.thumbnail(THUMB_SIZE)
            x = (index % cols) * cell_w
            y = (index // cols) * cell_h
            sheet.paste(thumb, (x + 10, y + 5))
            draw.text((x + 10, y + 130), path.name[:24], fill="black")
        except Exception:
            continue

    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in breed)
    sheet.save(SHEET_DIR / f"{safe_name}.jpg", quality=90)


def main() -> None:
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS / "raw_clean_counts.csv"

    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["breed", "raw_images", "clean_images"])

        print(f"{'Breed':36s} {'Raw':>8s} {'Clean':>8s}")
        print("-" * 56)

        for breed in TARGETS:
            raw_count = count_images(RAW / breed)
            clean_count = count_images(CLEAN / breed)
            writer.writerow([breed, raw_count, clean_count])
            print(f"{breed:36s} {raw_count:8d} {clean_count:8d}")
            make_contact_sheet(breed, CLEAN / breed)

    print(f"\nCount report: {report_path}")
    print(f"Contact sheets: {SHEET_DIR}")


if __name__ == "__main__":
    main()
