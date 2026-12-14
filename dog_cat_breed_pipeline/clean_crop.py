import hashlib
import shutil
from pathlib import Path

from PIL import Image, ImageFile
from ultralytics import YOLO

from breeds import TARGETS

RAW = Path("raw")
OUT = Path("clean")

MODEL_NAME = "yolo11n.pt"
CONFIDENCE = 0.50
PADDING = 0.08
MIN_CROP_SIDE = 64

ImageFile.LOAD_TRUNCATED_IMAGES = True


def main() -> None:
    if not RAW.exists():
        raise FileNotFoundError("raw/ not found. Run prepare.py and/or scrape.py first.")

    # Rebuild clean/ so reruns cannot leave stale images behind.
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"Loading detector: {MODEL_NAME}")
    detector = YOLO(MODEL_NAME)

    # Global exact-content deduplication across all target classes.
    seen_hashes = set()

    for breed in TARGETS:
        source = RAW / breed
        destination = OUT / breed
        destination.mkdir(parents=True, exist_ok=True)

        if not source.exists():
            print(f"{breed:36s} no raw folder")
            continue

        saved = 0
        skipped = 0

        for path in sorted(source.iterdir()):
            if not path.is_file():
                continue

            try:
                content = path.read_bytes()
                digest = hashlib.md5(content).hexdigest()
                if digest in seen_hashes:
                    skipped += 1
                    continue

                with Image.open(path) as opened:
                    image = opened.convert("RGB")

                result = detector.predict(
                    source=image,
                    classes=[15, 16],  # COCO: cat=15, dog=16
                    conf=CONFIDENCE,
                    verbose=False,
                )[0]

                if result.boxes is None or len(result.boxes) == 0:
                    skipped += 1
                    continue

                boxes = result.boxes.xyxy.cpu().tolist()
                x1, y1, x2, y2 = max(
                    boxes,
                    key=lambda box: max(0, box[2] - box[0]) * max(0, box[3] - box[1]),
                )

                width = x2 - x1
                height = y2 - y1
                pad_x = width * PADDING
                pad_y = height * PADDING

                left = max(0, int(x1 - pad_x))
                top = max(0, int(y1 - pad_y))
                right = min(image.width, int(x2 + pad_x))
                bottom = min(image.height, int(y2 + pad_y))

                crop = image.crop((left, top, right, bottom))
                if crop.width < MIN_CROP_SIDE or crop.height < MIN_CROP_SIDE:
                    skipped += 1
                    continue

                crop.save(destination / f"{saved:07d}.jpg", format="JPEG", quality=95)
                seen_hashes.add(digest)
                saved += 1

            except Exception as exc:
                skipped += 1
                print(f"Skipped {path.name}: {exc}")

        print(f"{breed:36s} clean={saved:5d} skipped={skipped:5d}")

    print("\nCleaning and cropping complete.")


if __name__ == "__main__":
    main()
