from pathlib import Path

from icrawler.builtin import BingImageCrawler

from breeds import TARGETS

RAW = Path("raw")
MIN_RAW_IMAGES = 300
IMAGES_PER_QUERY = 100


def count_files(folder: Path) -> int:
    return sum(1 for path in folder.iterdir() if path.is_file())


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)

    for breed in TARGETS:
        folder = RAW / breed
        folder.mkdir(parents=True, exist_ok=True)

        current = count_files(folder)
        if current >= MIN_RAW_IMAGES:
            print(f"Skipping {breed}: already has {current} raw files")
            continue

        animal = "cat" if breed.endswith("Cat") else "dog"
        queries = [
            f"{breed} {animal}",
            f"{breed} {animal} photo",
            f"{breed} {animal} portrait",
        ]

        print(f"\nScraping {breed}; currently {current} files")

        for query in queries:
            try:
                crawler = BingImageCrawler(
                    storage={"root_dir": str(folder)},
                    log_level=40,
                )
                crawler.crawl(
                    keyword=query,
                    max_num=IMAGES_PER_QUERY,
                    file_idx_offset="auto",
                )
            except Exception as exc:
                print(f"Scrape failed for query '{query}': {exc}")

        print(f"Finished {breed}: {count_files(folder)} raw files")

    print("\nScraping finished. Review image labels and licensing before use.")


if __name__ == "__main__":
    main()
