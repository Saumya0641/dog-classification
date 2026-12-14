# Dog & Cat Breed Classification Dataset Pipeline

A VS Code-ready starter project for collecting, cleaning, reviewing, and splitting a multi-class dog/cat breed dataset.

## Pipeline

1. `scrape.py` — optionally collect extra images from Bing using icrawler.
2. `prepare.py` — download Oxford-IIIT Pet and Stanford Dogs, then map supported breeds.
3. `clean_crop.py` — remove exact duplicates, detect cats/dogs with YOLO11n, and crop the largest detected animal.
4. `dataset_analysis.py` — report image counts and create contact sheets for manual inspection.
5. `split.py` — keep classes above a configurable minimum and create 80/10/10 splits.
6. `verify_dataset.py` — check image readability and split counts.

**Important:** Detection is not breed verification. YOLO detects cat/dog objects, not their breed. Review contact sheets and remove wrongly labelled images before training. This project does not guarantee that web-scraped images have correct labels.

## Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
```

Windows:
```powershell
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install PyTorch using the official selector for your OS/CUDA: https://pytorch.org/get-started/locally/

Then:
```bash
pip install -r requirements.txt
```

For Kaggle downloads, configure the Kaggle API token at:
- Windows: `%USERPROFILE%\.kaggle\kaggle.json`
- Linux/macOS: `~/.kaggle/kaggle.json`

Keep `kaggle.json` private. Never commit it to Git.

## Run

Run from the project root, in this order:

```bash
python prepare.py
python scrape.py
python clean_crop.py
python dataset_analysis.py
```

Inspect the contact sheets under `reports/contact_sheets/`. Correct/remove bad labels manually, then:

```bash
python split.py
python verify_dataset.py
```

`prepare.py` and `scrape.py` can be run in either order. They both add files to `raw/`.

## Configuration

- Edit `TARGETS` and aliases in `breeds.py`.
- Set `MIN_RAW_IMAGES` in `scrape.py`.
- Set `MIN_IMAGES` in `split.py` (default 150 clean images per class).
- Set `CONFIDENCE` and `PADDING` in `clean_crop.py`.

The pipeline intentionally retains only target breeds with enough cleaned images. Missing or underrepresented classes are skipped automatically.

## Dataset layout

```text
raw/<breed>/
clean/<breed>/
dataset/
  train/<breed>/
  val/<breed>/
  test/<breed>/
reports/
  raw_clean_counts.csv
  contact_sheets/
  split_report.csv
```

## Important dataset-quality notes

- Oxford-IIIT Pet contains 37 cat/dog breeds, not all 48 requested labels.
- Stanford Dogs only contributes dog breeds represented in the target mapping.
- Some target breeds may have no source images and will be skipped.
- Alias mappings are approximate. Inspect samples, especially aliases that merge related but distinct breeds.
- Exact MD5 deduplication is done globally during cleaning. Perceptual near-duplicate grouping and cross-split leakage prevention are not implemented in this starter version; add these before treating test accuracy as a rigorous estimate.
- The `clean/` directory is rebuilt each time `clean_crop.py` runs. The `dataset/` directory is rebuilt each time `split.py` runs.
