"""
src/production/download_corpus.py

Downloads <country>_full_corpus.rds from the Dropbox app folder (Apps/entity_extraction_pipeline) into data/.
The app folder is the Dropbox root for the API, so the path is /<code>/<code>_full_corpus.rds.

Usage (from the repo root):
    python src/production/download_corpus.py can por mex
    python src/production/download_corpus.py --all
"""

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))

from common.dropbox_utilities import download_file      # noqa: E402

ALL = ["aus", "can", "che", "esp", "mex", "por", "tur", "usa"]
DATA_DIR = SRC.parent / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("countries", nargs="*", help="three-letter codes, e.g. can por")
    ap.add_argument("--all", action="store_true", help="every country")
    ap.add_argument("--overwrite", action="store_true", help="download again even if the file exists")
    args = ap.parse_args()
    codes = ALL if args.all else args.countries
    if not codes:
        sys.exit("Give one or more country codes, or --all.")
    for c in codes:
        target = DATA_DIR / f"{c}_full_corpus.rds"
        if target.exists() and not args.overwrite:
            print(f"{c}: {target.name} already in data/ (use --overwrite to replace)")
            continue
        try:
            download_file(f"/{c}/{c}_full_corpus.rds", target)
        except Exception as e:
            print(f"{c}: FAILED ({type(e).__name__}: {str(e)[:150]})")


if __name__ == "__main__":
    main()
