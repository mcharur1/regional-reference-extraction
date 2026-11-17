"""
src/upload_changes_to_dropbox.py

Uploads your LOCAL, hand-edited review files for a run to Dropbox, under
distinct "_reviewed" / "_rescored" names -- the run's ORIGINAL predictions,
gold, and scores files already in Dropbox from test_prompt.py are never
touched. Run this once, when you're done with a round of review.

Run: python -m src.upload_changes_to_dropbox
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from common import config
from common.dropbox_utilities import upload_file

SAMPLE_KEY = 180
RUN_ID = "20260910_091500"   # <-- set to the run you just finished reviewing
COUNTRY_KEY = config.COUNTRY
RUN_PREFIX = f"{COUNTRY_KEY.lower()}_sample{SAMPLE_KEY}"
if COUNTRY_KEY.lower() == "usa": RUN_PREFIX = "usa_corrected180"  # TEMP-USA: own name for the USA gold/runs; delete this line to revert

# local filename -> uploaded filename (this is what enforces "never overwrite originals")
FILES_TO_UPLOAD = {
    "_gold.json":            "_gold_reviewed.json",
    "_predictions.json":     "_predictions_reviewed.json",
    "_rescored.json":        "_rescored.json",
    "_rescored_audit.csv":   "_rescored_audit.csv",
    "_review_log.json":      "_review_log.json",   # from review_discrepancies.py, if present
}


if __name__ == "__main__":
    config.check_config()
    run_dir = config.local_run_dir(COUNTRY_KEY, RUN_ID)
    dropbox_dir = config.dropbox_run_dir(COUNTRY_KEY, RUN_ID)
    stem = f"{RUN_PREFIX}_{RUN_ID}"

    uploaded, skipped = [], []

    for local_suffix, remote_suffix in FILES_TO_UPLOAD.items():
        local_path = run_dir / f"{stem}{local_suffix}"
        if not local_path.exists():
            skipped.append(local_path.name)
            continue

        remote_filename = f"{stem}{remote_suffix}"
        dropbox_path = f"{dropbox_dir}/{remote_filename}"
        upload_file(local_path, dropbox_path)
        uploaded.append(remote_filename)

    print(f"\nUploaded {len(uploaded)} reviewed file(s) to {dropbox_dir}:")
    for name in uploaded:
        print(f"  {name}")
    if skipped:
        print(f"\nSkipped (not found locally, likely not applicable to this run): {skipped}")
    print(f"\nOriginal run files (predictions.json, gold.json, scores.json, "
          f"comparison.csv) were NOT touched -- both versions now sit side by "
          f"side in Dropbox for this run.")