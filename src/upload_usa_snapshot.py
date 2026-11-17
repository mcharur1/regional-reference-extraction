"""Uploads a SNAPSHOT of the USA validation work to Dropbox. Adds files only: nothing is deleted or overwritten
(overwrite=False; existing paths are skipped), local files are untouched, and the master gold is not touched.
Destination: /usa/temp_output/usa_snapshot_20261106/...
   python -m src.upload_usa_snapshot --dry     (just list what would be uploaded)
   python -m src.upload_usa_snapshot           (upload)"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DEST = "/usa/temp_output/usa_snapshot_20261106"
T = ROOT / "temp_output"; RES = ROOT / "src/validation/results/usa"

FILES = {}   # local path -> path under DEST
def add(local, remote):
    p = Path(local)
    if p.exists(): FILES[p] = f"{DEST}/{remote}"
    else: print("  (missing, skipped)", p)

# 1) the 5 hand-coded gold sets (current versions) + backups of the earlier versions of the new ones
for f, n in [("usa_gold_fix/usa_corrected180.xlsx", "gold/usa_corrected180.xlsx"),
             ("usa_heldout/usa_heldout150.xlsx", "gold/usa_heldout150.xlsx"),
             ("usa_ann100/annotation100_gold.xlsx", "gold/annotation100_gold.xlsx"),
             ("usa_ann100/random100_gold.xlsx", "gold/random100_gold.xlsx"),
             ("usa_ann100/final100_gold.xlsx", "gold/final100_gold.xlsx"),
             ("usa_ann100/final100_gold_as_scored.xlsx", "gold/final100_gold_as_scored_before_review.xlsx"),
             ("usa_ann100/delta_final.txt", "gold/final100_delta.txt"),
             ("usa_corpus20k/final100_blank.xlsx", "gold/final100_blank.xlsx")]:
    add(T / f, n)
# 2) the 5K pilot: blank input + analysis tables + the run's outputs (the 262 MB batch_input is NOT uploaded; it can be rebuilt)
for p in sorted((T / "usa_pilot5k").glob("*")):
    if p.is_file(): add(p, f"pilot5k/{p.name}")
run = RES / "20261105_131733"
for p in sorted(run.glob("*")):
    if p.is_file() and not p.name.startswith("batch_input"): add(p, f"pilot5k/run_20261105_131733/{p.name}")
# 3) the final-100 runs (500-word and 400-word) and the prompt/code that produced them
for rid in ["20261105_214829", "20261106_112921"]:
    for p in sorted((RES / rid).glob("*")):
        if p.is_file() and not p.name.startswith("batch_input"): add(p, f"final100_runs/{rid}/{p.name}")
add(ROOT / "prompts/usa.txt", "code/usa_prompt.txt")
add(ROOT / "src/common/generic_drop.py", "code/generic_drop.py")
add(ROOT / "src/validation/batch_validate.py", "code/batch_validate.py")
add(ROOT / "src/production/merge_batch_results.py", "code/merge_batch_results.py")

if __name__ == "__main__":
    total = sum(p.stat().st_size for p in FILES) / 1e6
    print(f"{len(FILES)} files, {total:.1f} MB -> {DEST}")
    if "--dry" in sys.argv:
        for p, r in FILES.items(): print(" ", p.relative_to(ROOT), "->", r)
        sys.exit()
    sys.path.insert(0, str(Path(__file__).parent))
    from common import config
    from common.dropbox_utilities import upload_file, get_client
    import dropbox
    config.check_config()
    dbx = get_client(); ok = skipped = 0
    for p, r in FILES.items():
        try:
            dbx.files_get_metadata(r); print("  exists, skipped:", r); skipped += 1; continue
        except dropbox.exceptions.ApiError:
            pass
        upload_file(p, r, overwrite=False); ok += 1
    print(f"\nDone: {ok} uploaded, {skipped} already there. Nothing deleted.")
