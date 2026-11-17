"""
src/re_score_from_gold.py

Re-scores hand-edited LOCAL gold.json and predictions.json for a given
run_id -- NO LLM call, NO Dropbox interaction (that's upload_changes_to_dropbox.py's
job). The output OVERWRITES on every call, so you can iterate freely while
reviewing -- but the run's ORIGINAL scores.json is never touched, so you
always have both to compare.

Run: python -m src.rescore_from_gold
"""

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from common import config, scoring

COUNTRY_KEY = config.COUNTRY
SAMPLE_KEY = 180
RUN_ID = "20260911_095144"   # <-- set to the run you're reviewing
RUN_PREFIX = f"{COUNTRY_KEY.lower()}_sample{SAMPLE_KEY}"
if COUNTRY_KEY.lower() == "usa": RUN_PREFIX = "usa_corrected180"  # TEMP-USA: own name for the USA gold/runs; delete this line to revert


def filestem():
    return f"{RUN_PREFIX}_{RUN_ID}"


if __name__ == "__main__":
    run_dir = config.local_run_dir(COUNTRY_KEY, RUN_ID)
    stem = filestem()

    gold_path = run_dir / f"{stem}_gold.json"
    pred_path = run_dir / f"{stem}_predictions.json"
    original_scores_path = run_dir / f"{stem}_scores.json"       # never touched
    rescored_path = run_dir / f"{stem}_rescored.json"            # overwritten each run
    audit_path = run_dir / f"{stem}_rescored_audit.csv"          # overwritten each run

    if not gold_path.exists() or not pred_path.exists():
        raise FileNotFoundError(
            f"Expected both {gold_path.name} and {pred_path.name} in {run_dir} -- "
            f"run test_prompt.py for this run_id first, then hand-edit these two files."
        )

    with open(gold_path, "r", encoding="utf-8") as f:
        golds = json.load(f)
    with open(pred_path, "r", encoding="utf-8") as f:
        preds = json.load(f)

    report = scoring.score_all(preds, golds)

    with open(rescored_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    scoring.export_audit_csv(report, audit_path)

    print(f"Re-scored {report['overall']['total_speeches_compared']} speeches "
          f"for run {RUN_ID} (from your hand-edited local files).")
    print(f"precision={report['overall']['precision']} recall={report['overall']['recall']} "
          f"f1={report['overall']['f1']}")

    if original_scores_path.exists():
        with open(original_scores_path, "r", encoding="utf-8") as f:
            original = json.load(f)
        o = original["overall"]
        print(f"\nOriginal (unmodified) scores for comparison: "
              f"precision={o['precision']} recall={o['recall']} f1={o['f1']}")
    else:
        print(f"\n(No original {original_scores_path.name} found to compare against.)")

    print(f"\nSaved (overwritten): {rescored_path.name}, {audit_path.name}")
    print(f"Untouched: {original_scores_path.name}")