"""
src/rescore_from_gold.py

Re-parses the gold-standard EXCEL file fresh (after you've hand-corrected
entries following manual review) and re-scores it against the EXISTING
prediction file already saved on disk -- NO LLM call, no cost, no wait.

Run every time you edit the gold Excel and want updated scores:
    python -m src.rescore_from_gold
"""

import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from common import config, scoring, test_prompt.load_speeches

RUN_ID = "" ## THIS MUST BE SET MANUALLY
COUNTRY_KEY = config.COUNTRY
SAMPLE_KEY = 181
RUN_PREFIX = f"{COUNTRY_KEY}_sample{SAMPLE_KEY}_{RUN_ID}"

GOLD_EXCEL_FILE = f"{RUN_PREFIX}.xlsx"   # the file you're hand-editing
COL_MAP = {
    "id": "idx", "text": "text",
    "gold_c1": "Regional References (state, city, minicipality, parishes...)",
    "gold_c2": "Institutional Refereces (schools, museums, factories...)",
    "gold_c3": "Parliamentary Procedural or Government Bodies",
}


def load_predictions():
    path = config.VALIDATION_RESULTS_FOLDER / f"{RUN_ID}/{RUN_PREFIX}_predictions.json" # file updated when reviewing predictions against gold one by one
    if not path.exists():
        raise FileNotFoundError(f"No predictions file at {path} -- this script "
                                 f"only re-scores against EXISTING predictions, "
                                 f"it never calls the model.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def reparse_gold():
    """Re-reads the gold Excel fresh every time -- always reflects your
    latest manual edits, never a stale cached version."""
    excel_path = config.LOCAL_TEMP_FOLDER / RUN_ID / GOLD_EXCEL_FILE
    gold_out_path = config.VALIDATION_RESULTS_FOLDER / f"{RUN_PREFIX}_gold.json"
    return scoring.convert_excel_to_json(
        excel_path, output_json_path=gold_out_path,
        col_map={"C_1": COL_MAP["gold_c1"], "C_2": COL_MAP["gold_c2"], "C_3": COL_MAP["gold_c3"]},
        id_col=COL_MAP["id"], text_col=COL_MAP["text"],
    )


if __name__ == "__main__":
    preds = load_predictions()
    gold = reparse_gold()
    gold_path = config.VALIDATION_RESULTS_FOLDER / RUN_ID / f"{RUN_PREFIX}_gold.json"
    with open(gold_path, "r", encoding="utf-8") as f:
        gold = json.load(f)

    report = scoring.score_all(preds, gold)

    scores_path = config.VALIDATION_RESULTS_FOLDER / RUN_ID / f"{RUN_PREFIX}_scores.json"
    with open(scores_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    audit_path = config.VALIDATION_RESULTS_FOLDER / RUN_ID / f"{RUN_PREFIX}_audit.csv"
    scoring.export_audit_csv(report, audit_path)

    print(f"\nRe-scored {report['overall']['total_speeches_compared']} speeches "
          f"against your latest gold file (no LLM call).")
    print(f"precision={report['overall']['precision']} recall={report['overall']['recall']} "
          f"f1={report['overall']['f1']}")
    print(f"Saved: {scores_path}\nSaved: {audit_path}")