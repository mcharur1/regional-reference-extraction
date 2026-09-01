import json
from pathlib import Path
import test_prompt

# Script directory where the files live
TEMP_FOLDER = Path(__file__).resolve().parent / "validation" / "results"

pred_path = TEMP_FOLDER / f"{test_prompt.COUNTRY_KEY}_sample{test_prompt.SAMPLE_KEY}_predictions.json"
gold_path = TEMP_FOLDER / f"{test_prompt.COUNTRY_KEY}_sample{test_prompt.SAMPLE_KEY}_gold.json"

with open(pred_path, "r", encoding="utf-8") as f:
    preds = json.load(f)
with open(gold_path, "r", encoding="utf-8") as f:
    golds = json.load(f)

# Common speech IDs present in both files
common_ids = set(map(str, preds.keys())) & set(map(str, golds.keys()))


def calc_metrics(tp, fp, fn, tn):
    p = round(tp / (tp + fp), 3) if (tp + fp) > 0 else 0.0
    r = round(tp / (tp + fn), 3) if (tp + fn) > 0 else 0.0
    f1 = round((2 * p * r) / (p + r), 3) if (p + r) > 0 else 0.0

    # Status message for empty/no-reference cases
    status = "Truth and Predicted found no references" if (tp == 0 and fp == 0 and fn == 0 and tn > 0) else "Evaluated"

    return {
        "status": status,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": p,
        "recall": r,
        "f1": f1,
    }


def score_items(pred_list, gold_list):
    """Scores single list of predictions against gold items."""
    # Check if both are empty
    if not pred_list and not gold_list:
        return 0, 0, 0, 1  # TP=0, FP=0, FN=0, TN=1

    p_set = {(item.get("Category"), item.get("Regional reference")) for item in pred_list}
    g_set = {(item.get("Category"), item.get("Regional reference")) for item in gold_list}

    tp = len(p_set & g_set)
    fp = len(p_set - g_set)
    fn = len(g_set - p_set)
    tn = 0
    return tp, fp, fn, tn


by_speech = {}
tot_tp, tot_fp, tot_fn, tot_tn = 0, 0, 0, 0

for sid in common_ids:
    pred_item = preds.get(sid, preds.get(int(sid) if sid.isdigit() else sid, []))
    gold_item = golds.get(sid, golds.get(int(sid) if sid.isdigit() else sid, []))

    tp, fp, fn, tn = score_items(pred_item, gold_item)
    by_speech[sid] = calc_metrics(tp, fp, fn, tn)

    tot_tp += tp
    tot_fp += fp
    tot_fn += fn
    tot_tn += tn

results = {
    "overall": calc_metrics(tot_tp, tot_fp, tot_fn, tot_tn),
    "by_speech": by_speech,
}

output_path = TEMP_FOLDER / "canada_score_results.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(f"Scored {len(common_ids)} common speeches. Saved results to: {output_path}")