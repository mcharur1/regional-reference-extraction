"""
scoring.py — reference-level precision/recall/F1

Match: EXACT STRING on (category, extracted_text) -- "United States" != "United States of America"
Normalization: beyond strip() and lower().
TP: perfect match between gold and prediction.
FN: gold entry with no matching prediction. Lower recall (often lower precision if wrongly spelled).
FP: prediction with no matching gold. Lower precision (often lower recall if wrongly spelled).
"""

import json
import re
from collections import Counter
from pathlib import Path
import pandas as pd

#### Gold file parsing

def parse_gold_field(value):
    if pd.isna(value) or not str(value).strip():
        return []
    quoted_matches = re.findall(r'"([^"]*)"', str(value))
    if quoted_matches:
        return [m.strip() for m in quoted_matches if m.strip()]
    return [v.strip() for v in str(value).split(",") if v.strip()]


def get_word_location(text, reference, start_from=0):
    if not isinstance(text, str) or not reference:
        return -1, start_from
    pos = text.find(reference, start_from)
    if pos == -1:
        pos = text.find(reference)
        if pos == -1:
            return -1, start_from
    word_loc = len(text[:pos].split()) + 1
    return word_loc, pos + len(reference)


def convert_excel_to_json(excel_path, output_json_path=None, col_map=None,
                           text_col="text", id_col="idx"):
    excel_path = Path(excel_path)
    df = pd.read_excel(excel_path)

    if col_map is None:
        col_map = {"C_1": df.columns[3], "C_2": df.columns[4], "C_3": df.columns[5]}

    results = {}
    for _, row in df.iterrows():
        speech_id = str(row[id_col])
        speech_text = str(row[text_col]) if pd.notna(row[text_col]) else ""

        speech_refs = []
        ref_id = 1
        for cat, col_name in col_map.items():
            search_pos = 0
            for ref in parse_gold_field(row.get(col_name)):
                loc, search_pos = get_word_location(speech_text, ref, search_pos)
                speech_refs.append({
                    "reference_id": ref_id,
                    "extracted_text": ref,
                    "location": loc,
                    "category": cat,
                })
                ref_id += 1
        results[speech_id] = speech_refs

    if output_json_path:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Saved converted gold JSON to: {output_json_path}")

    return results


### Scoring

def _to_key(ref):
    text = (ref.get("extracted_text") or "").strip().lower()
    category = ref.get("category")
    return (category, text)


def score_speech(pred_refs, gold_refs, by_category=True):
    pred_counts = Counter(_to_key(r) for r in pred_refs)
    gold_counts = Counter(_to_key(r) for r in gold_refs)

    all_keys = set(pred_counts) | set(gold_counts)

    tp = fp = fn = 0
    matched_pairs, extra_predictions, missed_references = [], [], []

    for key in all_keys:
        p_count = pred_counts.get(key, 0)
        g_count = gold_counts.get(key, 0)
        matched = min(p_count, g_count)
        surplus_pred = p_count - matched   # over-predicted -> FP
        surplus_gold = g_count - matched   # under-predicted -> FN

        tp += matched
        fp += surplus_pred
        fn += surplus_gold

        if matched:
            matched_pairs.append({"category": key[0], "text": key[1], "count": matched})
        if surplus_pred:
            extra_predictions.append({"category": key[0], "text": key[1], "count": surplus_pred})
        if surplus_gold:
            missed_references.append({"category": key[0], "text": key[1], "count": surplus_gold})

    if tp == 0 and fp == 0 and fn == 0:
        status = "no_references_either_side"
        precision = recall = f1 = None
    else:
        status = "evaluated"
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        precision, recall, f1 = round(precision, 3), round(recall, 3), round(f1, 3)

    result = {
        "status": status, "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "matched_pairs": matched_pairs,
        "extra_predictions": extra_predictions,   # false positives, by key
        "missed_references": missed_references,   # false negatives, by key
    }

    if by_category:
        result["by_category"] = {}
        for cat in ["C_1", "C_2", "C_3"]:
            cat_pred = Counter({k: v for k, v in pred_counts.items() if k[0] == cat})
            cat_gold = Counter({k: v for k, v in gold_counts.items() if k[0] == cat})
            cat_keys = set(cat_pred) | set(cat_gold)

            c_tp = c_fp = c_fn = 0
            for key in cat_keys:
                p_count, g_count = cat_pred.get(key, 0), cat_gold.get(key, 0)
                matched = min(p_count, g_count)
                c_tp += matched
                c_fp += p_count - matched
                c_fn += g_count - matched

            if c_tp == 0 and c_fp == 0 and c_fn == 0:
                result["by_category"][cat] = {"status": "no_references_either_side"}
                continue
            p = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
            r = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
            f1c = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            result["by_category"][cat] = {
                "status": "evaluated", "tp": c_tp, "fp": c_fp, "fn": c_fn,
                "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1c, 3),
            }

    return result


def score_all(preds, golds):
    common_ids = sorted(set(map(str, preds.keys())) & set(map(str, golds.keys())))

    by_speech = {}
    tot_tp = tot_fp = tot_fn = 0
    for sid in common_ids:
        speech_score = score_speech(preds.get(sid, []), golds.get(sid, []))
        by_speech[sid] = speech_score
        tot_tp += speech_score["tp"]
        tot_fp += speech_score["fp"]
        tot_fn += speech_score["fn"]

    precision = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    recall = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    overall = {
        "tp": tot_tp, "fp": tot_fp, "fn": tot_fn,
        "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
        "total_speeches_compared": len(common_ids),
        "speeches_evaluated": sum(1 for s in by_speech.values() if s["status"] == "evaluated"),
        "speeches_no_references": sum(1 for s in by_speech.values()
                                       if s["status"] == "no_references_either_side"),
    }
    return {"overall": overall, "by_speech": by_speech}


### TP FP FN Audit

def export_audit_csv(score_report, output_path):
    """
    Check pairs of gold and prediction that match and which ones created FP or FN.
    """
    rows = []
    for speech_id, speech_score in score_report["by_speech"].items():
        for m in speech_score.get("matched_pairs", []):
            rows.append({"speech_id": speech_id, "outcome": "TP (matched)",
                         "category": m["category"], "text": m["text"], "count": m["count"]})
        for e in speech_score.get("extra_predictions", []):
            rows.append({"speech_id": speech_id, "outcome": "FP (model extra)",
                         "category": e["category"], "text": e["text"], "count": e["count"]})
        for miss in speech_score.get("missed_references", []):
            rows.append({"speech_id": speech_id, "outcome": "FN (model missed)",
                         "category": miss["category"], "text": miss["text"], "count": miss["count"]})

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Saved audit trail ({len(df)} rows) to: {output_path}")
    return df