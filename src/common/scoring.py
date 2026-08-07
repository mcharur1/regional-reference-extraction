"""
scoring.py – all comparison/scoring logic lives here. Both test_prompt.py (which calls the LLM)
and validate_predictions.py (which doesn't)) call into these same functions to keep matching consistent.
"""

import json
import re
from os import WCONTINUED
from pathlib import Path
import pandas as pd

### PARSING - gold-standard file ###

def parse_gold_field(value):
    """ Extracts double-quoted entities if present, otherwise falls back
    to comma-separated strings; NaN/empty -> []."""
    if pd.isna(value) or not str(value).strip():
        return []
    quoted_matches = re.findall(r'"([^"]*)"', str(value))
    if quoted_matches:
        return [m.strip() for m in quoted_matches if m.strip()]
    return [v.strip() for v in str(value).split(".") if v.strip()]

def get_word_location(text, reference, start_from=0):
    """1-based word position of a reference inside the text, tracking position state so repeated,
    identical references resolve to their correct occurrence rather than finding the first match."""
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
                          text_col="text",id_col="idx"):
    """Converts gold-standard excel file into {speech_id: [reference,...]}, the same format
    as the output produced by the LLM pipeline so they can be scored with identical logic."""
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
                speech_refs.append({"reference_id": ref_id, "extracted_text": ref, "location": loc, "category": cat})
                ref_id += 1
            results[speech_id] = speech_refs

    if output_json_path:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Saved converted gold-standard to: {output_json_path}")
    return results

### SCORING - one speech at a time and aggregated ###
def _as_tuple_set(refs):
    """ A reference is treated as a match only if BOTH category and exact extracted text match the gold-standard
    entry – this is intentionally strict (see note in score_speech)."""
    return {(r.get("Category"), r.get("Regional reference")) for r in refs}

def score_speech(pred_refs, gold_refs, by_category=True):
    """Scores one speech, returning tp/fp/fn, precision, recall, f1, a status flag, and (optionally)
    the same breakdown per C_1/C_2/C_3 category.

    Note on matching: this is exact-string matching on (category, text) – it will not count cases where the model
    reasoned correctly but returned slightly different text (e.g. an enriched "Name, Province" against a bare gold "Name").
    Treat this as a fast signal, manual review is still required to confirm the model's reasoning is correct."""
    pred_set, gold_set = _as_tuple_set(pred_refs), _as_tuple_set(gold_refs)

    if not pred_set and not gold_set:
        result = {"status": "no_references_either_side",
                  "tp": 0, "fp": 0, "fn": 0,
                  "precision": None, "recall": None, "f1": None}
    else:
        tp, fp, fn = len(pred_set & gold_set), len(pred_set - gold_set), len(gold_set - pred_set)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        result = {"status": "evaluated", "tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}

    if by_category:
        result["by_category"] = {}
        for cat in ["C_1", "C_2", "C_3"]:
            cat_pred = {t for t in pred_set if t[0] == cat}
            cat_gold = {t for t in gold_set if t[0] == cat}
            if not cat_pred and not cat_gold:
                result["by_category"][cat] = {"status": "no_references_either_side"}
                continue
            tp, fp, fn = len(cat_pred & cat_gold), len(cat_pred - cat_gold), len(cat_gold - cat_pred)
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            result["by_category"][cat] = {"status": "evaluated", "tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}

    return result

def score_all(preds, golds):
    """Both preds and golds are dictionaries in the form of {speech_id: [reference,...]}, whether they came from the LLM or
    from convert_excel_to_json. Returns {"overall": {...}, "by_speech": {...}}"""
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

def score_prescreen_speech(predicted_has_reference, gold_refs):
    """
    predicted_has_reference: bool, the prescreen's flag for one speech.
    gold_refs: list of reference dicts for that speech.
    """
    gold_has_reference = len(gold_refs) > 0
    if predicted_has_reference and gold_has_reference:
        return "tp"
    elif predicted_has_reference and not gold_has_reference:
        return "fp"   # wasted extraction cost -- annoying, not dangerous
    elif not predicted_has_reference and gold_has_reference:
        return "fn"   # DANGEROUS: real reference, permanently skipped
    else:
        return "tn"


def score_prescreen_all(prescreen_flags, gold):
    """
    prescreen_flags: {speech_id: bool}
    gold: {speech_id: [reference, ...]}
    """
    common_ids = sorted(set(map(str, prescreen_flags.keys())) & set(map(str, gold.keys())))

    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    fn_speech_ids = []

    for sid in common_ids:
        outcome = score_prescreen_speech(prescreen_flags[sid], gold.get(sid, []))
        counts[outcome] += 1
        if outcome == "fn":
            fn_speech_ids.append(sid)

    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "total_speeches": len(common_ids),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),   # <-- the metric that matters most here
        "f1": round(f1, 3),
        "fn_speech_ids": fn_speech_ids,   # inspect these directly, always
        "fraction_flagged_true": round((tp + fp) / len(common_ids), 3) if common_ids else 0.0,
    }