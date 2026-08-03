"""
scoring.py — compares model output against gold-standard columns.
Pulled out of the original test script so validate_gold.py and any future
per-country validation runs share the exact same scoring logic.
"""

import pandas as pd


def parse_gold_field(value):
    """Gold columns are comma-separated strings; NaN/empty -> []."""
    if pd.isna(value) or not str(value).strip():
        return []
    return [v.strip() for v in str(value).split(",") if v.strip()]


def group_model_output(references):
    """references: list of {"Category": ..., "Regional reference": ...} dicts."""
    grouped = {"C_1": set(), "C_2": set(), "C_3": set()}
    for ref in references:
        cat = ref.get("Category")
        if cat in grouped:
            grouped[cat].add(ref.get("Regional reference"))
    return grouped


def compare_speech(gold_row, model_references, col_map):
    """
    gold_row: one row from the gold-standard DataFrame.
    model_references: list of reference dicts for this speech.
    col_map: dict with keys 'gold_c1', 'gold_c2', 'gold_c3' pointing to
    the actual column names in your gold file.
    Returns a list of per-category comparison dicts.
    """
    gold = {
        "C_1": set(parse_gold_field(gold_row[col_map["gold_c1"]])),
        "C_2": set(parse_gold_field(gold_row[col_map["gold_c2"]])),
        "C_3": set(parse_gold_field(gold_row[col_map["gold_c3"]])),
    }
    model = group_model_output(model_references)

    results = []
    for cat in ["C_1", "C_2", "C_3"]:
        matched = model[cat] & gold[cat]
        missed = gold[cat] - model[cat]
        extra = model[cat] - gold[cat]
        results.append({
            "Category": cat,
            "Gold": sorted(gold[cat]),
            "Model": sorted(model[cat]),
            "Matched": len(matched),
            "Missed": sorted(missed),
            "Extra": sorted(extra),
        })
    return results


def summarize(comparison_df):
    """
    comparison_df: the concatenated output of compare_speech() across all
    speeches, as a DataFrame. Prints and returns precision/recall/F1 per
    category.
    """
    summary = {}
    for cat in ["C_1", "C_2", "C_3"]:
        cat_rows = comparison_df[comparison_df["Category"] == cat]
        tp = cat_rows["Matched"].sum()
        fn = sum(len(m) for m in cat_rows["Missed"])
        fp = sum(len(e) for e in cat_rows["Extra"])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0)

        summary[cat] = {"precision": precision, "recall": recall, "f1": f1,
                         "tp": tp, "fp": fp, "fn": fn}
        print(f"{cat}: precision={precision:.3f} recall={recall:.3f} "
              f"f1={f1:.3f} (tp={tp} fp={fp} fn={fn})")
    return summary