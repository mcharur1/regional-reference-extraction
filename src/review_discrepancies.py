"""
src/review_discrepancies.py

One-speech-at-a-time visual review: gold vs. predicted, side by side, with
matches/misses/extras clearly marked -- plus a "possible near-match" flag
between an FN and an FP in the same category, when they're similar enough
that the difference might be a negligible wording variant (e.g. "X
University in Montreal" vs. "X University, Montreal") rather than a real
miss. This is a REVIEW AID ONLY -- it never changes the strict scoring,
and never auto-resolves anything. You decide what's negligible.

Usage (Jupyter or terminal):
    from src.review_discrepancies import *
    load_data()                  # once, at the start
    review_speech(999999)        # look at one speech
    review_next()                # move to the next unreviewed one
    mark_reviewed(999999, "Sydney/New South Wales pair -- wording, not a miss")
"""

import sys
import json
import difflib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from common import config, scoring

SAMPLE_KEY = 180
RUN_ID = "20260911_095144"
COUNTRY_KEY = config.COUNTRY
RUN_PREFIX = f"{COUNTRY_KEY}_sample{SAMPLE_KEY}_{RUN_ID}"
if COUNTRY_KEY.lower() == "usa": RUN_PREFIX = f"usa_corrected180_{RUN_ID}"  # TEMP-USA: own name for the USA gold/runs; delete this line to revert

NEAR_MATCH_THRESHOLD = 0.5   # similarity ratio above this gets flagged for your eyes

_gold = {}
_preds = {}
_reviewed_path = None
_reviewed = {}


def load_data(run_id=RUN_ID):
    """Loads gold and predictions from validation/results/. Call once
    before reviewing."""
    global _gold, _preds, _reviewed_path, _reviewed

    run_prefix = f"{COUNTRY_KEY}_sample{SAMPLE_KEY}_{run_id}"
    if COUNTRY_KEY.lower() == "usa": run_prefix = f"usa_corrected180_{run_id}"  # TEMP-USA: own name for the USA gold/runs; delete this line to revert
    run_dir = config.local_run_dir(COUNTRY_KEY, run_id) if hasattr(config, "local_run_dir") else (config.VALIDATION_RESULTS_FOLDER / run_id)

    gold_path = run_dir / f"{run_prefix}_gold.json"
    pred_path = run_dir / f"{run_prefix}_predictions.json"
    _reviewed_path = run_dir / f"{run_prefix}_review_log.json"

    with open(gold_path, "r", encoding="utf-8") as f:
        _gold = json.load(f)
    with open(pred_path, "r", encoding="utf-8") as f:
        _preds = json.load(f)

    _reviewed = {}
    if _reviewed_path.exists():
        with open(_reviewed_path, "r", encoding="utf-8") as f:
            _reviewed = json.load(f)

    print(f"Loaded {len(_gold)} gold speeches, {len(_preds)} predicted speeches for run {run_id}.")
    print(f"{len(_reviewed)} already marked reviewed.")


def _similarity(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _find_near_matches(missed, extra):
    """missed, extra: lists of {"category", "text", "count"} dicts (same
    category only, already filtered by caller). Returns pairs above the
    similarity threshold, or where one string contains the other."""
    pairs = []
    for m in missed:
        for e in extra:
            sim = _similarity(m["text"], e["text"])
            contains = m["text"].lower() in e["text"].lower() or e["text"].lower() in m["text"].lower()
            if sim >= NEAR_MATCH_THRESHOLD or contains:
                pairs.append((m, e, round(sim, 2)))
    return pairs


def review_speech(speech_id, show_gold_text=True):
    """Prints a full side-by-side report for one speech."""
    speech_id = str(speech_id)
    gold_refs = _gold.get(speech_id, [])
    pred_refs = _preds.get(speech_id, [])

    result = scoring.score_speech(pred_refs, gold_refs, by_category=True)

    print(f"\n{'='*72}\nSpeech ID: {speech_id}", end="")
    if speech_id in _reviewed:
        print(f"  [REVIEWED: {_reviewed[speech_id]}]")
    else:
        print("  [not yet reviewed]")
    print('='*72)

    if result["status"] == "no_references_either_side":
        print("Both gold and model found NO references. Nothing to review.")
        return result

    cat_labels = {"C_1": "C_1 (Regional Reference)", "C_2": "C_2 (Institutional Reference)",
                  "C_3": "C_3 (Parliamentary Procedural / Government Body)"}

    for cat in ["C_1", "C_2", "C_3"]:
        matched = [m for m in result["matched_pairs"] if m["category"] == cat]
        missed = [m for m in result["missed_references"] if m["category"] == cat]
        extra = [e for e in result["extra_predictions"] if e["category"] == cat]

        if not matched and not missed and not extra:
            continue

        print(f"\n{cat_labels[cat]}")
        for m in matched:
            for _ in range(m["count"]):
                print(f"  ✓ MATCH        {m['text']}")

        near_matches = _find_near_matches(missed, extra)
        flagged_missed_ids = {id(p[0]) for p in near_matches}
        flagged_extra_ids = {id(p[1]) for p in near_matches}

        for miss, extra_item, sim in near_matches:
            print(f"  ⚠ POSSIBLE NEAR-MATCH (similarity {sim}) -- review these two:")
            print(f"      gold missed:  \"{miss['text']}\"")
            print(f"      model extra:  \"{extra_item['text']}\"")

        for m in missed:
            if id(m) not in flagged_missed_ids:
                for _ in range(m["count"]):
                    print(f"  ✗ MISSED (FN)  {m['text']}")

        for e in extra:
            if id(e) not in flagged_extra_ids:
                for _ in range(e["count"]):
                    print(f"  + EXTRA (FP)   {e['text']}")

    print(f"\n  Speech totals: TP={result['tp']} FP={result['fp']} FN={result['fn']} "
          f"| precision={result['precision']} recall={result['recall']} f1={result['f1']}")

    if show_gold_text:
        pass  # add speech text lookup here if you want the raw text printed too

    return result


def list_unreviewed():
    """Speech IDs present in gold that haven't been marked reviewed yet."""
    return [sid for sid in _gold.keys() if sid not in _reviewed]


def review_next():
    """Reviews the next not-yet-reviewed speech, in order."""
    remaining = list_unreviewed()
    if not remaining:
        print("All speeches reviewed.")
        return None
    print(f"({len(remaining)} speeches remaining)")
    return review_speech(remaining[0])


def mark_reviewed(speech_id, note=""):
    """Marks a speech as manually reviewed, with an optional note (e.g.
    'near-match pair confirmed negligible, not a real miss'). Saved
    immediately so progress survives across sessions."""
    speech_id = str(speech_id)
    _reviewed[speech_id] = note or "reviewed"
    with open(_reviewed_path, "w", encoding="utf-8") as f:
        json.dump(_reviewed, f, indent=2, ensure_ascii=False)
    print(f"Marked {speech_id} as reviewed.")


if __name__ == "__main__":
    load_data()
    review_next()