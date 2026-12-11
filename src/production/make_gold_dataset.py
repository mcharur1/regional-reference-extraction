"""
src/production/make_gold_dataset.py

Turns one or more hand-coded gold files (the validation samples) into the SAME
output structure as the production pipeline (final.json + final_references.csv),
so the already-processed speeches can be (a) excluded from the production
batches and (b) merged at the end with the LLM output before geocoding.

Usage (from the repo root or src/production):
    python src/production/make_gold_dataset.py --country mex \
        --gold temp_output/mex_sample180.xlsx temp_output/mex_heldout150.xlsx \
        --run-id mex_gold_validation

Output (src/production/runs/<run_id>/):
    final.json                 one record per speech (same keys as the pipeline's final.json)
    final_references.csv       one row per reference; source = "gold"
    processed_speech_ids.csv   speech ids to EXCLUDE from the production input
    gold_dataset_summary.json  counts and any reference that could not be located
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_core as pc                                     # noqa: E402
from preprocess_speeches import preprocess_row                 # noqa: E402
from common import scoring, mexico_preprocess as mx                                     # noqa: E402

CATEGORY_COLUMNS = {"C_1": 3, "C_2": 4, "C_3": 5}              # same column positions as scoring.py


def _flex(ref):
    """Regex for ref that tolerates different whitespace (newlines, double spaces) in the speech."""
    return r"\s+".join(re.escape(w) for w in ref.split())


def find_positions(text, ref):
    """Start offsets of every occurrence of ref in text. Tries exact case, then case-insensitive,
    both whitespace-tolerant; then two fallbacks for gold strings that rebuild an elided name
    ("Secretaría de Economía (SE)" written in the speech as "...; de Economía (SE)"): the
    reference without its first word, then its trailing parenthesised acronym."""
    candidates = [ref]
    words = ref.split()
    if len(words) > 2:
        candidates.append(" ".join(words[1:]))
    m = re.search(r"\([^()]+\)\s*$", ref)
    if m:
        candidates.append(m.group(0).strip())
    for cand in candidates:
        for flags in (0, re.IGNORECASE):
            pos = [m.start() for m in re.finditer(_flex(cand), text, flags)]
            if pos:
                return pos
    return []


def word_position(text, start):
    """1-based word position of the character offset `start` (same convention as pipeline_core)."""
    n_before = len(text[:start].split())
    mid_token = start > 0 and not text[start - 1].isspace()
    return n_before if (mid_token and n_before) else n_before + 1


def locate_gold_refs(text, refs, blocks=()):
    """refs = [(category, text)] in any order. A reference listed twice gets its 1st and 2nd occurrence."""
    used, out = Counter(), []
    for cat, ref in refs:
        pos = find_positions(text, ref)
        if pos:
            k = used[ref.lower()]
            used[ref.lower()] += 1
            loc = word_position(text, pos[k % len(pos)])
        else:
            loc = None
        out.append({"category": cat, "extracted_text": ref, "location": loc,
                    "source": "gold", "block_type": None})
    out += [{"category": b["category"], "extracted_text": b["extracted_text"], "location": b["location"],
             "source": "preprocess", "block_type": b["block_type"]} for b in blocks]
    out.sort(key=lambda x: (x["location"] is None, x["location"] or 0))
    for n, x in enumerate(out, 1):
        x["reference_id"] = n
    return [{"reference_id": x["reference_id"], **{k: v for k, v in x.items() if k != "reference_id"}} for x in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True)
    ap.add_argument("--gold", nargs="+", required=True, help="gold .xlsx file(s) (text, date, idx, C_1, C_2, C_3, Unclear)")
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()

    country = pc.normalize_country(args.country)
    final, seen, unlocated, n_covered = [], {}, [], 0
    for path in args.gold:
        df = pd.read_excel(path)
        df = df.drop(columns=[c for c in df.columns if str(c).strip().lower() == "language"])   # Swiss agent golds carry a language column; categories are read by position
        for _, row in df.iterrows():
            sid = pc.fmt_id(row["idx"])
            if sid in seen:
                raise ValueError(f"speech {sid} appears in both {seen[sid]} and {path}")
            seen[sid] = path
            text = row["text"] if isinstance(row["text"], str) else ""
            pre = preprocess_row(sid, country, row["date"], text)
            refs = [(cat, r) for cat, ci in CATEGORY_COLUMNS.items()
                    for r in scoring.parse_gold_field(row.iloc[ci])]
            # Same treatment as in validation: a removed procedural block is ONE preprocess entry, and the
            # gold references that sit inside it are dropped (count-aware), exactly as the pipeline would output.
            blocks = pre["blocks"]
            if blocks:
                gold_dicts = [{"category": c, "extracted_text": r} for c, r in refs]
                _, kept, n_cov = mx.exclude_block_covered_references({sid: blocks}, {sid: gold_dicts})
                refs = [(g["category"], g["extracted_text"]) for g in kept[sid]]
                n_covered += n_cov
            located = locate_gold_refs(text, refs, blocks)
            cleaned = pre.get("cleaned_text")
            if cleaned:                                  # gold stores the repaired spelling (rejoined split words): try the cleaned text
                for x in located:
                    if x["location"] is None and x["source"] == "gold":
                        pos = find_positions(cleaned, x["extracted_text"])
                        if pos:
                            x["location"] = word_position(cleaned, pos[0])
                located.sort(key=lambda x: (x["location"] is None, x["location"] or 0))
                for n, x in enumerate(located, 1):
                    x["reference_id"] = n
            unlocated += [(sid, x["category"], x["extracted_text"]) for x in located if x["location"] is None]
            if pre["status"] == pc.STATUS_NOT_ENOUGH:
                status = pc.STATUS_NOT_ENOUGH
            else:
                status = pc.STATUS_PROCESSED if located else pc.STATUS_NO_REFS
            final.append({
                "speech_id": sid, "country": country, "status": status,
                "skip_detail": pre["skip_detail"],
                "preprocess": pre["preprocess"],
                "n_words_original": pre["n_words_original"], "n_words_sent": pre["n_words_sent"],
                "n_llm_refs": 0, "n_preprocess_blocks": len(blocks),
                "meta": pre["meta"],
                "references": located,
                "error": None,
                "run": {"run_id": args.run_id, "prompt_hash": None, "model": "hand-coded gold",
                        "gold_file": Path(path).name},
            })

    out_dir = pc.run_dir(args.run_id)
    (out_dir / "final.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = [{"speech_id": s["speech_id"], "reference_id": x["reference_id"], "country": s["country"], "date": s["meta"]["date"],
             "category": x["category"], "extracted_text": x["extracted_text"], "location": x["location"],
             "source": x["source"], "block_type": x["block_type"]}
            for s in final for x in s["references"]]
    cols = ["speech_id", "reference_id", "country", "date", "category", "extracted_text", "location", "source", "block_type"]
    refs_df = pd.DataFrame(rows, columns=cols)
    refs_df["location"] = refs_df["location"].astype("Int64")
    refs_df.to_csv(out_dir / "final_references.csv", index=False)

    pd.DataFrame([{"speech_id": s["speech_id"], "country": s["country"], "gold_file": s["run"]["gold_file"],
                   "status": s["status"]} for s in final]).to_csv(out_dir / "processed_speech_ids.csv", index=False)

    summary = {"run_id": args.run_id, "n_speeches": len(final),
               "status_counts": dict(Counter(s["status"] for s in final)),
               "n_references": len(rows), "gold_refs_replaced_by_block_entries": n_covered,
               "by_source": dict(Counter(r["source"] for r in rows)), "by_category": dict(Counter(r["category"] for r in rows)),
               "n_references_without_location": len(unlocated), "unlocated": unlocated}
    (out_dir / "gold_dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "unlocated"}, indent=2))
    for u in unlocated:
        print("  not found in speech:", u)
    print(f"Saved in {out_dir}")


if __name__ == "__main__":
    main()
