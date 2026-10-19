"""
src/production/backfill_text_hash.py

Adds the text fingerprint (text_hash) to the speeches of an EXISTING dataset folder (e.g. the validation gold
or an older final), using the speech text in data/<code>_full_corpus.rds. After this, preprocess_speeches.py
(--exclude-ids processed_speech_ids.csv) also skips any new speech whose TEXT was already processed under a
different idx. Speeches whose idx is not in the corpus keep an empty hash and are reported.

Usage (from the repo root):
    python src/production/backfill_text_hash.py --country can --folder can_gold_validation \\
        --extra-table temp_output/can_sample180_v8.xlsx temp_output/can_heldout150.xlsx
    python src/production/backfill_text_hash.py --country mex --folder mex_final
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline_core as pc      # noqa: E402

RUNS = Path(__file__).resolve().parent / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True)
    ap.add_argument("--folder", required=True, help="dataset folder under src/production/runs/")
    ap.add_argument("--corpus", default=None, help="default: data/<code>_full_corpus.rds")
    ap.add_argument("--extra-table", nargs="*", default=[],
                    help="more tables with columns text and idx (e.g. the gold .xlsx files) for speeches not in the corpus")
    a = ap.parse_args()
    c = a.country.lower()
    corpus = Path(a.corpus) if a.corpus else SRC.parent / "data" / f"{c}_full_corpus.rds"
    df = pc.load_table(corpus, default_country=c)
    hashes = {pc.fmt_id(i): pc.text_hash(t) for i, t in zip(df["idx"], df["text"])}
    for extra in a.extra_table:
        ex = pc.load_table(extra, default_country=c)
        for i, t in zip(ex["idx"], ex["text"]):
            hashes.setdefault(pc.fmt_id(i), pc.text_hash(t))

    folder = RUNS / a.folder
    recs = json.loads((folder / "final.json").read_text(encoding="utf-8"))
    missing = []
    for r in recs:
        h = hashes.get(str(r["speech_id"]))
        if h:
            r["text_hash"] = h
        else:
            r.setdefault("text_hash", None)
            missing.append(str(r["speech_id"]))
        r.setdefault("duplicate_of", None)
    (folder / "final.json").write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")

    if (folder / "processed_speech_ids.csv").exists():          # a plain merged run has no ids file yet
        ids = pd.read_csv(folder / "processed_speech_ids.csv", dtype={"speech_id": str})
        by = {str(r["speech_id"]): r for r in recs}
        ids["text_hash"] = [by[i].get("text_hash") or "" if i in by else "" for i in ids["speech_id"]]
        ids["duplicate_of"] = [by[i].get("duplicate_of") or "" if i in by else "" for i in ids["speech_id"]]
        ids.to_csv(folder / "processed_speech_ids.csv", index=False)

    dup = pd.Series([r["text_hash"] for r in recs if r.get("text_hash")]).duplicated().sum()
    print(f"{folder.name}: {len(recs)} speeches, {len(recs) - len(missing)} fingerprinted, "
          f"{len(missing)} not found in the corpus, {dup} share their text with another speech in the folder")
    if missing:
        print("  not in corpus (first 10):", missing[:10])


if __name__ == "__main__":
    main()
