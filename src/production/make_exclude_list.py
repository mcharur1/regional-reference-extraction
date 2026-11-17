"""
make_exclude_list.py - build an --exclude-ids csv that also covers waves that are submitted
but not finalized yet (so the next wave does not sample the same speeches).

    python src/production/make_exclude_list.py --country can --runs can_w2
    python src/production/preprocess_speeches.py ... --exclude-ids src/production/runs/can_exclude_pending.csv ...

Output = <code>_final/processed_speech_ids.csv  +  every speech (and text hash) of the listed runs.
Same columns as processed_speech_ids.csv. Nothing is uploaded or changed.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

RUNS = Path(__file__).resolve().parent / "runs"
COLS = ["speech_id", "country", "status", "run", "text_hash", "duplicate_of"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="run ids submitted but not finalized yet")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    base = RUNS / f"{a.country}_final" / "processed_speech_ids.csv"
    if not base.exists():                                   # first wave of a country: only the gold speeches are known
        base = RUNS / f"{a.country}_gold_validation" / "processed_speech_ids.csv"
    parts = [pd.read_csv(base, dtype=str)]
    for run in a.runs:
        rows = []
        with open(RUNS / run / "preprocessed.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rows.append({"speech_id": str(r["speech_id"]), "country": r["country"], "status": r["status"],
                             "run": run, "text_hash": r.get("text_hash"), "duplicate_of": r.get("duplicate_of")})
        print(f"{run}: {len(rows)} speeches")
        parts.append(pd.DataFrame(rows, columns=COLS))
    out = pd.concat(parts, ignore_index=True)[COLS].drop_duplicates(["speech_id", "country"])
    path = Path(a.out) if a.out else RUNS / f"{a.country}_exclude_pending.csv"
    out.to_csv(path, index=False)
    print(f"{len(out)} speeches to exclude -> {path}")


if __name__ == "__main__":
    main()
