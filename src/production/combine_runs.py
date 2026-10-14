"""
src/production/combine_runs.py

Concatenates several run folders (each with final.json + final_references.csv, same pipeline format) into ONE
final dataset, e.g. the validated gold, the Claude-extracted sample and the production batches of a country.
Refuses to continue if a speech (country, speech_id) appears in more than one run.

Usage (from the repo root):
    python src/production/combine_runs.py --out mex_final \
        --runs mex_gold_validation mex_gold_validation/claude_200 mex_baseline_1000

Output (src/production/runs/<out>/):
    final_references.csv        all references, same columns as every run
    final.json                  all speech records
    processed_speech_ids.csv    one row per speech with the run it came from (use it to exclude speeches later)
    combined_summary.json       counts per run / status / category / source
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

RUNS = Path(__file__).resolve().parent / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders under src/production/runs/")
    a = ap.parse_args()

    refs, records, seen = [], [], {}
    for run in a.runs:
        d = RUNS / run
        df = pd.read_csv(d / "final_references.csv", dtype={"speech_id": str})
        recs = json.loads((d / "final.json").read_text(encoding="utf-8"))
        for r in recs:
            key = (r["country"], str(r["speech_id"]))
            if key in seen:
                raise SystemExit(f"Speech {key} appears in both '{seen[key]}' and '{run}'.")
            seen[key] = run
            r["run"] = {**r.get("run", {}), "combined_from": run}
        refs.append(df.assign(_run=run))
        records += recs
        print(f"{run}: {len(recs)} speeches, {len(df)} references")

    out = RUNS / a.out
    out.mkdir(parents=True, exist_ok=True)
    allrefs = pd.concat(refs, ignore_index=True)
    cols = [c for c in allrefs.columns if c != "_run"]
    allrefs[cols].astype({"location": "Int64"}).to_csv(out / "final_references.csv", index=False)
    (out / "final.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{"speech_id": k[1], "country": k[0], "run": v} for k, v in seen.items()]) \
        .merge(pd.DataFrame([{"speech_id": str(r["speech_id"]), "status": r["status"]} for r in records]),
               on="speech_id").to_csv(out / "processed_speech_ids.csv", index=False)
    summary = {"runs": a.runs, "n_speeches": len(records), "n_references": len(allrefs),
               "by_run": allrefs.groupby("_run").size().to_dict(),
               "status_counts": dict(Counter(r["status"] for r in records)),
               "by_category": allrefs.category.value_counts().to_dict(),
               "by_source": allrefs.source.value_counts().to_dict(),
               "references_without_location": int(allrefs.location.isna().sum())}
    (out / "combined_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
