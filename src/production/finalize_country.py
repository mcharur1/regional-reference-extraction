"""
src/production/finalize_country.py   -- LAST STEP after merge_batch_results.py

Adds a merged production run to the country's running final dataset, then uploads the latest
final references to Dropbox:

    Apps/entity_extraction_pipeline/<code>/batch_output/<code>_final_references.rds

The running dataset lives in src/production/runs/<code>_final/ (final_references.csv, final.json,
processed_speech_ids.csv, final_summary.json, <code>_final_references.rds). The first time it does not
exist yet, so it is seeded from src/production/runs/<code>_gold_validation/ when that folder exists.

A speech (country, speech_id) that is already in the dataset is REPLACED by the new run's version
(and reported -- it should not normally happen, because processed speeches are excluded from batches).
Every other existing speech is kept untouched.

Usage (from the repo root):
    python src/production/finalize_country.py --country can --run-id can_new1000
    python src/production/finalize_country.py --country can --run-id can_new1000 --no-upload
    python src/production/finalize_country.py --country can --run-id can_new1000 --no-upload-ids
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))

RUNS = Path(__file__).resolve().parent / "runs"
COLS = ["speech_id", "reference_id", "country", "date", "category", "extracted_text", "location", "source",
        "block_type"]


def load_run(folder):
    refs = pd.read_csv(folder / "final_references.csv", dtype={"speech_id": str, "block_type": str})
    recs = json.loads((folder / "final.json").read_text(encoding="utf-8"))
    for r in recs:
        r["speech_id"] = str(r["speech_id"])
    return refs, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True, help="three-letter code, e.g. can")
    ap.add_argument("--run-id", required=True, help="merged run folder under src/production/runs/")
    ap.add_argument("--no-upload", action="store_true", help="build the files but do not touch Dropbox")
    ap.add_argument("--no-upload-ids", action="store_true",
                    help="do not upload <code>_processed_speech_ids.csv (uploaded next to the rds by default)")
    a = ap.parse_args()
    c = a.country.lower()

    master = RUNS / f"{c}_final"
    seed = RUNS / f"{c}_gold_validation"
    base = master if (master / "final_references.csv").exists() else seed
    if (base / "final_references.csv").exists():
        old_refs, old_recs = load_run(base)
        print(f"Existing dataset: {base.name} ({len(old_recs)} speeches, {len(old_refs)} references)")
    else:
        old_refs, old_recs = pd.DataFrame(columns=COLS), []
        print("No existing dataset: starting a new one")
    new_refs, new_recs = load_run(RUNS / a.run_id)

    wrong = {r["country"] for r in new_recs} - {c}
    if wrong:
        sys.exit(f"Run {a.run_id} contains speeches of other countries: {wrong}")
    # duplicate-text speeches whose original was processed in an EARLIER run: copy its references from the dataset
    new_in_run = {r["speech_id"] for r in new_recs}
    old_by_id = {r["speech_id"]: r for r in old_recs}
    extra_rows = []
    for r in new_recs:
        if r["status"] == "duplicate" and not r["references"] and not r.get("error"):
            orig_id = str(r["duplicate_of"])
            if orig_id in new_in_run:
                continue
            if orig_id not in old_by_id:
                sys.exit(f"Speech {r['speech_id']} is a duplicate of {orig_id}, which is in neither this run nor the dataset.")
            src = old_refs[old_refs.speech_id.astype(str) == orig_id].copy()
            src["speech_id"] = r["speech_id"]
            src["date"] = (r.get("meta") or {}).get("date")
            src["source"] = "duplicate_of"
            r["references"] = [{**x, "source": "duplicate_of"} for x in old_by_id[orig_id]["references"]]
            extra_rows.append(src)
    if extra_rows:
        new_refs = pd.concat([new_refs] + extra_rows, ignore_index=True)
        print(f"Copied references for {len(extra_rows)} duplicate speech(es) from the existing dataset")
    new_ids = {r["speech_id"] for r in new_recs}
    replaced = sorted(new_ids & {r["speech_id"] for r in old_recs})
    if replaced:
        print(f"WARNING: {len(replaced)} speech(es) were already in the dataset and are REPLACED by this run: "
              f"{replaced[:10]}{' ...' if len(replaced) > 10 else ''}")

    recs = [r for r in old_recs if r["speech_id"] not in new_ids] + new_recs
    old_keep = old_refs[~old_refs.speech_id.astype(str).isin(new_ids)]
    refs = pd.concat([old_keep, new_refs], ignore_index=True)
    refs["speech_id"] = refs["speech_id"].astype(str)
    refs = refs[[x for x in COLS if x in refs.columns]]

    master.mkdir(parents=True, exist_ok=True)
    refs.astype({"location": "Int64"}).to_csv(master / "final_references.csv", index=False)
    (master / "final.json").write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
    ids = pd.DataFrame([{"speech_id": r["speech_id"], "country": r["country"], "status": r["status"],
                         "run": (r.get("run") or {}).get("run_id") or r.get("run", "") or "",
                         "text_hash": r.get("text_hash") or "", "duplicate_of": r.get("duplicate_of") or ""}
                        for r in recs])
    ids.to_csv(master / "processed_speech_ids.csv", index=False)
    summary = {"country": c, "n_speeches": len(recs), "n_references": len(refs),
               "added_run": a.run_id, "speeches_added": len(new_ids) - len(replaced), "duplicates_in_dataset": sum(1 for r in recs if r["status"] == "duplicate"), "speeches_replaced": len(replaced),
               "status_counts": dict(Counter(r["status"] for r in recs)),
               "by_category": refs.category.value_counts().to_dict(),
               "by_source": refs.source.value_counts().to_dict()}
    (master / "final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    import pyreadr
    rds = master / f"{c}_final_references.rds"
    out = refs.copy()
    out["location"] = out["location"].astype("float64")          # NA stays NA in R
    out["reference_id"] = out["reference_id"].astype("int32")
    pyreadr.write_rds(str(rds), out)
    print(json.dumps(summary, indent=2))
    print(f"Saved in {master} (rds: {rds.name})")

    if a.no_upload:
        print("--no-upload: Dropbox untouched.")
        return
    from common.dropbox_utilities import upload_file
    upload_file(rds, f"/{c}/batch_output/{c}_final_references.rds", overwrite=True)
    if not a.no_upload_ids:
        upload_file(master / "processed_speech_ids.csv", f"/{c}/batch_output/{c}_processed_speech_ids.csv",
                    overwrite=True)


if __name__ == "__main__":
    main()
