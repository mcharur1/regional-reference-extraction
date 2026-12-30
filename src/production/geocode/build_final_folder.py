"""
Build the final dataset folder, 5 files per country, in src/production/runs/final_datasets/<c>/ :
  <c>_final_references.rds, <c>_processed_speech_ids.csv            (unchanged, linked from runs/finals/<c>/)
  <c>_final_references_state.rds, <c>_final_references_state.csv.gz (from apply_state_v2.py, linked from runs/<c>_geocode/)
  <c>_string_state.csv                                              (string table with the label columns merged in)
  python src/production/geocode/build_final_folder.py --country all            # build
  python src/production/geocode/build_final_folder.py --country all --check    # also check the State file against the final file (slow, uses memory)
  python src/production/geocode/build_final_folder.py --country all --upload   # also upload to Dropbox (shared folder final_datasets)
"""
import argparse, os, shutil, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent)); sys.path.insert(0, str(HERE))
from prepare_geocode import RUNS  # noqa: E402
CS = ["aus", "can", "che", "esp", "mex", "por", "tur", "usa"]
OUT = RUNS / "final_datasets"
FIRST9 = ["speech_id", "reference_id", "country", "date", "category", "extracted_text", "location", "source", "block_type"]
ORDER = ["query_id", "geocode_query", "categories", "n_references", "label", "lookup", "lookup_type", "State", "n_states", "state_multi", "state_method", "state_check", "status", "detail", "send_id"]

def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): dst.unlink()
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)

def build(c, check):
    d = RUNS / f"{c}_geocode"; o = OUT / c; o.mkdir(parents=True, exist_ok=True)
    link(RUNS / "finals" / c / f"{c}_final_references.rds", o / f"{c}_final_references.rds")
    link(RUNS / "finals" / c / f"{c}_processed_speech_ids.csv", o / f"{c}_processed_speech_ids.csv")
    for n in (f"{c}_final_references_state.rds", f"{c}_final_references_state.csv.gz"): link(d / n, o / n)
    ss = pd.read_csv(d / f"{c}_string_state_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    lb = pd.read_csv(d / f"{c}_string_labels_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")[["query_id", "categories", "label", "lookup", "lookup_type"]]
    m = ss.merge(lb, on="query_id", how="left", validate="one_to_one").fillna("")
    m = m[[x for x in ORDER if x in m.columns]]
    assert len(m) == len(ss) and m.query_id.is_unique
    m.to_csv(o / f"{c}_string_state.csv", index=False, encoding="utf-8")
    msg = f"{c}: 5 files in {o} (string table {len(m):,} rows, {int((m.label != '').sum()):,} labelled)"
    if check:
        import pyreadr
        f = pyreadr.read_r(str(RUNS / "finals" / c / f"{c}_final_references.rds"))[None]
        s = pd.read_csv(o / f"{c}_final_references_state.csv.gz", dtype=str, keep_default_na=False, usecols=FIRST9)
        assert len(f) == len(s), f"row count {len(f)} vs {len(s)}"
        for col in FIRST9:
            a = f[col].astype(str).fillna("").str.replace(r"\.0$", "", regex=True).replace({"nan": "", "None": "", "<NA>": ""}).reset_index(drop=True)
            b = s[col].astype(str).str.replace(r"\.0$", "", regex=True).replace({"nan": "", "None": "", "<NA>": ""}).reset_index(drop=True)
            bad = int((a != b).sum())
            if bad: raise SystemExit(f"{c}: column {col} differs in {bad:,} rows")
        msg += f"; check OK: {len(f):,} rows, the nine original columns are unchanged"
    print(msg)

def upload(c):
    """Uploads into the app folder of the Dropbox app (a sandbox app cannot write to the shared folder); the files are then moved into the shared folder final_datasets inside Dropbox."""
    from common.dropbox_utilities import upload_file
    for n in (f"{c}_final_references_state.rds", f"{c}_final_references_state.csv.gz", f"{c}_string_state.csv"):
        upload_file(OUT / c / n, f"/final_datasets_upload/{c}/{n}", overwrite=True); print(f"  uploaded {c}/{n}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--country", required=True); ap.add_argument("--check", action="store_true"); ap.add_argument("--upload", action="store_true"); a = ap.parse_args()
    for c in (CS if a.country == "all" else [a.country.lower()]):
        build(c, a.check)
        if a.upload: upload(c)
