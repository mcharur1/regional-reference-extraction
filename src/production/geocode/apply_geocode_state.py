"""
src/production/geocode/apply_geocode_state.py  -- join the geocode answers back onto the country's final references

Takes the three files made by prepare_geocode.py plus the answers you got from Google, and writes the
country's final references again with three new columns:

    State              state / province / territory (blank = country-level, not geographic, or not found)
    state_method       how it was obtained: gazetteer | google | country_level | google_country_level | not_geographic |
                       needs_review | google_zero_results | google_error | pending_geocode | not_geocoded_c3
    geocode_query_id   the key into <code>_geocode_mapping.csv (shared by every reference with the same query)

The pipeline's own <code>_final_references.rds is NEVER touched (finalize_country.py rewrites it after every
batch); the result goes to <code>_final_references_state.rds next to the geocode files.

Google answers file  <code>_geocode_results.csv  (one row per query_id you sent; the caller script writes it):
    query_id, status, formatted_address, admin1, country_code, types, place_id, partial_match
      status         Google's status string: OK | ZERO_RESULTS | OVER_QUERY_LIMIT | REQUEST_DENIED | UNKNOWN_ERROR ...
      admin1         long_name of the address component of type administrative_area_level_1 ("" when none)
      country_code   short_name of the component of type country ("CA", "MX" ...)
      types          the result's "types" list joined with "|" (a country-only answer contains "country")
Google's admin1 is mapped through the same alias table as the gazetteer ("Coahuila de Zaragoza" -> "Coahuila"), so
a state obtained locally and one obtained from Google are spelled identically.

Usage (from the repo root):
    python src/production/geocode/apply_geocode_state.py --country can
    python src/production/geocode/apply_geocode_state.py --country can --rds path/to/can_final_references.rds --upload
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from prepare_geocode import RUNS, canonical_state, load_references  # noqa: E402

OK_STATUSES = {"OK"}


def state_from_google(row):
    """(State, method) for one Google answer."""
    status = str(row.get("status", ""))
    if status in OK_STATUSES:
        types = set(str(row.get("types") or "").split("|"))
        admin1 = str(row.get("admin1") or "").strip()
        if not admin1 or admin1.lower() == "nan":
            return None, ("google_country_level" if "country" in types else "google_no_admin1")
        return canonical_state(admin1), "google"
    if status == "ZERO_RESULTS":
        return None, "google_zero_results"
    return None, "google_error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True)
    ap.add_argument("--rds", help="local <code>_final_references.rds; default: the copy prepare_geocode.py downloaded")
    ap.add_argument("--results", help="Google answers csv; default runs/<code>_geocode/<code>_geocode_results.csv")
    ap.add_argument("--upload", action="store_true", help="upload the result to Dropbox <code>/batch_output/geocode/")
    a = ap.parse_args()
    c = a.country.lower()
    d = RUNS / f"{c}_geocode"

    mapping = pd.read_csv(d / f"{c}_geocode_mapping.csv", dtype=str, keep_default_na=False)
    ref_map = pd.read_csv(d / f"{c}_geocode_reference_map.csv", dtype={"speech_id": str, "reference_id": int})
    src = Path(a.rds) if a.rds else d / "input" / f"{c}_final_references.rds"
    full = load_references(src)
    res_path = Path(a.results) if a.results else d / f"{c}_geocode_results.csv"
    results = pd.read_csv(res_path, dtype=str, keep_default_na=False) if res_path.exists() else pd.DataFrame(columns=["query_id"])
    if len(results):
        dup = results["query_id"].duplicated(keep="last")
        results = results[~dup]                       # a re-run overwrites an older answer
    res_by_id = results.set_index("query_id").to_dict("index")

    states, methods = [], []
    for _, m in mapping.iterrows():
        r = m["resolution"]
        if r == "local_state":
            st, me = m["State"], "gazetteer"
        elif r in ("country_level", "not_geographic", "needs_review"):
            st, me = None, r
        else:                                           # send_to_google
            g = res_by_id.get(m["query_id"])
            st, me = state_from_google(g) if g else (None, "pending_geocode")
        states.append(st)
        methods.append(me)
    mapping["State_final"] = states
    mapping["state_method"] = methods

    key = mapping[["query_id", "State_final", "state_method"]].rename(columns={"State_final": "State", "query_id": "geocode_query_id"})
    link = ref_map[["speech_id", "reference_id", "query_id"]].rename(columns={"query_id": "geocode_query_id"})
    out = full.merge(link, on=["speech_id", "reference_id"], how="left").merge(key, on="geocode_query_id", how="left")
    c3 = out["geocode_query_id"].isna()
    out.loc[c3, "state_method"] = "not_geocoded_c3"
    assert len(out) == len(full), "join changed the number of rows"
    assert not out.duplicated(["speech_id", "reference_id"]).any()

    out_rds = d / f"{c}_final_references_state.rds"
    import pyreadr
    o = out.copy()
    o["reference_id"] = o["reference_id"].astype("int32")
    pyreadr.write_rds(str(out_rds), o)
    mapping.to_csv(d / f"{c}_geocode_mapping_with_state.csv", index=False)
    todo = mapping[mapping["state_method"].isin(["google_zero_results", "google_error", "google_no_admin1", "pending_geocode", "needs_review"])]
    todo.to_csv(d / f"{c}_geocode_to_review.csv", index=False)

    summary = {
        "country": c, "rows": len(out), "rows_with_State": int(out["State"].notna().sum()),
        "rows_by_method": out["state_method"].value_counts(dropna=False).to_dict(),
        "unique_queries_to_review": int(len(todo)),
    }
    (d / f"{c}_state_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    print(f"Saved {out_rds}")
    if a.upload:
        from common.dropbox_utilities import upload_file
        for p in (out_rds, d / f"{c}_geocode_mapping_with_state.csv", d / f"{c}_geocode_to_review.csv"):
            upload_file(p, f"/{c}/batch_output/geocode/{p.name}", overwrite=True)


if __name__ == "__main__":
    main()
