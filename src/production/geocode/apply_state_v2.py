"""
src/production/geocode/apply_state_v2.py -- put the final State columns onto each country's final references (finals are never modified; the result is a new file).

Reads  runs/<c>_geocode/<c>_string_state_v2.csv  (one State per string, made by build_string_state.py)  and  <c>_geocode_reference_map.csv  (speech_id, reference_id -> query_id),
joins them onto <c>_final_references.rds (downloaded from Dropbox if not on disk) and writes  <c>_final_references_state.rds  (+ .csv.gz) with the new columns:
    State          state / province / canton / territory; a comma-separated list for multi-state references; blank = no state (see state_status)
    n_states       number of units in State
    state_multi    TRUE if State is a list of more than one unit, FALSE if one unit
    state_method   local | google | sol_hq | sol_place | sol_ctx | sol_multi | census_table | territory_rule | ...  (how the State was found)
    state_check    context_agrees | context_replaced | unconfirmed (Google / place-pass answers the speech passages could not confirm) | blank (not applicable)
    state_status   resolved | country_level | not_geocoded | no_state | flagged_google | pending_* | other   (why there is no State, when blank)
    category_clean category after the cleaning rulings (C_1 / C_2 / C_3); blank when the cleaning dropped the reference
    cleaning_action  blank | recategorised | dropped | echo_dropped   (dropped = removed by the cleaning rules, e.g. treaties, laws, peoples and languages; echo_dropped = prompt-example echo not found in the speech)
    geocode_query_id   key to the string tables;  C_3 references (never geocoded) get state_status "not_geocoded_c3"
Then uploads to Dropbox <c>/batch_output/geocode/ (use --no-upload to skip).

  python src/production/geocode/apply_state_v2.py --country can
  python src/production/geocode/apply_state_v2.py --country all          # all 8, one after the other, summary at the end
"""
import argparse, json, sys, time
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent)); sys.path.insert(0, str(HERE))
from prepare_geocode import RUNS, load_references  # noqa: E402
CS = ["aus", "can", "che", "esp", "mex", "por", "tur", "usa"]

def read_flags(c, work):
    """what the cleaning step did to each reference: DROP / recategorise (clean_<c>_final_actions.csv) and echo drops (echo_<c>_drop.csv, echo_<c>_rejudge_drop.csv)"""
    work = Path(work); drop, newc, echo = set(), {}, set()
    p = work / f"clean_{c}_final_actions.csv"
    if p.exists():
        a = pd.read_csv(p, dtype=str, keep_default_na=False).drop_duplicates(["speech_id", "reference_id"])
        for sid, rid, x, n in zip(a.speech_id, a.reference_id.astype(int), a.action, a.new_category):
            if x == "DROP": drop.add((sid, rid))
            else: newc[(sid, rid)] = n
    for n in (f"echo_{c}_drop.csv", f"echo_{c}_rejudge_drop.csv"):
        q = work / n
        if q.exists():
            e = pd.read_csv(q, dtype=str, keep_default_na=False); echo |= set(zip(e.speech_id, e.reference_id.astype(int)))
    return {"drop": drop, "newc": newc, "echo": echo}

def apply(full, ref_map, ss, flags=None, ov=None):
    key = ss[["query_id", "State", "n_states", "state_multi", "state_method", "state_check", "status"]].rename(columns={"query_id": "geocode_query_id", "status": "state_status"})
    link = ref_map[["speech_id", "reference_id", "query_id"]].rename(columns={"query_id": "geocode_query_id"}).drop_duplicates(["speech_id", "reference_id"])
    out = full.merge(link, on=["speech_id", "reference_id"], how="left").merge(key, on="geocode_query_id", how="left")
    out["state_first_pass"] = out["State"]   # the State before the final review (finalize_state.py)
    if ov is not None and len(ov):   # reference-level changes of the final review
        ov = ov.copy(); ov["speech_id"] = ov.speech_id.astype(str); ov["reference_id"] = ov.reference_id.astype(int); out["speech_id"] = out["speech_id"].astype(str)
        out = out.merge(ov, on=["speech_id", "reference_id"], how="left", suffixes=("", "_ov")); has = out["state_status_ov"].notna()
        for col in ("State", "n_states", "state_multi", "state_method", "state_check", "state_status"): out.loc[has, col] = out.loc[has, col + "_ov"]
        out = out.drop(columns=[x for x in out.columns if x.endswith("_ov")])
    if flags is not None:
        ids = list(zip(out["speech_id"].astype(str), out["reference_id"].astype(int))); cats = list(out["category"].astype(str)); act, cc = [], []
        for i, cat in zip(ids, cats):
            if i in flags["echo"]: act.append("echo_dropped"); cc.append("")
            elif i in flags["drop"]: act.append("dropped"); cc.append("")
            else:
                n = flags["newc"].get(i, cat); act.append("recategorised" if n != cat else ""); cc.append(n)
        out["cleaning_action"] = act; out["category_clean"] = cc
    else:
        out["cleaning_action"] = ""; out["category_clean"] = out["category"]
    nq = out["geocode_query_id"].isna()
    out.loc[nq, "state_status"] = ["dropped_by_cleaning" if a in ("dropped", "echo_dropped") else "not_geocoded_c3" for a in out.loc[nq, "cleaning_action"]]
    bad = (~nq) & (~out["category_clean"].isin(["C_1", "C_2"])); assert not bad.any(), f"{int(bad.sum())} geocoded rows are not C_1/C_2 after cleaning"
    for col in ("State", "state_method"): out[col] = out[col].where(out[col].fillna("") != "", None)
    out["n_states"] = pd.to_numeric(out["n_states"], errors="coerce").astype("Int32")
    out["state_multi"] = out["state_multi"].map({"TRUE": True, "FALSE": False})
    assert len(out) == len(full), "join changed the number of rows"
    assert not out.duplicated(["speech_id", "reference_id"]).any()
    return out

def run(c, upload):
    d = RUNS / f"{c}_geocode"; t0 = time.time()
    ss = pd.read_csv(d / f"{c}_string_state_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    ref_map = pd.read_csv(d / f"{c}_geocode_reference_map.csv", dtype={"speech_id": str, "reference_id": int}, usecols=["speech_id", "reference_id", "query_id"])
    src = d / "input" / f"{c}_final_references.rds"
    if not src.exists():
        from common.dropbox_utilities import download_file
        src.parent.mkdir(parents=True, exist_ok=True); download_file(f"/{c}/batch_output/{c}_final_references.rds", src)
    ovp = d / f"{c}_state_overrides.csv"
    if not ovp.exists(): raise SystemExit(f"{ovp.name} not found: run finalize_state.py --country {c} first")
    full = load_references(src); out = apply(full, ref_map, ss, read_flags(c, RUNS / "finals" / "_work"), pd.read_csv(ovp, dtype=str, keep_default_na=False, encoding="utf-8-sig"))
    import pyreadr
    o = out.copy(); o["reference_id"] = o["reference_id"].astype("int32"); o["n_states"] = o["n_states"].astype("float64"); o["state_multi"] = o["state_multi"].map({True: 1.0, False: 0.0})   # rds: 1 = multi-state list, 0 = one unit, NA = no State (the csv.gz keeps TRUE/FALSE)
    out_rds = d / f"{c}_final_references_state.rds"; pyreadr.write_rds(str(out_rds), o)
    out_csv = d / f"{c}_final_references_state.csv.gz"; out.to_csv(out_csv, index=False, compression="gzip", encoding="utf-8")
    cat = out["category"].astype(str) if "category" in out else pd.Series("", index=out.index)
    ok = out.State.notna(); s = {"country": c, "rows": len(out), "rows_with_State": int(ok.sum()), "pct_with_State": round(100 * ok.mean(), 1),
         "multi_state_rows": int((out.state_multi == True).sum()), "cleaning_action": out.cleaning_action.value_counts().to_dict(), "by_method": out.state_method.value_counts().to_dict(), "by_status": out.state_status.value_counts(dropna=False).to_dict(), "seconds": round(time.time() - t0)}
    (d / f"{c}_state_summary_v2.json").write_text(json.dumps(s, indent=2, default=str), encoding="utf-8"); print(json.dumps(s, indent=2, default=str))
    if upload:
        from common.dropbox_utilities import upload_file
        for p in (out_rds, out_csv, d / f"{c}_string_state_v2.csv", d / f"{c}_state_summary_v2.json"): upload_file(p, f"/{c}/batch_output/geocode/{p.name}", overwrite=True)
        print(f"{c}: uploaded to Dropbox /{c}/batch_output/geocode/")
    return s

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--country", required=True); ap.add_argument("--no-upload", action="store_true"); a = ap.parse_args()
    res = []
    for c in (CS if a.country == "all" else [a.country.lower()]):
        try: res.append(run(c, not a.no_upload))
        except Exception as e: print(f"{c}: FAILED: {e!r}"); res.append({"country": c, "error": repr(e)})
    if len(res) > 1:
        print("\n== SUMMARY =="); [print(r.get("country"), r.get("error") or f"{r['rows']:,} rows, State on {r['rows_with_State']:,} ({r['pct_with_State']}%), multi-state {r['multi_state_rows']:,}") for r in res]
