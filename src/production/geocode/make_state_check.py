"""
src/production/geocode/make_state_check.py -- hand-check sheet for the final State column (~250 strings).
Per method a random sample of strings (half uniform over strings, half drawn in proportion to the number of references), mixed over countries, each with one example mention + passage from the speech.
  python src/production/geocode/make_state_check.py part --country usa      (one country, writes runs/state_check_part_<c>.csv)
  python src/production/geocode/make_state_check.py build                    (combines the parts -> runs/state_hand_check.xlsx)
Finals are never modified.
"""
import argparse, glob, pandas as pd
from pathlib import Path
from amb_judge import window, corpus_files, norm
RUNS = Path(__file__).resolve().parent.parent / "runs"
CS = ["aus", "can", "che", "esp", "mex", "por", "tur", "usa"]
QUOTA = {"local": 36, "google": 32, "sol_hq": 40, "sol_place": 28, "sol_ctx": 32, "territory_rule": 10, "sol_multi": 20, "no_state": 24}   # ~222 + census/other checks below
def part(c, per=6):
    d = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_string_state_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig"); d["n"] = d.n_references.astype(int)
    d["grp"] = d.state_method.where(d.status == "resolved", "").where(d.status == "resolved", d.status.where(d.status == "no_state", ""))
    d.loc[d.state_method == "census_table", "grp"] = "sol_multi"
    out = []
    for g, q in QUOTA.items():
        x = d[d.grp == g]
        if x.empty: continue
        k = max(1, round(q / len(CS) * 1.6))      # oversample per country; the final sheet trims to the quota
        a = x.sample(min(len(x), k // 2 + 1), random_state=11); b = x.sample(min(len(x), k - k // 2), weights="n", random_state=12)
        a = a.assign(sample_type="uniform"); b = b.assign(sample_type="by_references")
        out.append(pd.concat([a, b]).drop_duplicates("query_id").assign(method=g))
    s = pd.concat(out); rm = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_geocode_reference_map.csv", dtype=str, keep_default_na=False, usecols=["speech_id", "category", "extracted_text", "query_id"])
    rm = rm[rm.query_id.isin(set(s.query_id))].drop_duplicates("query_id"); s = s.merge(rm, on="query_id", how="left")
    need = set(s.speech_id.dropna()); txt = {}
    for f in corpus_files(c):
        cor = pd.read_parquet(f, columns=["idx", "text"]); cor["k"] = cor.idx.astype(float).astype(int).astype(str); sel = cor.k.isin(need); txt.update(zip(cor.k[sel], cor.text[sel])); del cor
    s["passage"] = [("..." + (window(txt.get(r.speech_id, ""), r.extracted_text) or window(txt.get(r.speech_id, ""), r.geocode_query) or "") + "...") for r in s.itertuples()]
    s["country"] = c; s.to_csv(RUNS / f"state_check_part_{c}.csv", index=False, encoding="utf-8-sig"); print(c, len(s), "rows")
def build():
    s = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, encoding="utf-8-sig") for f in sorted(glob.glob(str(RUNS / "state_check_part_*.csv")))])
    rows = []
    for g, q in QUOTA.items():
        x = s[s.method == g]
        if g == "sol_ctx": x = x[x.country != "che"]
        rows.append(x.sample(min(len(x), q), random_state=21))
    r = pd.concat(rows).sample(frac=1, random_state=5).reset_index(drop=True); r.insert(0, "row", range(1, len(r) + 1))
    r["method"] = r.method.replace({"no_state": "left_empty"}); r["State"] = r.State.where(r.method != "left_empty", "(left empty)")
    r["OK_or_correction"] = ""; r["Note"] = ""
    cols = ["row", "country", "geocode_query", "State", "method", "n_states", "n", "category", "extracted_text", "passage", "OK_or_correction", "Note", "query_id", "sample_type"]
    r[cols].rename(columns={"n": "n_references"}).to_excel(RUNS / "state_hand_check.xlsx", index=False)
    print(len(r), "rows -> runs/state_hand_check.xlsx"); print(r.groupby("method").size().to_dict()); print(r.groupby("country").size().to_dict())
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["part", "build"]); ap.add_argument("--country"); a = ap.parse_args()
    part(a.country) if a.cmd == "part" else build()
