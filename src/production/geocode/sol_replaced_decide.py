"""
src/production/geocode/sol_replaced_decide.py -- decides, for every string where the full read CHANGED the old State, whether the new State is accepted.
Rule: the new State is accepted only when the per-mention reads of that string (runs/sol_ctx_mention_replaced_low.csv, confidence H, not speaker-flagged) confirm it:
at least one answered mention, and at least half of the answered mentions give the new State.  Otherwise the string keeps its old State.
Tested on the 48 Swiss strings checked by hand (runs/sol_ctx_che_replaced_check.xlsx).   python src/production/geocode/sol_replaced_decide.py   -> runs/sol_replaced_decision.csv
"""
import pandas as pd
from prepare_geocode import RUNS
COUNTRIES = ["aus", "can", "che", "esp", "mex", "por", "tur", "usa"]
rep = []
for c in COUNTRIES:
    p = RUNS / ("sol_ctx_che_verify_full.csv" if c == "che" else f"sol_ctx_{c}_full.csv")
    if p.exists(): d = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig"); rep.append(d[d.check == "full_read_replaced"][["country", "send_id", "geocode_query", "state_old", "state_full"]])
rep = pd.concat(rep, ignore_index=True)
m = pd.read_csv(RUNS / "sol_ctx_mention_replaced_low.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
m = m[(m.state_mention != "") & (m.conf == "H") & (m.speaker_flag != "True")]
rows = []
for r in rep.itertuples():
    x = m[m.send_id == r.send_id]; n = len(x); nn = int((x.state_mention == r.state_full).sum()); no = int((x.state_mention == r.state_old).sum())
    acc = n > 0 and nn > 0 and nn * 2 >= n
    rows.append((r.country, r.send_id, r.geocode_query, r.state_old, r.state_full, n, nn, no, "accept_new" if acc else "keep_old"))
d = pd.DataFrame(rows, columns=["country", "send_id", "string", "state_old", "state_full", "n_answered", "n_new", "n_old", "decision"]); d.to_csv(RUNS / "sol_replaced_decision.csv", index=False, encoding="utf-8-sig")
print(f"{len(d)} strings where the full read changed the State: {d.decision.value_counts().to_dict()}")
h = pd.read_excel(RUNS / "sol_ctx_che_replaced_check.xlsx"); h = h[h.check == "full_read_replaced"].copy(); h["a"] = h.OK_or_correction.astype(str).str.strip()
t = h.merge(d[d.country == "che"][["string", "n_answered", "n_new", "decision"]], left_on="geocode_query", right_on="string")
def truth(r):   # the State a reader checking by hand says is right (OK-era = today's boundary = old State, the documented rule)
    a = r.a.upper()
    return r.state_full if a == "OK" else r.state_old if a == "OK-ERA" else None if a in ("AMB", "?", "NAN", "NO") else r.a
t["truth"] = t.apply(truth, axis=1); t = t[t.truth.notna()]; t["final"] = t.apply(lambda r: r.state_full if r.decision == "accept_new" else r.state_old, axis=1)
print(f"TEST on {len(t)} Swiss strings checked by hand: always adopt the full read -> {int((t.state_full == t.truth).sum())} right; keep the old State -> {int((t.state_old == t.truth).sum())} right; this rule -> {int((t.final == t.truth).sum())} right")
print(t[t.final != t.truth][["string", "state_old", "state_full", "n_answered", "n_new", "truth", "final"]].to_string(index=False))
