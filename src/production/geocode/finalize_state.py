"""
src/production/geocode/finalize_state.py -- the last review of the State column.  Runs AFTER build_string_state.py and BEFORE apply_state_v2.py.
It never changes the finals or the string table; it writes one file of reference-level changes, runs/<c>_geocode/<c>_state_overrides.csv, that apply_state_v2.py applies.

Order of the rules, for each reference (a later rule only touches references of the strings it covers; the sets do not overlap):
  1. Full read of the unconfirmed strings (sol_ctx_full.py; for Switzerland the verify run on all Google / place answers):
       full_read_agrees      State kept, label added
       full_read_replaced    the full read changed the State: new State used only when the per-mention reads confirm it (sol_replaced_decide.py), else old State kept (replacement_rejected)
  2. Strings the full read could not settle (check == unconfirmed), read mention by mention (sol_ctx_mention.py, confidence H):
       mention_read          the State read from that reference's own passage
       speaker_dependent     the answer depends on who the speaker is: no State (status speaker_dependent)
       unsettled             no answer: no State (status ambiguous)
  3. Institutions whose State came from the headquarters step: State at the year of the speech, for the moves both high-effort runs agree on (sol_hq_year_recheck.py), state_method sol_hq_year.
       Turkey has no speech dates: it keeps today's headquarters.
  4. Hand checks (runs/state_hand_overrides.csv): the Swiss strings checked by hand (state_method hand_check, state_check hand_checked).  Applied last.
Also adds state_first_pass = the State before this review.
  python src/production/geocode/finalize_state.py --country all
"""
import argparse, json
import pandas as pd
from prepare_geocode import RUNS
from state_canon import canon
CS = ["aus", "can", "che", "esp", "mex", "por", "tur", "usa"]; W = RUNS / "finals" / "_work"
def rd(p, **k): return pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig", **k)

def at_year(y, per, today):
    if not per: return today
    if y != y: return per[-1][0] if False else today
    cur = per[0][0]
    for s, f, t in per:
        if f <= y: cur = s
    return cur

def run(c):
    d = RUNS / f"{c}_geocode"; ss = rd(d / f"{c}_string_state_v2.csv")
    rm = rd(d / f"{c}_geocode_reference_map.csv", usecols=["speech_id", "reference_id", "query_id"]).drop_duplicates(["speech_id", "reference_id"])
    o = rm.merge(ss[["query_id", "send_id", "geocode_query", "State", "state_method", "state_check", "status", "n_states", "state_multi"]], on="query_id", how="inner")
    base = o[["State", "state_method", "state_check", "status"]].copy(); o["S"], o["M"], o["C"], o["U"] = o.State, o.state_method, o.state_check, o.status; cnt = {}
    f = rd(RUNS / ("sol_ctx_che_verify_full.csv" if c == "che" else f"sol_ctx_{c}_full.csv")).drop_duplicates("send_id").set_index("send_id")
    chk = o.send_id.map(f.check).fillna("")
    # 1. full read
    ag = chk == "full_read_agrees"; o.loc[ag, "C"] = "full_read_agrees"; cnt["full_read_agrees"] = int(ag.sum())
    dec = rd(RUNS / "sol_replaced_decision.csv"); dec = dec[dec.country == c].set_index("send_id").decision
    rep = chk == "full_read_replaced"; acc = rep & (o.send_id.map(dec).fillna("") == "accept_new")
    o.loc[acc, "S"] = [canon(c, s) or s for s in o.send_id[acc].map(f.state_full)]; o.loc[acc, "M"] = "sol_ctx_full"; o.loc[acc, "C"] = "full_read_replaced"; o.loc[rep & ~acc, "C"] = "replacement_rejected"
    cnt["full_read_replaced (new State used)"] = int(acc.sum()); cnt["replacement_rejected (old State kept)"] = int((rep & ~acc).sum())
    # 2. per-mention reads of the strings the full read could not settle
    uns = chk == "unconfirmed"
    m = rd(RUNS / "sol_ctx_mention_low.csv", usecols=["country", "speech_id", "reference_id", "state_mention", "conf", "speaker_flag"]); m = m[m.country == c].drop_duplicates(["speech_id", "reference_id"])
    x = o.loc[uns, ["speech_id", "reference_id"]].merge(m, on=["speech_id", "reference_id"], how="left").fillna("")
    ans = (x.state_mention != "") & (x.conf == "H") & (x.speaker_flag != "True"); spk = (x.state_mention != "") & (x.speaker_flag == "True") & ~ans
    S2 = [(canon(c, s) or s) if a else "" for s, a in zip(x.state_mention, ans)]
    o.loc[uns, "S"] = S2; o.loc[uns, "M"] = ["sol_ctx_mention" if a else "" for a in ans]; o.loc[uns, "C"] = ["mention_read" if a else "unsettled" for a in ans]; o.loc[uns, "U"] = ["resolved" if a else ("speaker_dependent" if s else "ambiguous") for a, s in zip(ans, spk)]
    cnt["mention_read"] = int(ans.sum()); cnt["speaker_dependent (no State)"] = int(spk.sum()); cnt["unsettled (no State)"] = int((~ans & ~spk).sum())
    # 3. headquarters at the year of the speech
    h = rd(RUNS / "sol_hq_year_final.csv"); h = h[(h.country == c) & h.status.isin(["accepted_2runs", "hand_corrected"])]
    if len(h):
        P = {r.send_id: ([tuple(p) for p in sorted(json.loads(r.periods), key=lambda p: p[1])], r.state_today) for r in h.itertuples()}
        w = pd.read_parquet(W / f"{c}.parquet", columns=["speech_id", "reference_id", "date"]); w["speech_id"] = w.speech_id.astype(str); w["reference_id"] = w.reference_id.astype(str)
        w["y"] = pd.to_numeric(w.date.astype(str).str[:4], errors="coerce"); w.loc[w.y == 1970, "y"] = float("nan")
        sel = (o.M == "sol_hq") & o.send_id.isin(P)
        y = o.loc[sel, ["speech_id", "reference_id"]].merge(w[["speech_id", "reference_id", "y"]], on=["speech_id", "reference_id"], how="left").y.tolist()
        o.loc[sel, "S"] = [canon(c, s) or s for s in (at_year(yy, *P[sd]) for yy, sd in zip(y, o.send_id[sel]))]; o.loc[sel, "M"] = "sol_hq_year"
        cnt["sol_hq_year (refs of moved institutions)"] = int(sel.sum())
    # 4. hand checks
    hc = rd(RUNS / "state_hand_overrides.csv"); hc = hc[hc.country == c]
    for r in hc.itertuples():
        s = canon(c, r.State) or r.State; k = o.geocode_query == r.string; o.loc[k, ["S", "M", "C", "U"]] = [s, "hand_check", "hand_checked", "resolved"]; cnt["hand_checked"] = cnt.get("hand_checked", 0) + int(k.sum())
    # write only the references that changed
    ch = (o.S != base.State) | (o.M != base.state_method) | (o.C != base.state_check) | (o.U != base.status)
    ov = o.loc[ch, ["speech_id", "reference_id"]].copy(); ov["State"], ov["state_method"], ov["state_check"], ov["state_status"] = o.S[ch], o.M[ch], o.C[ch], o.U[ch]
    ov["n_states"] = ["1" if s else "" for s in ov.State]; ov["state_multi"] = ["FALSE" if s else "" for s in ov.State]
    ov.to_csv(d / f"{c}_state_overrides.csv", index=False, encoding="utf-8-sig")
    assert not (o.C == "unconfirmed").any(), "some unconfirmed references are left"
    st0, st1 = int((base.status == "resolved").sum()), int((o.U == "resolved").sum())
    print(f"{c}: {len(o):,} geocoded references | rows changed {int(ch.sum()):,} | State changed {int((o.S != base.State).sum()):,} | with a State {st0:,} -> {st1:,}")
    for k, v in cnt.items(): print(f"    {k}: {v:,}")
    return {"country": c, "refs": len(o), "changed": int(ch.sum()), "state_changed": int((o.S != base.State).sum()), "with_state_before": st0, "with_state_after": st1}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--country", required=True); a = ap.parse_args(); r = [run(c) for c in (CS if a.country == "all" else [a.country.lower()])]
    if len(r) > 1: t = pd.DataFrame(r).sum(numeric_only=True); print(f"\nTOTAL: with a State {int(t.with_state_before):,} -> {int(t.with_state_after):,}; State changed on {int(t.state_changed):,} references")
