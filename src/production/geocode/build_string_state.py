"""
src/production/geocode/build_string_state.py -- one State answer per string, from the three sources, with the method recorded:
  local_state (gazetteer / local tables)  >  google (places, only if the answer is clean)  >  sol (HQ of institutions / ambiguous tail, only if it committed)  >  none (reason recorded)
Output: <c>_string_state_v2.csv  (query_id, geocode_query, n_references, State, state_method, status, detail, send_id)  +  printed summary.
Google answer is accepted when it has a state, is in the right country, and its only flag is partial_match (all other flags -> 'flagged_google', kept apart for the next step).
  python src/production/geocode/build_string_state.py --country mex
"""
import argparse, pandas as pd
from prepare_geocode import RUNS, canonical_state
from territory_rules import territory
from state_canon import canon, foreign
from sol_hq import states as _units
OK_FLAGS = {"", "partial_match"}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--country", required=True); ap.add_argument("--verify-policy", default="report", choices=["report", "ctx"]); _a = ap.parse_args(); c = _a.country; d = RUNS / f"{c}_geocode"
    m = pd.read_csv(d / f"{c}_geocode_mapping_v2.csv", dtype=str, keep_default_na=False); m["n_references"] = m.n_references.astype(int)
    g = pd.read_csv(d / f"{c}_geocode_results_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig").drop_duplicates("send_id").set_index("send_id") if (d / f"{c}_geocode_results_v2.csv").exists() else pd.DataFrame()
    sol = {}
    for t in ("institutions", "amb_tail", "flagged_places"):
        p = RUNS / f"sol_hq_{t}.csv"
        if p.exists():
            x = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig"); x = x[x.country == c]; sol.update(dict(zip(x.send_id, zip(x.state_sol, x.conf, x.note))))
    ctx = {}
    pc = RUNS / f"sol_ctx_{c}.csv"   # context second pass (non-pilot); only H-confidence states are accepted
    if pc.exists() and c != "che":   # che pilot 26/30 (87%) < 95%: context-pass answers not used for Switzerland
        x = pd.read_csv(pc, dtype=str, keep_default_na=False, encoding="utf-8-sig"); x = x[(x.state_ctx != "") & (x.conf == "H")]; ctx = dict(zip(x.send_id, x.state_ctx))
    st, me, status, det = [], [], [], []
    for r in m.itertuples():
        S = M = U = D = ""
        if r.resolution == "local_state": S, M, U, D = r.State, "local", "resolved", r.rule
        elif r.resolution == "country_level": U, D = "country_level", r.rule
        elif r.resolution.startswith("not_geocoded") or r.resolution in ("not_geographic",): U, D = "not_geocoded", r.resolution
        elif r.resolution == "send_to_google":
            sid = r.send_id; qt = r.qtype
            if qt == "P":
                if len(g) and sid in g.index:
                    a = g.loc[sid]; fl = set(filter(None, a["flags"].split("|")))
                    if a.admin1 and fl <= OK_FLAGS: S, M, U = canonical_state(a.admin1), "google", "resolved"
                    else:
                        if sid in sol:
                            s2, cf, note = sol[sid]
                            if s2: S, M, U, D = s2, "sol_place", "resolved", "google flagged: " + a["flags"] + "; sol conf " + cf
                            else: U, D = "no_state", "google flagged: " + a["flags"] + "; sol empty conf " + cf
                        else: U, D = "flagged_google", a["flags"]
                elif sid in sol:   # no Google answer (institution-like string sent to Sol only): use Sol's answer when it is high confidence
                    s2, cf, note = sol[sid]
                    if s2 and cf == "H": S, M, U, D = s2, "sol_hq", "resolved", "no google answer; sol conf H"
                    else: U, D = "no_state", "no google answer; sol empty or conf " + (cf or "none")
                else: U, D = "pending_google", ""
            else:
                if sid in sol:
                    s, cf, note = sol[sid]
                    if s: S, M, U, D = s, "sol_hq", "resolved", "conf " + cf
                    elif sid in ctx: S, M, U, D = ctx[sid], "sol_ctx", "resolved", "context pass, conf H"
                    else: U, D = "no_state", "sol_empty conf " + cf + ((" " + note) if note else "")
                else: U, D = "pending_sol", ""
        else: U, D = "other", r.resolution
        st.append(S); me.append(M); status.append(U); det.append(D)
    if c == "usa":   # US territories are state-level units of this dataset (see territory_rules.py)
        for i, q in enumerate(m.geocode_query):
            if status[i] in ("no_state", "pending_google", "pending_sol", "flagged_google", "other"):
                t = territory(q)
                if t: st[i], me[i], status[i], det[i] = t, "territory_rule", "resolved", "US territory"
    # context pass on places (sol_ctx --scope fill / verify); not used for che (pilot 87% < 95%).  Only conf-H answers count.
    def _ctx(scope):
        p = RUNS / f"sol_ctx_{c}_{scope}.csv"
        if c == "che" or not p.exists(): return {}
        x = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig"); x = x[(x.conf == "H") & (x.state_ctx != "")]; return dict(zip(x.send_id, x.state_ctx))
    fill, ver = _ctx("fill"), _ctx("verify"); vstat = {"agree": 0, "conflict": 0, "ctx_empty": 0}; conflicts = []; nref = m.n_references.tolist()
    vall = {}; chk = [""] * len(m)
    pv = RUNS / f"sol_ctx_{c}_verify.csv"
    if c != "che" and pv.exists(): x = pd.read_csv(pv, dtype=str, keep_default_na=False, encoding="utf-8-sig"); vall = dict(zip(x.send_id, zip(x.state_ctx, x.conf)))
    for i, r in enumerate(m.itertuples()):
        if status[i] == "no_state" and "google flagged" in det[i] and r.send_id in fill:
            S0 = fill[r.send_id]; st[i], me[i], status[i], det[i] = S0, "sol_ctx_fill", "resolved", "context pass on a flagged place, conf H"
        elif status[i] == "resolved" and me[i] in ("google", "sol_place") and r.send_id in vall:
            s2, cf = vall[r.send_id]
            if s2 and cf == "H":
                if s2 == (canon(c, st[i]) or st[i]): vstat["agree"] += nref[i]; chk[i] = "context_agrees"
                else:
                    vstat["conflict"] += nref[i]; conflicts.append((r.query_id, r.geocode_query, st[i], me[i], s2, nref[i]))
                    if _a.verify_policy == "ctx": det[i] = f"was {st[i]} ({me[i]}); context pass conf H"; st[i], me[i], chk[i] = s2, "sol_ctx_verify", "context_replaced"
            else: vstat["ctx_empty"] += nref[i]; chk[i] = "unconfirmed"
    if vall:
        print(f"{c} verify (references): agree {vstat['agree']:,}, conflict {vstat['conflict']:,}, context empty/not H {vstat['ctx_empty']:,}; policy={_a.verify_policy}")
        pd.DataFrame(conflicts, columns=["query_id", "geocode_query", "current_State", "current_method", "ctx_State", "n_references"]).sort_values("n_references", ascending=False).to_csv(d / f"{c}_verify_conflicts.csv", index=False, encoding="utf-8-sig")
    # every single-unit State must be a canonical unit of THIS country; other spellings are mapped, units of another country (e.g. 'New York' in an Australian speech) are foreign places and get no State
    cstat = {"remapped": 0, "foreign": 0, "unmapped": 0}; unm = {}
    for i in range(len(st)):
        if status[i] == "resolved" and st[i] and me[i] not in ("sol_multi", "census_table"):
            cn = canon(c, st[i])
            if cn:
                if cn != st[i]: cstat["remapped"] += nref[i]; st[i] = cn
            elif foreign(c, st[i]): cstat["foreign"] += nref[i]; det[i] = f"foreign unit {st[i]} ({me[i]})"; st[i], me[i], status[i] = "", "", "foreign_place"
            else: cstat["unmapped"] += nref[i]; unm[st[i]] = unm.get(st[i], 0) + nref[i]; det[i] = f"unmapped unit {st[i]} ({me[i]})"; st[i], me[i], status[i] = "", "", "unmapped_state"
    print(f"{c} canonical check (references): remapped to canonical spelling {cstat['remapped']:,}, foreign units dropped {cstat['foreign']:,}, unmapped {cstat['unmapped']:,}" + (f"; top unmapped {sorted(unm.items(), key=lambda x: -x[1])[:6]}" if unm else ""))
    # multi-state references (macro-regions, rivers, bays): State = comma-separated list, accepted only at conf H; a list covering more than half of the country's units is treated as country level
    multi = {}
    pm = RUNS / "sol_multi.csv"
    if pm.exists():
        x = pd.read_csv(pm, dtype=str, keep_default_na=False, encoding="utf-8-sig"); x = x[(x.country == c) & (x.conf == "H") & (x.n_states.astype(int) > 0)]; multi = dict(zip(x.query_id, zip(x.states, x.n_states.astype(int), x.source)))
    nst = [""] * len(m); half = len(_units(c)) / 2
    for i, qid in enumerate(m.query_id):
        if qid in multi and (status[i] == "no_state" or det[i] == "not_geocoded:MR"):
            lst, k, src = multi[qid]
            if k > half: status[i], det[i] = "country_level", f"multi_state_too_broad ({k} units)"
            else: st[i], me[i], status[i], det[i], nst[i] = lst, src, "resolved", f"multi-state list, {k} units", str(k)
    m["n_states"] = [n if n else ("1" if s else "") for n, s in zip(nst, st)]; m["state_multi"] = [("TRUE" if (n and int(n) > 1) else ("FALSE" if s else "")) for n, s in zip(m["n_states"], st)]
    m["State_final"], m["state_method"], m["status"], m["detail"] = st, me, status, det
    m["state_check"] = [x if (s and x) else "" for x, s in zip(chk, st)]
    m[["query_id", "geocode_query", "n_references", "State_final", "n_states", "state_multi", "state_method", "state_check", "status", "detail", "send_id"]].rename(columns={"State_final": "State"}).to_csv(d / f"{c}_string_state_v2.csv", index=False, encoding="utf-8-sig")
    tot = m.n_references.sum(); s = m.groupby("status").agg(strings=("query_id", "count"), refs=("n_references", "sum")); s["refs_%"] = (100 * s.refs / tot).round(1)
    cand = m[~m.status.isin(["country_level", "not_geocoded"])].n_references.sum(); res = m[m.status == "resolved"].n_references.sum()
    print(f"{c}: {len(m):,} strings, {tot:,} references | resolved {res:,} = {100*res/tot:.1f}% of all, {100*res/cand:.1f}% of references that need a state ({cand:,})"); print(s.to_string()); print(m[m.status == "resolved"].groupby("state_method").n_references.sum().to_dict())
if __name__ == "__main__": main()
