"""
src/production/geocode/sol_hq_year_recheck.py -- second, stricter look at the institutions that sol_hq_year.py says MOVED headquarters (moved == true in runs/sol_hq_year_full.csv).
Sol dates every moved string TWICE, independently, at high effort (the first answer is not shown, so the runs cannot copy it).  Sol must give the exact year of each move, or answer "unsure".
A string gets its periods only when BOTH runs say moved at confidence H, give the same States in the same order, end in today's State, and every move year differs by at most 1 between the runs.
Otherwise the string keeps today's headquarters for all years.  The few errors found by hand in the 50-row check are applied as hand corrections (HAND below) and marked so.
Always an OpenAI BATCH.
  python src/production/geocode/sol_hq_year_recheck.py prompts [--effort high] [--batch submit]     (dry run without --batch submit)
  python src/production/geocode/sol_hq_year_recheck.py collect                                        -> runs/sol_hq_year_final.csv + runs/sol_hq_year_recheck_check.xlsx (50 rows) + test on the known errors
"""
import os, json, argparse
import pandas as pd
from dotenv import load_dotenv
import amb_judge as AJ
from sol_hq import states
from sol_hq_year import PROMPT as P0
from prepare_geocode import RUNS
load_dotenv(); CH = 20000
PROMPT = P0 + '\nBe exact: for each move give the first calendar year in which the headquarters were in the new unit. If you are not sure of a year to within one year, answer "unsure" instead of guessing. Do not round to a decade.'
# found by hand in runs/sol_hq_year_full_check.xlsx (kept as the truth the re-run is tested on); (country, string) -> (periods, today's State if it changes)
HAND = {("usa", "NCAA"): ([["Missouri", 1963, 1973], ["Kansas", 1973, 1999], ["Indiana", 1999, 2023]], None),
        ("usa", "AT&T"): ([["New York", 1963, 2001], ["New Jersey", 2002, 2004], ["Texas", 2005, 2023]], None),
        ("usa", "KCTV"): ([["Missouri", 1963, 1977], ["Kansas", 1977, 2023]], None),
        ("usa", "J. C. Penney"): ([["New York", 1963, 1988], ["Texas", 1988, 2023]], None),
        ("usa", "National League of Cities"): ([], None),   # left Chicago in 1954: no move in 1963-2023
        ("usa", "Joint Military Intelligence College"): ([["District of Columbia", 1963, 2017], ["Maryland", 2017, 2023]], "Maryland"),
        ("usa", "Citibank"): ([], "New York"), ("usa", "Citibank. N.A."): ([], "New York"),
        ("usa", "Chase Bank"): ([], "New York")}   # same case: the legal main office of the bank moved to Columbus, Ohio in 2004, the headquarters stayed in New York City   # found in the re-run check: Sol used the legal address of the charter (Nevada 2006, South Dakota 2011); the bank's headquarters stayed in New York

def norm(per, today, sts):
    try:
        ps = [(str(p["s"]), int(p["from"]), int(p["to"])) for p in per]
        if len(ps) >= 2 and ps[-1][0] == today and all(p[0] in sts for p in ps) and all(p[1] <= p[2] for p in ps) and all(ps[i][1] < ps[i + 1][1] for i in range(len(ps) - 1)): return ps
    except Exception: pass
    return None

def agree(a, b): return a is not None and b is not None and [p[0] for p in a] == [p[0] for p in b] and all(abs(a[i][1] - b[i][1]) <= 1 for i in range(1, len(a)))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect"]); ap.add_argument("--batch"); ap.add_argument("--model"); ap.add_argument("--effort", default="high")
    a = ap.parse_args(); a.model = a.model or os.getenv("OPENAI_MODEL_JUDGE")
    bj, meta_p, out = RUNS / "sol_hq_year_recheck_batches.json", RUNS / "sol_hq_year_recheck_meta.json", RUNS / "sol_hq_year_final.csv"
    d0 = pd.read_csv(RUNS / "sol_hq_year_full.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig"); d0 = d0[d0.moved == "true"].reset_index(drop=True)
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"], max_retries=8, timeout=900)
    if a.cmd == "prompts":
        reqs = []
        for r in d0.itertuples():
            p = PROMPT.format(name=r.string, country=AJ.NAME[r.country], y0=r.y0, y1=r.y1, today=r.state_today, sts="; ".join(states(r.country)))
            for k in (0, 1): reqs.append((f"{r.Index}_{k}", p))
        tin = sum(len(x[1]) for x in reqs) / 4
        print(f"{len(d0)} strings x 2 runs = {len(reqs):,} requests, ~{tin/1e6:.2f}M input tokens; est. batch cost ~${(tin*2 + len(reqs)*3000*10)/1e6*0.5:,.0f} (assumes ~3,000 reasoning tokens per request at high effort; the real cost is printed by collect)")
        if a.batch != "submit": print("Dry run. Add --batch submit to send."); return
        ids = []
        for k in range(0, len(reqs), CH):
            part = reqs[k:k + CH]; p = RUNS / f"sol_hq_year_recheck_in{k // CH}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for cid, txt in part: f.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": {"model": a.model, "reasoning_effort": a.effort, "messages": [{"role": "user", "content": txt}], "response_format": {"type": "json_object"}}}) + "\n")
            b = cl.batches.create(input_file_id=cl.files.create(file=open(p, "rb"), purpose="batch").id, endpoint="/v1/chat/completions", completion_window="24h")
            ids.append(b.id); json.dump(ids, open(bj, "w")); print(f"Submitted batch {b.id} ({len(part):,} requests)")
        return
    ids = json.load(open(bj)); ans = {}; tin = tout = 0
    for bid in ids:
        b = cl.batches.retrieve(bid); print(f"batch {bid}: {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
        if b.status != "completed": print("Not finished yet. Run this command again later."); return
        for line in cl.files.content(b.output_file_id).text.splitlines():
            o = json.loads(line)
            try:
                body = o["response"]["body"]; u = body.get("usage", {}); tin += u.get("prompt_tokens", 0); tout += u.get("completion_tokens", 0); ans[o["custom_id"]] = json.loads(body["choices"][0]["message"]["content"])
            except Exception: ans[o["custom_id"]] = {}
    rows = []
    for r in d0.itertuples():
        sts = set(states(r.country)); j = [ans.get(f"{r.Index}_{k}", {}) for k in (0, 1)]
        ps = [norm(x.get("periods", []), r.state_today, sts) if str(x.get("moved", "")).lower() == "true" and str(x.get("c", "")) == "H" else None for x in j]
        ok = agree(ps[0], ps[1]); per, st, today = (ps[0], "accepted_2runs", r.state_today) if ok else ([], "not_confirmed", r.state_today)
        per = [list(p) for p in per]
        if (r.country, r.string) in HAND: per, t2 = HAND[(r.country, r.string)]; st, today = "hand_corrected", (t2 or r.state_today)
        rows.append((r.country, r.send_id, r.string, today, int(r.n_references), json.dumps(per, ensure_ascii=False), st, j[0].get("why", ""), j[1].get("why", "")))
    d = pd.DataFrame(rows, columns=["country", "send_id", "string", "state_today", "n_references", "periods", "status", "why_run1", "why_run2"]); d.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"tokens: {tin:,} in, {tout:,} out -> actual batch cost ~${(tin*2 + tout*10)/1e6*0.5:,.2f}")
    print(f"{len(d)} moved strings: {d.status.value_counts().to_dict()}; accepted share of their references: {d[d.status != 'not_confirmed'].n_references.sum()/d.n_references.sum():.0%}")
    print("TEST on the errors found by hand (the re-run alone, before the hand corrections):")
    for (c, s), (per, _) in HAND.items():
        x = d0[(d0.country == c) & (d0.string == s)]
        if len(x) == 0: print(f"  {s}: not in the list"); continue
        i = x.index[0]; sts = set(states(c)); p0 = [norm(ans.get(f"{i}_{k}", {}).get("periods", []), x.state_today.iloc[0], sts) for k in (0, 1)]
        print(f"  {s}: run1 {[(p[0], p[1]) for p in p0[0]] if p0[0] else None} | run2 {[(p[0], p[1]) for p in p0[1]] if p0[1] else None} | agree {agree(*p0)} | truth {[(p[0], p[1]) for p in per]}")
    acc = d[d.status == "accepted_2runs"].assign(n=lambda t: t.n_references)
    x = pd.concat([acc.sort_values("n", ascending=False).head(25), acc.iloc[25:].sample(min(25, max(len(acc) - 25, 0)), random_state=5)]) if len(acc) else acc
    x = x[["country", "string", "state_today", "periods", "why_run1", "n_references"]].assign(OK_or_correction="", Note="")
    cp = RUNS / "sol_hq_year_recheck_check.xlsx"
    if cp.exists(): print("check sheet already exists: kept as it is (it holds the hand check)")
    else: x.to_excel(cp, index=False); print(f"check sheet: {len(x)} rows (the 25 largest accepted + 25 random accepted) -> runs/sol_hq_year_recheck_check.xlsx")
if __name__ == "__main__": main()
