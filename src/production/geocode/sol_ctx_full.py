"""
src/production/geocode/sol_ctx_full.py -- full-read check of the "unconfirmed" strings (state_check == unconfirmed in <c>_string_state_v2.csv).
Sol reads EVERY speech where the string occurs (passage = +-70 words, one per speech), in chunks of 20 passages per request (same prompt as sol_ctx.py).
Decision per string: keep State S only if every confident (H) chunk answer is S and S answers in at least half of the chunks; otherwise blank (the passages do not settle one State).
Only the text of the speeches is used (never the speaker or the constituency).
  python src/production/geocode/sol_ctx_full.py prompts --country usa [--limit 100] [--batch submit]   dry run (counts + cost estimate); --batch submit sends it
  python src/production/geocode/sol_ctx_full.py collect --country usa [--limit 100]                    -> runs/sol_ctx_<c>_full.csv  (one row per string)  [+ _chunks.csv]
"""
import os, json, argparse
import pandas as pd
from dotenv import load_dotenv
import amb_judge as AJ
from sol_hq import states
from sol_ctx import PROMPT
from prepare_geocode import RUNS
load_dotenv(); CH = 3000

def targets(c, scope="unconfirmed"):   # unconfirmed: strings the 3-passage pass could not confirm;  verify: every Google / place-pass answer (for countries never checked, e.g. che)
    d = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_string_state_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d = d[(d.state_check == "unconfirmed") & (d.send_id != "")] if scope == "unconfirmed" else d[(d.status == "resolved") & d.state_method.isin(["google", "sol_place"]) & (d.send_id != "")]
    return d[["send_id", "geocode_query", "State"]].drop_duplicates("send_id")

def build(c, a):
    t = targets(c, a.scope)
    if a.limit: t = t.sample(min(a.limit, len(t)), random_state=5)
    m = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_geocode_mapping_v2.csv", dtype=str, keep_default_na=False, usecols=["send_id", "query_id"])
    keep = set(t.send_id); q2s = {q: s for s, q in zip(m.send_id, m.query_id) if s in keep}
    rm = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_geocode_reference_map.csv", dtype=str, keep_default_na=False, usecols=["speech_id", "extracted_text", "query_id"])
    rm = rm[rm.query_id.isin(q2s)]; rm["send_id"] = rm.query_id.map(q2s)
    rm = rm.drop_duplicates(["send_id", "speech_id"])
    name = dict(zip(t.send_id, t.geocode_query)); need = {}
    for r in rm.itertuples(): need.setdefault(r.speech_id, []).append((r.send_id, r.extracted_text))
    win = {}                                   # (send_id, speech_id) -> passage ; windows are cut while the corpus is read, so the texts are never all in memory
    for f in AJ.corpus_files(c):
        cor = pd.read_parquet(f, columns=["idx", "text"]); cor["k"] = cor.idx.astype(float).astype(int).astype(str)
        cor = cor[cor.k.isin(need)]
        for k, tx in zip(cor.k, cor.text):
            for sid, et in need[k]:
                w = AJ.window(tx, et) or AJ.window(tx, name[sid])
                if w: win[(sid, k)] = w
        del cor
    per = {}
    for (sid, k), w in win.items(): per.setdefault(sid, []).append((k, w))
    reqs = []
    for sid, ps in per.items():
        ps = sorted(ps); import random; random.Random(42).shuffle(ps)
        chunks = [ps[i:i + a.chunk] for i in range(0, len(ps), a.chunk)]
        for j, ch in enumerate(chunks):
            txt = "\n\n".join(f'{i+1}. "...{w}..."' for i, (_, w) in enumerate(ch))
            reqs.append((sid, name[sid], j, len(chunks), PROMPT.format(k=len(ch), country=AJ.NAME[c], phrase=name[sid], passages=txt, sts="; ".join(states(c)))))
    tin = sum(len(x[4]) for x in reqs) / 4
    print(f"{c}: {len(t):,} unconfirmed strings, {len(per):,} with passages, {sum(len(v) for v in per.values()):,} passages, {len(reqs):,} requests, ~{tin/1e6:.1f}M input tokens; est. batch cost ~${(tin*2 + len(reqs)*60*10)/1e6*0.5:,.0f} (estimate, before reasoning tokens)")
    return reqs

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect"]); ap.add_argument("--country", required=True); ap.add_argument("--limit", type=int)
    ap.add_argument("--chunk", type=int, default=20); ap.add_argument("--scope", default="unconfirmed", choices=["unconfirmed", "verify"]); ap.add_argument("--batch"); ap.add_argument("--model"); ap.add_argument("--effort", default="low"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--price-in", type=float, default=2.0); ap.add_argument("--price-out", type=float, default=10.0)
    a = ap.parse_args(); c = a.country; a.model = a.model or os.getenv("OPENAI_MODEL_JUDGE"); tag = c + ("_pilot" if a.limit else "") + ("_verify" if a.scope == "verify" else "") + "_full"
    bj, meta_p, out = RUNS / f"sol_ctx_{tag}_batches.json", RUNS / f"sol_ctx_{tag}_meta.json", RUNS / f"sol_ctx_{tag}.csv"
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"], max_retries=8, timeout=900)
    if a.cmd == "prompts":
        reqs = build(c, a)
        if a.batch != "submit": print("Dry run. Add --batch submit to send."); return
        ids = json.load(open(bj)) if (a.resume and bj.exists()) else []; meta = json.load(open(meta_p)) if (a.resume and meta_p.exists()) else {}
        for k in range(len(ids) * CH, len(reqs), CH):
            part = reqs[k:k + CH]; p = RUNS / f"sol_ctx_{tag}_in{k // CH}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for i, (sid, q, j, n, pr) in enumerate(part):
                    cid = f"{k // CH}_{i}"; meta[cid] = (sid, q, j, n)
                    f.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": {"model": a.model, "reasoning_effort": a.effort,
                            "messages": [{"role": "user", "content": pr}], "response_format": {"type": "json_object"}}}) + "\n")
            try:
                b = cl.batches.create(input_file_id=cl.files.create(file=open(p, "rb"), purpose="batch").id, endpoint="/v1/chat/completions", completion_window="24h")
            except Exception as e:
                print(f"STOPPED at part {k // CH} ({len(ids)} parts already submitted and saved): {str(e)[:300]}\nRun the same command again with --resume to continue."); break
            ids.append(b.id); json.dump(ids, open(bj, "w")); json.dump(meta, open(meta_p, "w"))
            print(f"Submitted batch {b.id} ({len(part):,} requests), part {k // CH + 1} of {-(-len(reqs) // CH)}")
        return
    ids = json.load(open(bj)); meta = json.load(open(meta_p)); rows = []; tin = tout = 0; ok_list = set(states(c))
    for bid in ids:
        b = cl.batches.retrieve(bid); print(f"batch {bid}: {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
        if b.status != "completed": print("Not finished yet. Run this command again later."); return
        for line in cl.files.content(b.output_file_id).text.splitlines():
            o = json.loads(line); sid, q, j, n = meta[o["custom_id"]]
            try:
                body = o["response"]["body"]; u = body.get("usage", {}); tin += u.get("prompt_tokens", 0); tout += u.get("completion_tokens", 0)
                r = json.loads(body["choices"][0]["message"]["content"]); s = str(r.get("s", "") or "").strip(); cf = str(r.get("c", ""))
            except Exception: s, cf = "ERR", ""
            rows.append((c, sid, q, j, n, s if s in ok_list else "", cf))
    ch = pd.DataFrame(rows, columns=["country", "send_id", "geocode_query", "chunk", "n_chunks", "state", "conf"]); ch.to_csv(RUNS / f"sol_ctx_{tag}_chunks.csv", index=False, encoding="utf-8-sig")
    res = []
    for sid, g in ch.groupby("send_id"):
        n = int(g.n_chunks.iloc[0]); h = g[(g.state != "") & (g.conf == "H")]; sts = set(h.state)
        if len(sts) == 1 and len(h) * 2 >= n: S, dec = next(iter(sts)), "settled"
        elif len(sts) > 1: S, dec = "", "conflict"
        else: S, dec = "", "not_settled"
        res.append((c, sid, g.geocode_query.iloc[0], S, dec, n, len(h), len(sts)))
    d = pd.DataFrame(res, columns=["country", "send_id", "geocode_query", "state_full", "decision", "n_chunks", "n_chunks_confident", "n_distinct_states"])
    old = targets(c, a.scope).set_index("send_id").State; d["state_old"] = d.send_id.map(old)
    d["check"] = d.apply(lambda r: "full_read_agrees" if r.state_full and r.state_full == r.state_old else ("full_read_replaced" if r.state_full else "unconfirmed"), axis=1)
    d.to_csv(out, index=False, encoding="utf-8-sig")
    if a.scope == "verify":   # check sheet = random 100 rows of the run (pilot or full)
        x = d.sample(min(100, len(d)), random_state=1).assign(OK_or_correction="", Note=""); x.to_excel(RUNS / f"sol_ctx_{tag}_check.xlsx", index=False); print(f"check sheet: {len(x)} rows -> runs/sol_ctx_{tag}_check.xlsx")
    print(f"tokens: {tin:,} in, {tout:,} out -> actual batch cost ~${(tin*a.price_in + tout*a.price_out)/1e6*0.5:,.2f}")
    print(f"{len(d):,} strings: {d.decision.value_counts().to_dict()}; check {d.check.value_counts().to_dict()}")
if __name__ == "__main__": main()
