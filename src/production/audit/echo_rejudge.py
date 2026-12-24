"""Re-check the echo REVIEW strings (echo_<c>_review.csv) with a full-speech fuzzy search + a model on short windows. Finals are never modified.
  python src/production/audit/echo_rejudge.py prompts --country usa                 # dry run: triage counts + token estimate
  python src/production/audit/echo_rejudge.py prompts --country usa --batch submit  # half-price Batch API
  python src/production/audit/echo_rejudge.py collect --country usa                 # -> echo_<c>_rejudged.csv, echo_<c>_rejudge_drop.csv
Step 1 (free): in EVERY speech that contains the string, find the best approximate match (word stems, any word order within a small window).
        A good match (>= --found) in any speech => the phrase is really there => NOT an echo, no model call.
Step 2: otherwise the model reads a short window (best match, or the start of the speech if nothing close) in up to --samples speeches.
Step 3: a string is dropped only if no speech has a good fuzzy match AND the model says not_mentioned in every sampled speech.
Also reports how similar each string is to an example in prompts/<c>.txt (information only). Needs OPENAI_API_KEY_JUDGE in .env."""
import argparse, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from echo_item12 import W, norm, corpus_files

def stems(s):
    t = [x[:5] for x in norm(s).split() if len(x) > 2] or [x[:5] for x in norm(s).split()]
    return t

def best(words_stems, ph):
    """best share of distinct phrase stems inside a window of len(ph)+3 words; returns (score, start index)"""
    m = len(set(ph)); need = set(ph)
    if not m: return 0.0, 0
    w = len(ph) + 3
    hits = [(i, s) for i, s in enumerate(words_stems) if s in need]
    bs, bp, b = 0.0, 0, 0
    for a in range(len(hits)):
        b = max(b, a)
        while b + 1 < len(hits) and hits[b + 1][0] - hits[a][0] < w: b += 1
        sc = len({s for _, s in hits[a:b + 1]}) / m
        if sc > bs: bs, bp = sc, hits[a][0]
        if bs == 1.0: break
    return bs, bp

def wstems(text):
    words = text.split()
    return words, [norm(x).replace(" ", "")[:5] for x in words]

def build(c, a):
    rv = pd.read_csv(f"{W}/echo_{c}_review.csv", keep_default_na=False)
    refs = pd.read_csv(f"{W}/echo_{c}_refs.csv", dtype={"speech_id": str}, keep_default_na=False)
    refs = refs[refs.extracted_text.isin(set(rv.extracted_text))].drop_duplicates(["extracted_text", "speech_id"])
    refs = refs.groupby("extracted_text").head(a.max_speeches)
    need = set(refs.speech_id); txt = {}
    for f in corpus_files(c):
        cor = pd.read_parquet(f, columns=["idx", "text"]); cor["k"] = cor.idx.astype(float).astype(int).astype(str)
        cor = cor[cor.k.isin(need)]; txt.update(zip(cor.k, cor.text)); del cor
    pw, ps = wstems(open(f"prompts/{c}.txt", encoding="utf-8").read())
    rows = []
    for s, g in refs.groupby("extracted_text", sort=False):
        ph = stems(s); psim, _ = best(ps, ph)
        for sid in g.speech_id:
            words, st = wstems(txt[sid]); sc, pos = best(st, ph)
            rows.append(dict(extracted_text=s, speech_id=sid, fuzzy=round(sc, 3), pos=pos, prompt_sim=round(psim, 3), n_words=len(words)))
    tri = pd.DataFrame(rows)
    found = set(tri[tri.fuzzy >= a.found].extracted_text)
    todo = tri[~tri.extracted_text.isin(found)].sort_values(["extracted_text", "fuzzy"], ascending=[True, False]).groupby("extracted_text").head(a.samples)
    prompts = []
    for r in todo.itertuples():
        words = txt[r.speech_id].split()
        if r.fuzzy >= 0.5: lo = max(0, r.pos - a.window // 2); sp = " ".join(words[lo:lo + a.window]); note = "an excerpt around the closest text"
        else: sp = " ".join(words[:a.start_words]); note = "the start of the speech (no close text was found by an automatic search of the whole speech)"
        prompts.append((r.extracted_text, r.speech_id, f"A model extracted the phrase below from a parliamentary speech, but an exact text search did not find it.\n"
            f"Phrase: {r.extracted_text!r}\n\nSpeech ({note}):\n{sp}\n\nIs this phrase (or the same thing under a different spelling, accent, word ending, plural/gender form, "
            "abbreviation or translation) actually mentioned here? If not, answer not_mentioned. "
            'Answer JSON: {"verdict":"mentioned"|"not_mentioned","evidence":"short quote, or empty"}'))
    print(f"{c}: {len(rv)} review strings; {len(found)} found by fuzzy search in the full speech (not echoes, no model call); "
          f"{rv.extracted_text.nunique()-len(found)} go to the model: {len(prompts)} prompts, ~{sum(len(p[2]) for p in prompts)/4:,.0f} input tokens")
    return prompts, tri, found

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect"]); ap.add_argument("--country", required=True)
    ap.add_argument("--model", default=None); ap.add_argument("--samples", type=int, default=5); ap.add_argument("--max-speeches", type=int, default=60)
    ap.add_argument("--found", type=float, default=0.8); ap.add_argument("--window", type=int, default=400); ap.add_argument("--start-words", type=int, default=1200)
    ap.add_argument("--batch", choices=["submit"])
    a = ap.parse_args(); c = a.country
    from dotenv import load_dotenv; load_dotenv(); a.model = a.model or os.getenv("OPENAI_MODEL_JUDGE")
    meta, bj, trp = f"{W}/echo_{c}_rejudge_meta.csv", f"{W}/echo_{c}_rejudge_batch.json", f"{W}/echo_{c}_rejudge_triage.csv"
    if a.cmd == "prompts":
        pr, tri, found = build(c, a); tri.to_csv(trp, index=False)
        if a.batch != "submit": print(f"Dry run, model {a.model}. Add --batch submit to send."); return
        if not pr: print("Nothing to send."); return
        from openai import OpenAI
        cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"]); inp = f"{W}/echo_{c}_rejudge_batch_input.jsonl"
        with open(inp, "w", encoding="utf-8") as f:
            for i, p in enumerate(pr):
                f.write(json.dumps({"custom_id": str(i), "method": "POST", "url": "/v1/chat/completions",
                                    "body": {"model": a.model, "messages": [{"role": "user", "content": p[2]}], "response_format": {"type": "json_object"}}}) + "\n")
        pd.DataFrame([p[:2] for p in pr], columns=["extracted_text", "speech_id"]).to_csv(meta, index=False)
        b = cl.batches.create(input_file_id=cl.files.create(file=open(inp, "rb"), purpose="batch").id, endpoint="/v1/chat/completions", completion_window="24h")
        json.dump({"batch_id": b.id, "model": a.model}, open(bj, "w")); print(f"Submitted batch {b.id} ({len(pr):,} requests)."); return
    from openai import OpenAI
    tri = pd.read_csv(trp, dtype={"speech_id": str}, keep_default_na=False)
    rv = pd.read_csv(f"{W}/echo_{c}_review.csv", keep_default_na=False)
    found = set(tri[tri.fuzzy >= a.found].extracted_text)
    if os.path.exists(bj):
        cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"]); b = cl.batches.retrieve(json.load(open(bj))["batch_id"])
        print(f"batch {b.id}: {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
        if b.status != "completed": print("Not finished yet. Run this command again later."); return
        res = {}
        for line in cl.files.content(b.output_file_id).text.splitlines():
            o = json.loads(line)
            try: res[int(o["custom_id"])] = json.loads(o["response"]["body"]["choices"][0]["message"]["content"])
            except Exception: res[int(o["custom_id"])] = {"verdict": "error", "evidence": ""}
        m = pd.read_csv(meta, keep_default_na=False, dtype=str)
        m["verdict"] = [res.get(i, {}).get("verdict", "error") for i in range(len(m))]; m["evidence"] = [res.get(i, {}).get("evidence", "") for i in range(len(m))]
        m.to_csv(f"{W}/echo_{c}_rejudge_samples.csv", index=False)
        g = m.groupby("extracted_text").verdict.agg(lambda v: "echo" if set(v) == {"not_mentioned"} else ("mixed" if "mentioned" in set(v) else "error"))
    else: g = pd.Series(dtype=str)
    def verdict(s):
        if s in found: return "found_fuzzy"
        return g.get(s, "not_judged")
    rv["rejudge"] = rv.extracted_text.map(verdict)
    ps = tri.groupby("extracted_text").agg(best_fuzzy=("fuzzy", "max"), prompt_sim=("prompt_sim", "max")).reset_index()
    rv = rv.merge(ps, on="extracted_text", how="left"); rv.to_csv(f"{W}/echo_{c}_rejudged.csv", index=False)
    refs = pd.read_csv(f"{W}/echo_{c}_refs.csv", dtype={"speech_id": str, "reference_id": str}, keep_default_na=False)
    keep = set(rv[rv.rejudge == "echo"].extracted_text)
    refs[refs.extracted_text.isin(keep)].assign(reason="echo_review_rejudged").to_csv(f"{W}/echo_{c}_rejudge_drop.csv", index=False)
    print(rv.groupby("rejudge", dropna=False).n_refs.agg(["count", "sum"]).rename(columns={"count": "strings", "sum": "refs"}).to_string())

if __name__ == "__main__": main()
