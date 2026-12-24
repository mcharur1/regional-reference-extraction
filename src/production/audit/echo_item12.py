"""
Item 12: prompt-example echoes (references whose text is not in their own speech). Read-only, writes review files only.

Step 1  candidates: finds C_1/C_2 references not found in their own speech (accents, case, suffixes ignored)
        python src/production/audit/echo_item12.py candidates --country tur
        -> _work/echo_<c>_refs.csv (every not-found reference) and _work/echo_<c>_strings.csv (one row per string)
Step 2  judge: for each string that repeats (>= --min-refs not-found references), a model reads up to --samples speeches
        where it was not found and says mentioned / not_mentioned. A string is an ECHO only if it is
        not_mentioned in every sample.   Needs OPENAI_API_KEY_JUDGE and OPENAI_MODEL_JUDGE in .env
        python src/production/audit/echo_item12.py judge --country tur            (dry run: cost estimate only)
        python src/production/audit/echo_item12.py judge --country tur --run
        half price:  ... judge --country tur --run --batch submit    then later    ... judge --country tur --batch collect
        -> _work/echo_<c>_judged.csv
Nothing in the finals is changed. Dropping happens in a later step, after you have reviewed the lists.
"""
import argparse, glob, json, os, re, sys, time, unicodedata
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from dotenv import load_dotenv
load_dotenv()
W = "src/production/runs/finals/_work"


def norm(s):
    s = unicodedata.normalize("NFKD", str(s).casefold())
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).replace("ı", "i").replace("ß", "ss")
    return re.sub(r"[^0-9a-z]+", " ", s).strip()


def found(text, sn):
    k = norm(text)
    if not k:
        return False
    if f" {k} " in sn:
        return True
    stem = norm(re.split(r"[’'`]", str(text))[0])
    return bool(stem) and f" {stem} " in sn


def corpus_files(c):
    fs = sorted(glob.glob(f"{W}/corpus_{c}_part*.parquet"))
    return fs or [f"{W}/corpus_{c}.parquet"]


def candidates(c):
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pcm
    t = pq.read_table(f"{W}/{c}.parquet", columns=["speech_id", "reference_id", "extracted_text", "category"])
    t = t.set_column(0, "speech_id", pcm.cast(t["speech_id"], pa.string()))
    t = t.filter(pcm.is_in(t["category"], value_set=pa.array(["C_1", "C_2"])))
    rows = []
    for f in corpus_files(c):
        cor = pd.read_parquet(f, columns=["idx", "text"])
        txt = dict(zip(cor.idx.astype(float).astype(int).astype(str), cor.text)); del cor
        sub = t.filter(pcm.is_in(t["speech_id"], value_set=pa.array(list(txt.keys())))).to_pandas()
        for sid, g in sub.groupby("speech_id", sort=False):
            sn = f" {norm(txt[sid])} "
            for rid, s, cat in zip(g.reference_id, g.extracted_text, g.category):
                if not found(s, sn):
                    rows.append((sid, rid, s, cat))
        print(f"  {os.path.basename(f)} done, not found so far {len(rows):,}", flush=True)
        del txt, sub
    refs = pd.DataFrame(rows, columns=["speech_id", "reference_id", "extracted_text", "category"])
    refs.to_csv(f"{W}/echo_{c}_refs.csv", index=False)
    st = (refs.groupby("extracted_text").agg(n_refs=("reference_id", "size"), n_speeches=("speech_id", "nunique"),
                                              categories=("category", lambda x: "/".join(sorted(set(x)))))
          .sort_values("n_refs", ascending=False).reset_index())
    st.to_csv(f"{W}/echo_{c}_strings.csv", index=False)
    print(f"{c}: {len(refs):,} not-found references, {len(st):,} unique strings; "
          f"strings with >=3 refs cover {st[st.n_refs>=3].n_refs.sum():,} refs")


def build_prompts(c, a):
    refs = pd.read_csv(f"{W}/echo_{c}_refs.csv", dtype={"speech_id": str}, keep_default_na=False)
    st = pd.read_csv(f"{W}/echo_{c}_strings.csv", keep_default_na=False)
    st = st[st.n_refs >= a.min_refs].head(a.max_strings)
    cover = st.n_refs.sum() / max(len(refs), 1)
    pick = []
    for s in st.extracted_text:
        g = refs[refs.extracted_text == s].drop_duplicates("speech_id").sample(frac=1, random_state=42).head(a.samples)
        pick += [(s, sid) for sid in g.speech_id]
    need = {sid for _, sid in pick}
    txt = {}
    for f in corpus_files(c):
        cor = pd.read_parquet(f, columns=["idx", "text"])
        cor["k"] = cor.idx.astype(float).astype(int).astype(str)
        cor = cor[cor.k.isin(need)]
        txt.update(zip(cor.k, cor.text))
    prompts = []
    for s, sid in pick:
        sp = " ".join(txt[sid].split()[:4000])
        prompts.append((s, sid, f"A model extracted the phrase below from a parliamentary speech, but an exact search did not find it.\n"
                        f"Phrase: {s!r}\n\nSpeech:\n{sp}\n\nIs the phrase mentioned in the speech, allowing for spelling, accents, word endings, "
                        "plural/gender forms, abbreviations or translation? Answer JSON: "
                        '{"verdict":"mentioned"|"not_mentioned","evidence":"short quote from the speech or empty"}'))
    print(f"{len(st):,} strings, {len(prompts):,} prompts, ~{sum(len(p) for *_, p in prompts)/4:,.0f} input tokens; "
          f"these strings cover {cover:.1%} of the not-found references. Model: {a.model}")
    return st, prompts


def finish(c, st, prompts, results):
    d = pd.DataFrame([{"extracted_text": s, "speech_id": sid, **r} for (s, sid, _), r in zip(prompts, results)])
    d.to_csv(f"{W}/echo_{c}_samples.csv", index=False)
    g = d.groupby("extracted_text").verdict.agg(lambda v: "echo" if set(v) == {"not_mentioned"} else
                                                 ("variant" if "mentioned" in set(v) and "not_mentioned" not in set(v) else
                                                  ("mixed" if "mentioned" in set(v) else "error")))
    out = st.merge(g.rename("judge").reset_index(), on="extracted_text")
    out.to_csv(f"{W}/echo_{c}_judged.csv", index=False)
    print(out.groupby("judge").n_refs.agg(["count", "sum"]).rename(columns={"count": "strings", "sum": "refs"}).to_string())


def drops(c):
    """Drop list = judged echoes whose text is word for word an example in prompts/<c>.txt (certain).
    Echoes NOT in the prompt go to a review file and are not dropped."""
    d = pd.read_csv(f"{W}/echo_{c}_judged.csv", keep_default_na=False)
    refs = pd.read_csv(f"{W}/echo_{c}_refs.csv", dtype={"speech_id": str, "reference_id": str}, keep_default_na=False)
    pr = " " + norm(open(f"prompts/{c}.txt", encoding="utf-8").read()) + " "
    e = d[d.judge == "echo"].copy()
    e["in_prompt"] = pd.Series([(" " + norm(t) + " ") in pr for t in e.extracted_text], index=e.index, dtype=bool)
    sure = set(e[e.in_prompt].extracted_text)
    out = refs[refs.extracted_text.isin(sure)]
    out.assign(reason="prompt_example_echo").to_csv(f"{W}/echo_{c}_drop.csv", index=False)
    e[~e.in_prompt].to_csv(f"{W}/echo_{c}_review.csv", index=False)
    print(f"{c}: drop {len(out):,} references ({len(sure)} strings, in the prompt); "
          f"to review, not dropped: {(~e.in_prompt).sum()} strings / {e[~e.in_prompt].n_refs.sum()} refs")


def judge(c, a):
    from openai import OpenAI
    meta_p, batch_p = f"{W}/echo_{c}_batch_meta.csv", f"{W}/echo_{c}_batch.json"
    if a.batch == "collect":
        cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"])
        info = json.load(open(batch_p)); b = cl.batches.retrieve(info["batch_id"])
        print(f"batch {b.id}: status {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
        if b.status != "completed":
            print("Not finished yet. Run this command again later."); return
        raw = cl.files.content(b.output_file_id).text
        res = {}
        for line in raw.splitlines():
            o = json.loads(line); i = int(o["custom_id"])
            try:
                res[i] = json.loads(o["response"]["body"]["choices"][0]["message"]["content"])
            except Exception:
                res[i] = {"verdict": "error", "evidence": "no answer"}
        m = pd.read_csv(meta_p, keep_default_na=False, dtype=str)
        prompts = list(zip(m.extracted_text, m.speech_id, [""] * len(m)))
        results = [res.get(i, {"verdict": "error", "evidence": "missing"}) for i in range(len(m))]
        st = pd.read_csv(f"{W}/echo_{c}_strings.csv", keep_default_na=False)
        st = st[st.extracted_text.isin(set(m.extracted_text))]
        finish(c, st, prompts, results); return
    st, prompts = build_prompts(c, a)
    if not a.run:
        print("Dry run. Add --run (and --batch submit for half price) to call the API."); return
    if not a.model or not os.getenv("OPENAI_API_KEY_JUDGE"):
        sys.exit("Set OPENAI_API_KEY_JUDGE and OPENAI_MODEL_JUDGE in .env (or --model).")
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"])
    if a.batch == "submit":
        inp = f"{W}/echo_{c}_batch_input.jsonl"
        with open(inp, "w", encoding="utf-8") as f:
            for i, (_, _, p) in enumerate(prompts):
                f.write(json.dumps({"custom_id": str(i), "method": "POST", "url": "/v1/chat/completions",
                                    "body": {"model": a.model, "messages": [{"role": "user", "content": p}],
                                             "response_format": {"type": "json_object"}}}) + "\n")
        pd.DataFrame([(s, sid) for s, sid, _ in prompts], columns=["extracted_text", "speech_id"]).to_csv(meta_p, index=False)
        up = cl.files.create(file=open(inp, "rb"), purpose="batch")
        b = cl.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions", completion_window="24h")
        json.dump({"batch_id": b.id}, open(batch_p, "w"))
        print(f"Submitted batch {b.id} ({len(prompts):,} requests). Collect later with: "
              f"python src/production/audit/echo_item12.py judge --country {c} --batch collect")
        return

    def call(p):
        for k in range(4):
            try:
                r = cl.chat.completions.create(model=a.model, messages=[{"role": "user", "content": p[2]}],
                                               response_format={"type": "json_object"})
                return json.loads(r.choices[0].message.content)
            except Exception as e:
                if k == 3: return {"verdict": "error", "evidence": str(e)[:100]}
                time.sleep(2 ** k)
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(call, prompts))
    finish(c, st, prompts, res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["candidates", "judge", "drops"])
    ap.add_argument("--country", required=True)
    ap.add_argument("--min-refs", type=int, default=3)
    ap.add_argument("--max-strings", type=int, default=3000)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--model", default=os.getenv("OPENAI_MODEL_JUDGE"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--batch", choices=["submit", "collect"], default=None, help="half-price Batch API: submit now, collect later")
    a = ap.parse_args()
    {'candidates': lambda: candidates(a.country), 'judge': lambda: judge(a.country, a), 'drops': lambda: drops(a.country)}[a.cmd]()
