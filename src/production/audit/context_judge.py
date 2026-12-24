"""Context judge for strings whose meaning depends on the sentence (capital vs government, treaty vs city, language vs people vs region, which constitution).
Strings come from _work/clean_<c>_judge.csv (written by clean_rules.py apply). Finals are never modified.
  python src/production/audit/context_judge.py prompts --country can                 # dry run: counts + token estimate
  python src/production/audit/context_judge.py prompts --country can --batch submit  # half price, ~2 h
  python src/production/audit/context_judge.py collect --country can                 # after the batch finished -> _work/ctx_<c>_samples.csv, ctx_<c>_rates.csv
Stage 'sample' (default) judges up to --per-string mentions per string (one per speech); '--stage full' judges every speech with the string.
Needs OPENAI_API_KEY_JUDGE and OPENAI_MODEL_JUDGE in .env."""
import argparse, glob, json, os, re, sys, time, unicodedata
import pandas as pd
from dotenv import load_dotenv
load_dotenv()
W = "src/production/runs/finals/_work"
NAME = dict(aus='Australia', can='Canada', che='Switzerland', esp='Spain', mex='Mexico', por='Portugal', tur='Turkey', usa='the United States')
ACT = {'place_or_government_or_building': {'federal_government', 'federal_building'},   # -> recategorise to C_3
       'treaty_or_place': {'treaty'},                                                        # -> drop
       'language_people_or_place': {'language', 'ethnic_group'},                             # -> drop
       'which_constitution': {'federal_constitution'}}                                       # -> drop
Q = {'place_or_government_or_building': "How is it used here? place = the geographic place, city or an ordinary building as a location; federal_government = a figure of speech for the national/federal government, legislature or presidency (e.g. 'Washington has decided', 'Ottawa should pay'); federal_building = the named national seat of government or legislature building itself; subnational = shorthand for a state, provincial, cantonal or city government, or a state/provincial building; other = anything else.",
     'treaty_or_place': "How is it used here? treaty = it names the treaty, agreement or protocol (e.g. Kyoto targets, the Schengen rules); place = the city, town or area itself; other = anything else.",
     'language_people_or_place': "How is it used here? language = the language itself; ethnic_group = the people as an ethnic or cultural group (not a political unit); regional = adjective or noun about the region as a territory or political community (its government, economy, institutions, territory); place = a city, town or area with that name; other = anything else.",
     'which_constitution': "Which constitution is meant? federal_constitution = the national constitution of the country of the speech; state_constitution = a state, provincial or cantonal constitution; foreign = another country's or the EU constitution; other = anything else (e.g. a newspaper or street)."}
CHOICES = {'place_or_government_or_building': 'place|federal_government|federal_building|subnational|other',
           'treaty_or_place': 'treaty|place|other', 'language_people_or_place': 'language|ethnic_group|regional|place|other',
           'which_constitution': 'federal_constitution|state_constitution|foreign|other'}

def norm(s):
    s = unicodedata.normalize("NFKD", str(s).casefold())
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).replace("ı", "i").replace("ß", "ss")
    return re.sub(r"[^0-9a-z]+", " ", s).strip()

def corpus_files(c):
    return sorted(glob.glob(f"{W}/corpus_{c}_part*.parquet")) or [f"{W}/corpus_{c}.parquet"]

def window(text, phrase, k=60):
    words = text.split(); toks = []; idx = []
    for i, w in enumerate(words):
        for t in norm(w).split(): toks.append(t); idx.append(i)
    tgt = norm(phrase).split()
    if not tgt: return None
    for i in range(len(toks) - len(tgt) + 1):
        if toks[i:i + len(tgt)] == tgt:
            a, b = max(0, idx[i] - k), min(len(words), idx[i + len(tgt) - 1] + k + 1)
            return " ".join(words[a:b])
    return None

def build(c, a):
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
    js = pd.read_csv(f"{W}/clean_{c}_judge.csv", keep_default_na=False)
    if a.only: js = js[js.extracted_text.str.contains(a.only, case=False, regex=True)]
    t = pq.read_table(f"{W}/{c}.parquet", columns=["speech_id", "reference_id", "extracted_text", "category"])
    t = t.filter(pc.is_in(t["extracted_text"].cast(pa.string()), value_set=pa.array(js.extracted_text.unique().tolist()))).to_pandas()
    t["speech_id"] = t.speech_id.astype(str)
    reason = dict(zip(js.extracted_text, js.reason)); pick = []
    for s, g in t.groupby("extracted_text"):
        g = g.drop_duplicates("speech_id").sample(frac=1, random_state=42)
        if a.stage == "sample": g = g.head(a.per_string)
        pick += [(s, sid, reason[s]) for sid in g.speech_id]
    need = {sid for _, sid, _ in pick}; txt = {}
    for f in corpus_files(c):
        cor = pd.read_parquet(f, columns=["idx", "text"]); cor["k"] = cor.idx.astype(float).astype(int).astype(str)
        txt.update(zip(cor.k[cor.k.isin(need)], cor.text[cor.k.isin(need)])); del cor
    prompts = []
    for s, sid, rs in pick:
        w = window(txt.get(sid, ""), s)
        if w is None: continue
        prompts.append((s, sid, rs, f"Passage from a parliamentary speech in {NAME[c]}:\n\"...{w}...\"\n\nThe extracted phrase is {s!r}. {Q[rs]}\n"
                        f'Answer JSON: {{"verdict":"{CHOICES[rs]}"}}'))
    print(f"{c}: {len(js)} strings, {len(prompts):,} prompts, ~{sum(len(p[3]) for p in prompts)/4:,.0f} input tokens, model {a.model}")
    return prompts

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect"]); ap.add_argument("--country", required=True)
    ap.add_argument("--stage", choices=["sample", "full"], default="sample"); ap.add_argument("--per-string", type=int, default=200)
    ap.add_argument("--only", help="regex on the string, e.g. '^Ottawa$'"); ap.add_argument("--model", default=os.getenv("OPENAI_MODEL_JUDGE"))
    ap.add_argument("--batch", choices=["submit"]); a = ap.parse_args(); c = a.country
    meta, bj = f"{W}/ctx_{c}_{a.stage}_meta.csv", f"{W}/ctx_{c}_{a.stage}_batch.json"
    if a.cmd == "prompts":
        pr = build(c, a)
        if a.batch != "submit": print("Dry run. Add --batch submit to send."); return
        from openai import OpenAI
        cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"]); inp = f"{W}/ctx_{c}_{a.stage}_batch_input.jsonl"
        with open(inp, "w", encoding="utf-8") as f:
            for i, p in enumerate(pr):
                f.write(json.dumps({"custom_id": str(i), "method": "POST", "url": "/v1/chat/completions",
                                    "body": {"model": a.model, "messages": [{"role": "user", "content": p[3]}], "response_format": {"type": "json_object"}}}) + "\n")
        pd.DataFrame([p[:3] for p in pr], columns=["extracted_text", "speech_id", "reason"]).to_csv(meta, index=False)
        b = cl.batches.create(input_file_id=cl.files.create(file=open(inp, "rb"), purpose="batch").id, endpoint="/v1/chat/completions", completion_window="24h")
        json.dump({"batch_id": b.id}, open(bj, "w")); print(f"Submitted batch {b.id} ({len(pr):,} requests)."); return
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"]); b = cl.batches.retrieve(json.load(open(bj))["batch_id"])
    print(f"batch {b.id}: {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
    if b.status != "completed": print("Not finished yet. Run this command again later."); return
    res = {}
    for line in cl.files.content(b.output_file_id).text.splitlines():
        o = json.loads(line)
        try: res[int(o["custom_id"])] = json.loads(o["response"]["body"]["choices"][0]["message"]["content"]).get("verdict", "error")
        except Exception: res[int(o["custom_id"])] = "error"
    m = pd.read_csv(meta, keep_default_na=False, dtype=str); m["verdict"] = [res.get(i, "error") for i in range(len(m))]
    m["acts"] = [v in ACT[r] for v, r in zip(m.verdict, m.reason)]
    m.to_csv(f"{W}/ctx_{c}_{a.stage}_samples.csv", index=False)
    r = m.groupby(["extracted_text", "reason"]).agg(n=("acts", "size"), rate_act=("acts", "mean"), top_verdict=("verdict", lambda v: v.value_counts().index[0])).reset_index().sort_values("n", ascending=False)
    r.to_csv(f"{W}/ctx_{c}_{a.stage}_rates.csv", index=False); print(r.head(40).to_string())
if __name__ == "__main__": main()
