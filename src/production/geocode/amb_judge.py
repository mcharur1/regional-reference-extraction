"""Context judge for the strings the string-labeller (label_strings.py, tag v2) marked AMB: the string alone does not say which place/institution it is.
For each AMB string with >= --min-refs references it reads up to --per-string mentions (one per speech) with the surrounding words and decides what the mention is
and, when the passage or common knowledge settles it, the state/province/region. Finals are never modified.
  python src/production/geocode/amb_judge.py prompts --country can                 # dry run: counts + token/cost estimate
  python src/production/geocode/amb_judge.py prompts --country can --batch submit  # half price batch
  python src/production/geocode/amb_judge.py collect --country can                 # -> runs/<c>_geocode/<c>_amb_mentions.csv and <c>_amb_strings.csv
Needs OPENAI_API_KEY_JUDGE and OPENAI_MODEL_JUDGE in .env."""
import argparse, glob, json, os, re, unicodedata
from pathlib import Path
import pandas as pd

RUNS = Path(__file__).resolve().parent.parent / "runs"
W = RUNS / "finals" / "_work"
NAME = dict(aus="Australia", can="Canada", che="Switzerland", esp="Spain", mex="Mexico", por="Portugal", tur="Turkey", usa="the United States")
READ = ["domestic_place", "domestic_institution", "foreign", "national_government", "other", "unclear"]
Q = """The extracted phrase is {s!r} (category {cat}: C_1 = a claim about a regional place, C_2 = an institution that is not the national government).
What does it refer to in this passage?
domestic_place = a place inside {country} below national level (state, province, region, city, town, river, park, street...)
domestic_institution = an institution, company, school, club or organisation located in {country}
foreign = a place or institution outside {country}
national_government = a figure of speech or building for the national government / federal institutions of {country} (e.g. 'Washington has decided')
other = not a place or institution (person, concept, group of people, noise)
unclear = the passage does not settle it
If domestic_place or domestic_institution, give "state": the state/province/region/canton of {country} it belongs to, only if the passage or well-established knowledge settles it; otherwise "". Do not guess.
Answer JSON only: {{"reading":"...","state":"..."}}"""

def norm(s):
    s = unicodedata.normalize("NFKD", str(s).casefold())
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).replace("ı", "i").replace("ß", "ss")
    return re.sub(r"[^0-9a-z]+", " ", s).strip()

def window(text, phrase, k=70):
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

def corpus_files(c):
    return sorted(glob.glob(str(W / f"corpus_{c}_part*.parquet"))) or [str(W / f"corpus_{c}.parquet")]

def build(c, a):
    lab = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_string_labels_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    lab["n"] = lab.n_references.astype(int); amb = lab[(lab.label == "AMB") & (lab.n >= a.min_refs)]
    rm = pd.read_csv(RUNS / f"{c}_geocode" / f"{c}_geocode_reference_map.csv", dtype=str, keep_default_na=False, usecols=["speech_id", "category", "extracted_text", "clean_text", "query_id"])
    rm = rm[rm.query_id.isin(set(amb.query_id))]
    pick = []
    for q, g in rm.groupby("query_id"):
        g = g.drop_duplicates("speech_id").sample(frac=1, random_state=42).head(a.per_string)
        pick += [(q, r.speech_id, r.extracted_text, r.category) for r in g.itertuples()]
    need = {sid for _, sid, _, _ in pick}; txt = {}
    for f in corpus_files(c):
        cor = pd.read_parquet(f, columns=["idx", "text"]); cor["k"] = cor.idx.astype(float).astype(int).astype(str)
        sel = cor.k.isin(need); txt.update(zip(cor.k[sel], cor.text[sel])); del cor
    qs = dict(zip(amb.query_id, amb.geocode_query)); prompts = []
    for q, sid, et, cat in pick:
        w = window(txt.get(sid, ""), et) or window(txt.get(sid, ""), qs[q])
        if w is None: continue
        prompts.append((q, sid, et, f"Passage from a parliamentary speech in {NAME[c]}:\n\"...{w}...\"\n\n" + Q.format(s=et, cat=cat.split("|")[0], country=NAME[c])))
    tin = sum(len(p[3]) for p in prompts) / 4; est = (tin * a.price_in + len(prompts) * 25 * a.price_out) / 1e6 * 0.5
    print(f"{c}: {len(amb):,} AMB strings with >= {a.min_refs} refs ({amb.n.sum():,} refs), {len(pick):,} mentions picked, {len(prompts):,} found in the speeches, "
          f"~{tin/1e6:.1f}M input tokens, model {a.model}; est. batch cost ~${est:,.0f} (estimate, batch = half price)")
    return prompts

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect"]); ap.add_argument("--country", required=True)
    ap.add_argument("--min-refs", type=int, default=3); ap.add_argument("--per-string", type=int, default=3); ap.add_argument("--model")
    ap.add_argument("--batch", choices=["submit"]); ap.add_argument("--price-in", type=float, default=2.0); ap.add_argument("--price-out", type=float, default=10.0)
    a = ap.parse_args(); c = a.country
    from dotenv import load_dotenv; load_dotenv(); a.model = a.model or os.getenv("OPENAI_MODEL_JUDGE")
    d = RUNS / f"{c}_geocode"; meta, bj, inp = d / f"{c}_amb_meta.csv", d / f"{c}_amb_batch.json", d / f"{c}_amb_input.jsonl"
    if a.cmd == "prompts":
        pr = build(c, a)
        if a.batch != "submit": print("Dry run. Add --batch submit to send."); return
        from openai import OpenAI
        cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"])
        with open(inp, "w", encoding="utf-8") as f:
            for i, p in enumerate(pr):
                f.write(json.dumps({"custom_id": str(i), "method": "POST", "url": "/v1/chat/completions", "body": {"model": a.model, "messages": [{"role": "user", "content": p[3]}], "response_format": {"type": "json_object"}}}) + "\n")
        pd.DataFrame([p[:3] for p in pr], columns=["query_id", "speech_id", "extracted_text"]).to_csv(meta, index=False, encoding="utf-8-sig")
        b = cl.batches.create(input_file_id=cl.files.create(file=open(inp, "rb"), purpose="batch").id, endpoint="/v1/chat/completions", completion_window="24h")
        json.dump({"batch_id": b.id, "model": a.model}, open(bj, "w")); print(f"Submitted batch {b.id} ({len(pr):,} requests)."); return
    from openai import OpenAI
    cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"]); b = cl.batches.retrieve(json.load(open(bj))["batch_id"])
    print(f"batch {b.id}: {b.status}, done {b.request_counts.completed}/{b.request_counts.total}, failed {b.request_counts.failed}")
    if b.status != "completed": print("Not finished yet. Run this command again later."); return
    res = {}
    for line in cl.files.content(b.output_file_id).text.splitlines():
        o = json.loads(line)
        try:
            js = json.loads(o["response"]["body"]["choices"][0]["message"]["content"]); r = js.get("reading", "error")
            res[int(o["custom_id"])] = (r if r in READ else "error", str(js.get("state", "") or ""))
        except Exception: res[int(o["custom_id"])] = ("error", "")
    m = pd.read_csv(meta, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    m["reading"] = [res.get(i, ("error", ""))[0] for i in range(len(m))]; m["state"] = [res.get(i, ("error", ""))[1] for i in range(len(m))]
    m.to_csv(d / f"{c}_amb_mentions.csv", index=False, encoding="utf-8-sig")
    def agg(g):
        ok = g[g.reading != "error"]; top = ok.reading.value_counts()
        st = ok[ok.state != ""].state.value_counts()
        return pd.Series({"n_mentions": len(ok), "top_reading": top.index[0] if len(top) else "error", "share": round(top.iloc[0] / len(ok), 2) if len(top) else 0,
                          "top_state": st.index[0] if len(st) else "", "state_share": round(st.iloc[0] / len(ok), 2) if len(st) else 0})
    s = m.groupby("query_id").apply(agg).reset_index()
    lab = pd.read_csv(d / f"{c}_string_labels_v2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")[["query_id", "geocode_query", "n_references"]]
    s = lab.merge(s, on="query_id"); s.to_csv(d / f"{c}_amb_strings.csv", index=False, encoding="utf-8-sig")
    print(f"{c}: {len(m):,} mentions, {len(s):,} strings"); print(s.groupby("top_reading").n_references.agg(lambda x: x.astype(int).sum()).to_string())
if __name__ == "__main__": main()
