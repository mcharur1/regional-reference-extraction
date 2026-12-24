"""
Second opinion from a stronger OpenAI model on references we are unsure about.
Read-only: it never changes a final file, a gold or a prompt. Output is a CSV to review.

Two tasks
  echo      references whose text is NOT found in their own speech (possible prompt-example echo).
            The model reads the speech and says: mentioned (spelling/accent/suffix/translation variant)
            or not_mentioned (echo / invented).
  category  references sampled at random; the model reads the sentence around the mention and
            says C_1, C_2 or C_3 using the project definitions (compare with the pipeline's category).

Setup
  Add to .env (git-ignored):  OPENAI_API_KEY_JUDGE=sk-...   and   OPENAI_MODEL_JUDGE=<model name>
  (or pass --model). Never put the key in chat.

Inputs (on the Mac, git-ignored): src/production/runs/finals/_work/<code>.parquet (references)
and corpus_<code>.parquet (columns idx, text).

Usage (from repo root)
  python src/production/audit/llm_judge.py --country tur --task echo               # dry run
  python src/production/audit/llm_judge.py --country tur --task echo --n 300 --run # real calls
"""
import argparse, json, os, re, sys, unicodedata, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from dotenv import load_dotenv

load_dotenv()  # reads .env in the repo root (git-ignored)
WORK = "src/production/runs/finals/_work"

DEFS = ("C_1 = a claim or statement about a regional place (state, province, region, city, local area).\n"
        "C_2 = an institution that is NOT controlled by the national government and is not a party "
        "(regional or local government, university, hospital, museum, club, company, international organisation).\n"
        "C_3 = parliamentary procedure, the national government or national bodies, political parties, "
        "national government-owned bodies, or anything not tied to a regional place.")


def norm(s):
    s = unicodedata.normalize("NFKD", str(s).casefold())
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).replace("ı", "i").replace("ß", "ss")
    return re.sub(r"[^0-9a-z]+", " ", s).strip()


def found(text, speech_norm):
    k = norm(text)
    if not k:
        return False
    if f" {k} " in speech_norm:
        return True
    stem = norm(re.split(r"[’'`]", str(text))[0])
    return bool(stem) and f" {stem} " in speech_norm


def load(country):
    refs = pd.read_parquet(f"{WORK}/{country}.parquet",
                           columns=["speech_id", "reference_id", "extracted_text", "category"])
    for c in refs.columns:
        refs[c] = refs[c].astype(object)
    refs["speech_id"] = refs.speech_id.astype(str)
    cor = pd.read_parquet(f"{WORK}/corpus_{country}.parquet", columns=["idx", "text"])
    speech = dict(zip(cor.idx.astype(int).astype(str), cor.text))
    return refs, speech


def snippet(speech, text, width=350):
    low, t = speech.casefold(), str(text).casefold()
    i = low.find(t)
    if i < 0:
        i = low.find(t.split("'")[0])
    if i < 0:
        return speech[:2 * width]
    return speech[max(0, i - width): i + len(t) + width]


def build_echo(refs, speech, n, seed):
    sub = refs[refs.category.isin(["C_1", "C_2"])].drop_duplicates(["speech_id", "extracted_text"])
    sub = sub[sub.speech_id.isin(speech.keys())]
    rows = []
    for sid, g in sub.groupby("speech_id", sort=False):
        sn = f" {norm(speech[sid])} "
        for rid, t, cat in zip(g.reference_id, g.extracted_text, g.category):
            if not found(t, sn):
                rows.append((sid, rid, t, cat))
    df = pd.DataFrame(rows, columns=["speech_id", "reference_id", "extracted_text", "category"])
    print(f"not found in own speech (unique speech+text): {len(df):,}")
    df = df.sample(n=min(n, len(df)), random_state=seed)
    items = []
    for r in df.itertuples(index=False):
        sp = " ".join(speech[r.speech_id].split()[:5000])
        p = (f"A model extracted the phrase below from a parliamentary speech, but an exact search did not find it.\n"
             f"Phrase: {r.extracted_text!r}\n\nSpeech:\n{sp}\n\n"
             "Is the phrase mentioned in the speech, allowing for spelling, accents, word endings (suffixes), "
             "plural/gender forms, abbreviations or translation? Answer JSON: "
             '{"verdict":"mentioned"|"not_mentioned","evidence":"short quote from the speech or empty"}')
        items.append((r._asdict(), p))
    return items


def build_category(refs, speech, n, seed):
    sub = refs[refs.speech_id.isin(speech.keys())].sample(n=n, random_state=seed)
    items = []
    for r in sub.itertuples(index=False):
        sn = snippet(speech[r.speech_id], r.extracted_text)
        p = (f"Definitions:\n{DEFS}\n\nExcerpt from a parliamentary speech:\n{sn}\n\n"
             f"Mention: {r.extracted_text!r}\nClassify this mention as C_1, C_2 or C_3. Answer JSON: "
             '{"category":"C_1"|"C_2"|"C_3","reason":"one short sentence"}')
        items.append((r._asdict(), p))
    return items


def call(client, model, prompt, retries=4):
    for k in range(retries):
        try:
            r = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"})
            return json.loads(r.choices[0].message.content), r.usage
        except Exception as e:
            if k == retries - 1:
                return {"error": str(e)[:200]}, None
            time.sleep(2 ** k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True)
    ap.add_argument("--task", choices=["echo", "category"], required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default=os.getenv("OPENAI_MODEL_JUDGE"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--run", action="store_true", help="make the API calls (default is a dry run)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    refs, speech = load(a.country)
    items = (build_echo if a.task == "echo" else build_category)(refs, speech, a.n, a.seed)
    tok = sum(len(p) for _, p in items) / 4
    print(f"{len(items)} prompts, about {tok:,.0f} input tokens (chars/4). Model: {a.model}")
    if not a.run:
        for meta, p in items[:2]:
            print("-" * 60, "\n", p[:1500])
        print("\nDry run only. Add --run to call the API.")
        return
    if not a.model or not os.getenv("OPENAI_API_KEY_JUDGE"):
        sys.exit("Set OPENAI_API_KEY_JUDGE and OPENAI_MODEL_JUDGE (or --model).")
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"])
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda it: call(client, a.model, it[1]), items))
    rows = [{**meta, **out} for (meta, _), (out, _u) in zip(items, res)]
    out_path = a.out or f"{WORK}/judge_{a.country}_{a.task}.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    ti = sum(u.prompt_tokens for _, u in res if u)
    to = sum(u.completion_tokens for _, u in res if u)
    print(f"Saved {out_path}. Tokens used: input {ti:,}, output {to:,}")
    key = "verdict" if a.task == "echo" else "category"
    if key in df:
        print(df[key].value_counts().to_string())


if __name__ == "__main__":
    main()
