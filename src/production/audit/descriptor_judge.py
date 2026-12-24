"""Judge the strict descriptor-merge candidates (e.g. 'City of Chicago' vs 'chicago') with string-only prompts. Finals are never modified.
  python src/production/audit/descriptor_judge.py prompts                  # dry run (all countries in _work/descriptor_candidates.csv)
  python src/production/audit/descriptor_judge.py prompts --batch submit
  python src/production/audit/descriptor_judge.py collect                  # -> _work/descriptor_merges.csv (verdict same_place only) and descriptor_verdicts.csv
Needs OPENAI_API_KEY_JUDGE and OPENAI_MODEL_JUDGE in .env."""
import argparse, json, os
import pandas as pd
from dotenv import load_dotenv
load_dotenv()
W = "src/production/runs/finals/_work"
NAME = dict(aus='Australia', can='Canada', che='Switzerland', esp='Spain', mex='Mexico', por='Portugal', tur='Turkey', usa='the United States')

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prompts", "collect"]); ap.add_argument("--model", default=os.getenv("OPENAI_MODEL_JUDGE"))
    ap.add_argument("--batch", choices=["submit"]); a = ap.parse_args()
    cd = pd.read_csv(f"{W}/descriptor_candidates.csv", keep_default_na=False)
    meta, bj = f"{W}/descriptor_meta.csv", f"{W}/descriptor_batch.json"
    if a.cmd == "prompts":
        pr = [f"Country of the speech: {NAME[r.country]}. Two search strings: A = {r.geocode_query!r} and B = {r.core!r} (B is A without its descriptor word). "
              "Both will be sent to a geocoder to find the state, province or canton. Does A name the same place as B, so that the geocoding answer for B is also correct for A? "
              "same_place = A is B with a descriptor (city of, state of, county, canton, commune ...) naming the same place or the same state; "
              "different_place = A names a different place or a different kind of area (a county vs a same-named city in another state, a region, an area); "
              "not_a_place = A is an institution, organisation, event or something else. "
              'Answer JSON: {"verdict":"same_place"|"different_place"|"not_a_place"}' for r in cd.itertuples()]
        print(f"{len(pr):,} prompts, ~{sum(len(p) for p in pr)/4:,.0f} input tokens, model {a.model}")
        if a.batch != "submit": print("Dry run. Add --batch submit to send."); return
        from openai import OpenAI
        cl = OpenAI(api_key=os.environ["OPENAI_API_KEY_JUDGE"]); inp = f"{W}/descriptor_batch_input.jsonl"
        with open(inp, "w", encoding="utf-8") as f:
            for i, p in enumerate(pr):
                f.write(json.dumps({"custom_id": str(i), "method": "POST", "url": "/v1/chat/completions",
                                    "body": {"model": a.model, "messages": [{"role": "user", "content": p}], "response_format": {"type": "json_object"}}}) + "\n")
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
    cd["verdict"] = [res.get(i, "error") for i in range(len(cd))]
    cd.to_csv(f"{W}/descriptor_verdicts.csv", index=False)
    cd[cd.verdict == "same_place"][["country", "key", "core"]].to_csv(f"{W}/descriptor_merges.csv", index=False)
    print(cd.groupby(["country", "verdict"]).size().unstack(fill_value=0).to_string())
    print(cd[cd.verdict != "same_place"].sample(min(25, (cd.verdict != "same_place").sum()), random_state=1)[["country", "geocode_query", "core", "verdict"]].to_string(index=False))

if __name__ == "__main__": main()
