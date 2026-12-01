"""
src/production/retry_failed.py   -- run BETWEEN batch collect and merge

The batch API sometimes returns a chunk with no usable answer (reasoning loop that hit the token cap, unparseable JSON,
a request error, or a request missing from the output).  merge_batch_results.py marks such a speech "error".  This script
re-asks ONLY those chunks with direct (non-batch) calls and writes the answers in the batch-output format, so the merge
picks them up.  Turkey: each failed chunk is re-asked as two halves (a different input than the one that looped).
Other countries: the whole chunk once with another seed, then as two halves.

Usage (from the repo root):
    python src/production/retry_failed.py --run-id 20261007_101500 --results batch_output_001.jsonl [batch_output_002.jsonl ...]
    python src/production/merge_batch_results.py --run-id 20261007_101500 \
        --results batch_output_001.jsonl [...] src/production/runs/20261007_101500/retry_results.jsonl     # retry file LAST

Output: src/production/runs/<run_id>/retry_results.jsonl and retry_report.json (what was retried, what still failed).
Chunks that still fail stay "error" in the merge; re-run this script on them or look at retry_report.json.
"""

import argparse
import json
import time

import pipeline_core as pc
from common import api_client, config
import merge_batch_results as mb

tp = pc.tp
RETRY_OUT_TOKENS = 40000


def split_halves(text):
    """Two halves at the sentence end nearest the middle (middle word if none).  Returns [(half_text, word_offset)]."""
    words = text.split()
    mid = len(words) // 2
    best = None
    for d in range(0, max(1, len(words) // 4)):
        for j in (mid + d, mid - d):
            if 0 < j < len(words) and words[j - 1].endswith((".", "!", "?")):
                best = j
                break
        if best:
            break
    best = best or mid
    return [(" ".join(words[:best]), 0), (" ".join(words[best:]), best)]


def ask(prompt, speech_id, text, country, seed, client=None, tries=3):
    """One direct call.  Returns refs (list, possibly empty) or None if it failed."""
    client = client or api_client.client
    body = {"model": config.OPENAI_MODEL, "temperature": api_client.TEMPERATURE, "seed": seed,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt + "\n\n" + api_client.build_batch_text([(speech_id, text)])}]}
    if country == "tur":
        body["max_completion_tokens"] = RETRY_OUT_TOKENS
    for k in range(tries):
        try:
            resp = client.chat.completions.create(**body)
            line = {"custom_id": "retry", "response": {"status_code": 200, "body": resp.model_dump()}}
            _, refs, usage, err = mb.parse_batch_line(line)
            return (None if err else refs), usage
        except Exception:
            time.sleep(2 * (k + 1))
    return None, None


def retry_chunk(prompt, speech_id, text, country, client=None):
    """Returns (refs, usage, how) or (None, None, None)."""
    usage_total = {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0}

    def add(u):
        for k, v in (u or {}).items():
            usage_total[k] = usage_total.get(k, 0) + v

    if country != "tur":
        refs, u = ask(prompt, speech_id, text, country, 43, client)
        add(u)
        if refs is not None:
            return refs, usage_total, "whole"
    if len(text.split()) < 20:
        return None, None, None
    out = []
    for half, _ in split_halves(text):
        if not half.strip():
            continue
        refs, u = ask(prompt, speech_id, half, country, 42, client)
        add(u)
        if refs is None:
            return None, None, None
        out.extend(refs)                       # the merge finds each ref's position by its text, so halves just concatenate
    return out, usage_total, "halves"


def main(argv=None, client=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--results", nargs="+", required=True, help="the OpenAI batch output .jsonl file(s) already collected")
    args = ap.parse_args(argv)

    out_dir = pc.run_dir(args.run_id)
    records = {(r["country"], r["speech_id"]): r for r in pc.read_jsonl(out_dir / "preprocessed.jsonl")}
    manifest = json.loads((out_dir / "batch_manifest.json").read_text(encoding="utf-8"))

    got = {}
    for path in args.results:
        for line in pc.read_jsonl(path):
            cid, refs, usage, err = mb.parse_batch_line(line)
            got[cid] = err
    failed = [cid for cid in manifest["requests"] if cid not in got or got[cid]]
    print(f"{len(failed)} of {len(manifest['requests'])} chunk(s) have no usable result.")

    prompts = {}
    lines, report = [], {"retried": len(failed), "recovered": 0, "still_failed": []}
    for cid in failed:
        meta = manifest["requests"][cid]
        rec = records[(meta["country"], meta["speech_id"])]
        words = rec["cleaned_text"].split()
        text = " ".join(words[meta["word_offset"]: meta["word_offset"] + meta["n_words"]])
        prompt = prompts.setdefault(meta["country"], api_client.load_prompt(meta["country"]))
        refs, usage, how = retry_chunk(prompt, meta["speech_id"], text, meta["country"], client)
        if refs is None:
            report["still_failed"].append({"custom_id": cid, "reason": got.get(cid, "missing")})
            print(f"  STILL FAILED {cid}")
            continue
        content = json.dumps({"results": [{"speech_id": meta["speech_id"], "references": refs}]}, ensure_ascii=False)
        lines.append({"custom_id": cid, "response": {"status_code": 200, "body": {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": usage["input_tokens"], "completion_tokens": usage["output_tokens"],
                      "prompt_tokens_details": {"cached_tokens": usage["cached_tokens"]}}}}})
        report["recovered"] += 1
        print(f"  recovered {cid} ({how}, {len(refs)} ref(s))")

    with open(out_dir / "retry_results.jsonl", "w", encoding="utf-8") as f:
        for l in lines:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    (out_dir / "retry_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"recovered {report['recovered']}, still failed {len(report['still_failed'])} -> {out_dir / 'retry_results.jsonl'}")
    return report


if __name__ == "__main__":
    main()
