"""
src/validation/batch_validate.py

Run a validation (gold-standard) test through the OpenAI BATCH API instead of
one synchronous call per speech, and report how much prompt caching you got.

It reuses the exact same pieces as src/test_prompt.py (gold download + snapshot,
Mexico preprocessing, chunking, scoring, Dropbox upload), so the output folder
src/validation/results/<country>/<run_id>/ looks like a normal run.

Four steps (run from the project root):

  python src/validation/batch_validate.py build   [--ids 149852 389352] [--local-gold PATH] [--cache-key KEY]
  python src/validation/batch_validate.py submit  RUN_ID
  python src/validation/batch_validate.py status  RUN_ID
  python src/validation/batch_validate.py collect RUN_ID [--no-upload]

build   -> downloads the live gold from Dropbox (snapshots it), preprocesses, chunks,
           writes batch_input.jsonl + batch_state.json into the run folder.
submit  -> uploads batch_input.jsonl and creates the batch (24h window, usually far faster).
status  -> prints batch status / request counts.
collect -> downloads the output, merges chunks, saves predictions/gold/comparison/scores
           (same files as test_prompt.py) and writes cache_report.json + prints the cache summary.
"""

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "production"))

import pandas as pd

import test_prompt as tp                       # same gold/preprocess/scoring code as a normal run
import pipeline_core as pc                     # locate_references (word positions without asking the LLM)
from common import api_client, config, batch_utils
from common.run_logger import RunLogger

COUNTRY = tp.COUNTRY_KEY


def run_dir(run_id):
    return config.local_run_dir(COUNTRY, run_id)


def stem(run_id):
    return tp.filestem(run_id)


# --------------------------------------------------------------------------- build

def cmd_build(args):
    config.check_config() if not args.local_gold else None
    run_id = tp.new_run_id()
    rd = run_dir(run_id)
    print(f"Run ID: {run_id}")

    if args.local_gold:
        df = pd.read_excel(args.local_gold)
        df.to_excel(rd / f"{stem(run_id)}_gold.xlsx", index=False)   # frozen snapshot, local only
        print(f"Using LOCAL gold {args.local_gold} ({len(df)} speeches); no Dropbox download.")
    else:
        df = tp.load_and_snapshot_gold(run_id)                        # live Dropbox master + snapshot

    ids = [int(x) for x in args.ids] if args.ids else None
    speeches = tp.get_speeches(df, speech_ids=ids)
    if not speeches:
        sys.exit("No speeches matched --ids.")

    prompt = api_client.load_prompt(COUNTRY)
    (rd / f"{stem(run_id)}_prompt_used.txt").write_text(prompt, encoding="utf-8")

    state = {"run_id": run_id, "country": COUNTRY, "model": config.OPENAI_MODEL,
             "cache_key": args.cache_key, "speeches": {}, "requests": {}}
    lines = []
    for speech_id, text in speeches:
        text = text if isinstance(text, str) else ""
        pre = tp.preprocess_speech(text)
        cleaned = pre["cleaned_text"]
        sid = str(speech_id)
        rec = {"word_count": len(text.split()), "words_stripped": len(text.split()) - len(cleaned.split()),
               "blocks": pre["blocks"], "kept_segments": pre["kept_segments"],
               "segment_starts": pre.get("segment_starts"),
               "cleaned": cleaned, "skipped": not tp.has_enough_text(cleaned), "chunk_word_counts": []}
        state["speeches"][sid] = rec
        if rec["skipped"]:
            continue
        chunks = pc.chunk_speech(cleaned, pre.get("segment_starts"), api_client.CHUNK_WORD_THRESHOLD)   # one request per glued record
        for i, (chunk_text, offset) in enumerate(chunks):
            cid = f"{sid}__c{i:03d}"
            body = {
                "model": config.OPENAI_MODEL,
                "temperature": api_client.TEMPERATURE,
                "seed": 42,
                "response_format": {"type": "json_object"},
                # prompt FIRST, speech LAST: the long shared prefix is what gets cached
                "messages": [{"role": "user",
                              "content": prompt + "\n\n" + api_client.build_batch_text([(speech_id, chunk_text)])}],
            }
            if args.cache_key:
                body["prompt_cache_key"] = args.cache_key
            lines.append(json.dumps({"custom_id": cid, "method": "POST",
                                     "url": "/v1/chat/completions", "body": body}, ensure_ascii=False) + "\n")
            state["requests"][cid] = {"speech_id": sid, "chunk_index": i, "n_chunks": len(chunks),
                                      "word_offset": offset, "n_words": len(chunk_text.split()),
                                      "order": len(lines)}
            rec["chunk_word_counts"].append(len(chunk_text.split()))

    path = rd / "batch_input.jsonl"
    path.write_text("".join(lines), encoding="utf-8")
    (rd / "batch_state.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    n_skipped = sum(1 for r in state["speeches"].values() if r["skipped"])
    print(f"{len(state['speeches'])} speeches -> {len(lines)} requests ({n_skipped} skipped, too few words).")
    print(f"File size {path.stat().st_size / 1e6:.2f} MB. Next:  python src/validation/batch_validate.py submit {run_id}")


# --------------------------------------------------------------------------- submit / status

def cmd_submit(args):
    config.check_config()
    rd = run_dir(args.run_id)
    client = api_client.client
    with open(rd / "batch_input.jsonl", "rb") as f:
        up = client.files.create(file=f, purpose="batch")
    batch = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions",
                                  completion_window="24h", metadata={"run_id": args.run_id, "country": COUNTRY})
    (rd / "batch.json").write_text(json.dumps({"batch_id": batch.id, "input_file_id": up.id,
                                               "submitted_at": datetime.now(timezone.utc).isoformat()}, indent=1))
    print(f"Submitted batch {batch.id} (status: {batch.status}).")
    print(f"Check with:  python src/validation/batch_validate.py status {args.run_id}")


def _batch(rd):
    info = json.loads((rd / "batch.json").read_text())
    return api_client.client.batches.retrieve(info["batch_id"]), info


def cmd_status(args):
    b, _ = _batch(run_dir(args.run_id))
    rc = b.request_counts
    print(f"{b.id}: {b.status} | completed {rc.completed}/{rc.total}, failed {rc.failed}")
    if b.status == "completed":
        print(f"Ready:  python src/validation/batch_validate.py collect {args.run_id}")


# --------------------------------------------------------------------------- collect

def _parse_line(line):
    """-> (custom_id, refs|None, usage, finish_reason, error)"""
    cid = line.get("custom_id")
    if line.get("error"):
        return cid, None, {}, None, f"batch_error: {json.dumps(line['error'])[:200]}"
    resp = line.get("response") or {}
    if resp.get("status_code") != 200:
        return cid, None, {}, None, f"http_{resp.get('status_code')}"
    body = resp.get("body") or {}
    u = body.get("usage") or {}
    usage = {"input_tokens": u.get("prompt_tokens", 0),
             "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
             "output_tokens": u.get("completion_tokens", 0)}
    choice = (body.get("choices") or [{}])[0]
    finish = choice.get("finish_reason")
    try:
        data = json.loads(choice["message"]["content"])
        res = data.get("results") or []
        refs = (res[0].get("references") or []) if res and isinstance(res[0], dict) else []
        if not res and isinstance(data.get("references"), list):   # model dropped the {"results": [...]} wrapper
            refs = data["references"]
    except Exception as e:
        return cid, None, usage, finish, f"unparseable_response: {type(e).__name__} (finish_reason={finish})"
    return cid, refs, usage, finish, None


def cache_report(per_request, state):
    reqs = sorted(per_request.values(), key=lambda r: r["order"])
    tot_in = sum(r["input_tokens"] for r in reqs)
    tot_cached = sum(r["cached_tokens"] for r in reqs)
    tot_out = sum(r["output_tokens"] for r in reqs)
    hits = [r for r in reqs if r["cached_tokens"] > 0]
    max_cached = max((r["cached_tokens"] for r in reqs), default=0)
    first = reqs[:20]
    rest = reqs[20:]

    def share(rs):
        i = sum(r["input_tokens"] for r in rs)
        return round(sum(r["cached_tokens"] for r in rs) / i, 3) if i else None

    rep = {
        "n_requests": len(reqs),
        "input_tokens": tot_in, "cached_tokens": tot_cached, "output_tokens": tot_out,
        "cached_share_of_input": round(tot_cached / tot_in, 3) if tot_in else None,
        "requests_with_any_cache_hit": len(hits),
        "share_of_requests_with_cache_hit": round(len(hits) / len(reqs), 3) if reqs else None,
        "max_cached_tokens_in_one_request": max_cached,
        "median_input_tokens_per_request": statistics.median([r["input_tokens"] for r in reqs]) if reqs else None,
        "cached_share_first_20_requests": share(first),
        "cached_share_remaining_requests": share(rest),
        "cost_usd_actual_estimate": batch_utils.compute_cost(tot_in, tot_cached, tot_out),
        "cost_usd_if_no_cache": batch_utils.compute_cost(tot_in, 0, tot_out),
        "cost_usd_if_every_request_hit_max": batch_utils.compute_cost(
            tot_in, min(max_cached * len(reqs), tot_in), tot_out),
        "note": "cost estimates use batch_utils prices (batch 50% off, cached input 90% off); "
                "confirm the real charge on the OpenAI usage dashboard.",
        "finish_reason_counts": dict(Counter(r["finish_reason"] for r in reqs)),
    }
    return rep


def cmd_collect(args):
    run_id = args.run_id
    rd = run_dir(run_id)
    state = json.loads((rd / "batch_state.json").read_text(encoding="utf-8"))
    if args.output:
        out_path = Path(args.output)
    else:
        b, _ = _batch(rd)
        if b.status != "completed":
            sys.exit(f"Batch is '{b.status}', not completed yet.")
        out_path = rd / "batch_output.jsonl"
        out_path.write_text(api_client.client.files.content(b.output_file_id).text, encoding="utf-8")
        if b.error_file_id:
            (rd / "batch_errors.jsonl").write_text(api_client.client.files.content(b.error_file_id).text,
                                                   encoding="utf-8")
            print("Some requests errored -> batch_errors.jsonl")

    if args.no_upload:                                      # local-only collect (no Dropbox)
        tp._save_and_upload = lambda *a, **k: None

    got, per_request = {}, {}
    for raw in out_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        cid, refs, usage, finish, err = _parse_line(json.loads(raw))
        got[cid] = (refs, err)
        meta = state["requests"].get(cid, {})
        per_request[cid] = {**usage, "finish_reason": finish, "order": meta.get("order", 0)}

    prompt = (rd / f"{stem(run_id)}_prompt_used.txt").read_text(encoding="utf-8")
    logger = RunLogger(COUNTRY, run_type="batch", run_id=run_id)
    logger.set_prompt(prompt)

    results, problems = {}, []
    by_speech = defaultdict(list)
    for cid, meta in state["requests"].items():
        by_speech[meta["speech_id"]].append((meta["chunk_index"], cid, meta))

    for sid, rec in state["speeches"].items():
        tok = logger.start_speech(sid, rec["word_count"])
        llm_refs, usage_list, seen = [], [], set()
        problems_for_speech = False
        if rec["skipped"]:
            tp._SKIPPED.setdefault(run_id, {})[sid] = {
                "reason": tp.SKIP_REASON, "words_found": tp.count_words(rec["cleaned"]),
                "min_words": tp.MIN_WORDS_FOR_LLM}
        else:
            words = rec["cleaned"].split()
            for _, cid, meta in sorted(by_speech[sid]):
                refs, err = got.get(cid, (None, "no result in batch output"))
                usage_list.append({k: per_request.get(cid, {}).get(k, 0)
                                   for k in ("input_tokens", "cached_tokens", "output_tokens")})
                if err:
                    problems.append(f"{cid}: {err}")
                    problems_for_speech = True
                    continue
                chunk_text = " ".join(words[meta["word_offset"]: meta["word_offset"] + meta["n_words"]])
                for r in pc.locate_references(chunk_text, refs):
                    loc = r["location"] + meta["word_offset"] if r["location"] is not None else None
                    key = (r["category"], r["extracted_text"].lower(), loc)
                    if loc is not None and key in seen:             # same hit from overlapping chunks
                        continue
                    seen.add(key)
                    llm_refs.append({"category": r["category"], "extracted_text": r["extracted_text"],
                                     "location": loc, **({"surface_text": r["surface_text"]} if r.get("surface_text") else {})})
            if not problems_for_speech:
                llm_refs.extend(pc.fill_dropped_repeats(words, llm_refs))   # dropped repeats, longest -> shortest
            if rec["kept_segments"] is not None:
                tp.mx.restore_locations(llm_refs, rec["kept_segments"])
        allrefs = sorted(rec["blocks"] + llm_refs, key=lambda x: x.get("location") or 0)
        for n, r in enumerate(allrefs, 1):
            r["reference_id"] = n
        results[sid] = allrefs
        logger.end_speech(tok, rec["chunk_word_counts"] or [rec["word_count"]], usage_list, len(llm_refs),
                          extra={"words_stripped": rec["words_stripped"],
                                 "skipped_reason": tp.SKIP_REASON if rec["skipped"] else ""})

    if problems:
        print(f"WARNING: {len(problems)} request(s) failed or were unparseable (those chunks have NO predictions):")
        for p in problems[:15]:
            print("  ", p)

    logger.finalize(upload=not args.no_upload)
    tp.save_predictions_json(results, run_id)
    golds, _ = tp.save_gold_json(run_id)
    df = pd.read_excel(rd / f"{stem(run_id)}_gold.xlsx")
    tp.save_comparison_csv(df, results, run_id)
    report = tp.save_score_report(results, golds, run_id)

    (rd / f"{stem(run_id)}_run_meta.json").write_text(json.dumps({
        "run_id": run_id, "run_type": "batch", "country": COUNTRY,
        "created_at": datetime.now(timezone.utc).isoformat(), "num_speeches": len(results),
        "overall": report["overall"], "uploaded_to_dropbox": not args.no_upload}, indent=2))

    rep = cache_report(per_request, state)
    (rd / "cache_report.json").write_text(json.dumps(rep, indent=2))
    print("\n=== PROMPT CACHE REPORT ===")
    for k, v in rep.items():
        print(f"  {k}: {v}")


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--ids", nargs="*", help="only these speech idx values (default: all in the gold file)")
    b.add_argument("--local-gold", help="use a local gold .xlsx instead of downloading from Dropbox")
    b.add_argument("--cache-key", default=None,
                   help="optional OpenAI prompt_cache_key sent with every request (can improve cache routing)")
    for name in ("submit", "status", "collect"):
        s = sub.add_parser(name)
        s.add_argument("run_id")
        if name == "collect":
            s.add_argument("--output", help="use this local batch output .jsonl instead of downloading")
            s.add_argument("--no-upload", action="store_true", help="do not upload results to Dropbox")
    args = ap.parse_args()
    {"build": cmd_build, "submit": cmd_submit, "status": cmd_status, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    main()
