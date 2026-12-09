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
    _dates = {}
    if "date" in df.columns and "idx" in df.columns:
        _dates = dict(zip(df["idx"].astype(str), df["date"].astype(str)))
    lines = []
    for speech_id, text in speeches:
        text = text if isinstance(text, str) else ""
        pre = tp.preprocess_speech(text)
        cleaned = pre["cleaned_text"]
        sid = str(speech_id)
        rec = {"word_count": len(text.split()), "words_stripped": len(text.split()) - len(cleaned.split()),
               "blocks": pre["blocks"], "kept_segments": pre["kept_segments"],
               "segment_starts": pre.get("segment_starts"),
               "cleaned": cleaned, "skipped": not tp.has_enough_text(cleaned), "chunk_word_counts": [],
               "date": _dates.get(sid)}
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
            if COUNTRY == "tur":   # a reasoning loop otherwise runs to 128K tokens with empty output (normal max ~31K, p99 ~20K)
                body["max_completion_tokens"] = MAX_OUT_TOKENS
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

def cmd_split(args):
    """Split batch_input.jsonl into several files of at most --max-input-tokens estimated input tokens each
    (OpenAI limits how many tokens may be queued at once). Then use submit / status / collect as usual."""
    rd = run_dir(args.run_id)
    lines = (rd / "batch_input.jsonl").read_text(encoding="utf-8").splitlines()
    parts, cur, cur_tok = [], [], 0
    for ln in lines:
        t = len(ln) / 3.6
        if cur and cur_tok + t > args.max_input_tokens:
            parts.append(cur); cur, cur_tok = [], 0
        cur.append(ln); cur_tok += t
    if cur:
        parts.append(cur)
    info = {"parts": []}
    for i, chunk in enumerate(parts, 1):
        name = f"batch_input_part{i:03d}.jsonl"
        (rd / name).write_text("\n".join(chunk) + "\n", encoding="utf-8")
        info["parts"].append({"file": name, "requests": len(chunk), "batch_id": None, "input_file_id": None})
    (rd / "batch.json").write_text(json.dumps(info, indent=1))
    print(f"Split {len(lines)} requests into {len(parts)} files: " + ", ".join(str(p['requests']) for p in info['parts']))
    print(f"Submit them one at a time:  python src/validation/batch_validate.py submit {args.run_id}   (repeat after each part completes, or add --all)")


def _submit_file(client, rd, fname, run_id):
    with open(rd / fname, "rb") as f:
        up = client.files.create(file=f, purpose="batch")
    batch = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions",
                                  completion_window="24h", metadata={"run_id": run_id, "country": COUNTRY})
    return batch, up


def cmd_submit(args):
    config.check_config()
    rd = run_dir(args.run_id)
    client = api_client.client
    bj = rd / "batch.json"
    info = json.loads(bj.read_text()) if bj.exists() else {}
    if "parts" in info:                                           # split run: one part at a time (or --all)
        for i, part in enumerate(info["parts"]):
            if part["batch_id"]:
                continue
            if not args.all:
                prev = [p for p in info["parts"][:i] if p["batch_id"]]
                for p in prev:
                    st = client.batches.retrieve(p["batch_id"]).status
                    if st not in ("completed",):
                        sys.exit(f"Part {p['file']} is still '{st}'. Wait for it to complete, then submit again (or use --all).")
            batch, up = _submit_file(client, rd, part["file"], args.run_id)
            part.update({"batch_id": batch.id, "input_file_id": up.id, "submitted_at": datetime.now(timezone.utc).isoformat()})
            bj.write_text(json.dumps(info, indent=1))
            print(f"Submitted {part['file']} -> batch {batch.id} (status: {batch.status}).")
            if not args.all:
                break
        else:
            print("All parts already submitted.")
        left = sum(1 for p in info["parts"] if not p["batch_id"])
        print(f"{left} part(s) still to submit." if left else "Done submitting. Check:  status " + args.run_id)
        return
    if info.get("batch_id"):
        sys.exit("This run was already submitted (batch.json exists).")
    batch, up = _submit_file(client, rd, "batch_input.jsonl", args.run_id)
    bj.write_text(json.dumps({"batch_id": batch.id, "input_file_id": up.id,
                              "submitted_at": datetime.now(timezone.utc).isoformat()}, indent=1))
    print(f"Submitted batch {batch.id} (status: {batch.status}).")
    print(f"Check with:  python src/validation/batch_validate.py status {args.run_id}")


def _batch(rd):
    info = json.loads((rd / "batch.json").read_text())
    return api_client.client.batches.retrieve(info["batch_id"]), info


def cmd_status(args):
    rd = run_dir(args.run_id)
    info = json.loads((rd / "batch.json").read_text())
    if "parts" in info:
        done = 0
        for p in info["parts"]:
            if not p["batch_id"]:
                print(f"{p['file']}: NOT SUBMITTED YET ({p['requests']} requests)"); continue
            b = api_client.client.batches.retrieve(p["batch_id"]); rc = b.request_counts
            done += b.status == "completed"
            print(f"{p['file']} {b.id}: {b.status} | completed {rc.completed}/{rc.total}, failed {rc.failed}")
        if done == len(info["parts"]):
            print(f"All parts completed. Ready:  python src/validation/batch_validate.py collect {args.run_id}")
        return
    b, _ = _batch(rd)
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
        if isinstance(res, dict):                                 # one object instead of a list (production parser handles this too)
            res = [res]
        refs = (res[0].get("references") or []) if res and isinstance(res[0], dict) else []
        if not res and isinstance(data.get("references"), list):   # model dropped the {"results": [...]} wrapper
            refs = data["references"]
        if "results" not in data and not isinstance(data.get("references"), list):
            if "error" in data:                                   # {"error": "..."}: a real failure
                return cid, None, usage, finish, f"no_results_key (finish_reason={finish})"
            refs = []                                             # "{}": the prompt says to return nothing when a speech has no references (production parser does the same)
    except Exception as e:
        return cid, None, usage, finish, f"unparseable_response: {type(e).__name__} (finish_reason={finish})"
    return cid, refs, usage, finish, None


def _historic_chunk(cid, n_words, run_id, _cache={}):
    """Most recent OLDER run in results/<country>/ that has a good output for this same chunk (same id, same size)."""
    base = run_dir(run_id).parent
    for d in sorted((x for x in base.iterdir() if x.is_dir() and x.name < run_id), reverse=True):
        bo, bs = d / "batch_output.jsonl", d / "batch_state.json"
        if not (bo.exists() and bs.exists()):
            continue
        if d.name not in _cache:
            st = json.loads(bs.read_text(encoding="utf-8")).get("requests", {})
            lines = {}
            for raw in bo.read_text(encoding="utf-8").splitlines():
                if raw.strip():
                    j = json.loads(raw); lines[j.get("custom_id")] = j
            _cache[d.name] = (st, lines)
        st, lines = _cache[d.name]
        if cid in lines and cid in st and st[cid].get("n_words") == n_words:
            c, refs, usage, finish, err = _parse_line(lines[cid])
            if not err:
                return d.name, refs
    return None, None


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


MAX_OUT_TOKENS = 40000
RETRY_OUT_TOKENS = 40000

def _split_halves(text):
    """Split a chunk's words in two at the sentence end nearest the middle (falls back to the middle word)."""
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

def _retry_halves(prompt, speech_id, chunk_text):
    """Failed chunk -> ONE direct (non-batch) call per half. Returns [(refs, half_offset, half_text)] or None if a half also fails."""
    out = []
    for half_text, off in _split_halves(chunk_text):
        if not half_text.strip():
            continue
        body = {"model": config.OPENAI_MODEL, "temperature": api_client.TEMPERATURE, "seed": 42,
                "response_format": {"type": "json_object"}, "max_completion_tokens": RETRY_OUT_TOKENS,
                "messages": [{"role": "user", "content": prompt + "\n\n" + api_client.build_batch_text([(speech_id, half_text)])}]}
        try:
            resp = api_client.client.chat.completions.create(**body)
            line = {"custom_id": "retry", "response": {"status_code": 200, "body": resp.model_dump()}}
            _, refs, _, finish, err = _parse_line(line)
        except Exception as e:
            return None
        if err:
            return None
        out.append((refs, off, half_text))
    return out

def cmd_collect(args):
    run_id = args.run_id
    rd = run_dir(run_id)
    state = json.loads((rd / "batch_state.json").read_text(encoding="utf-8"))
    if args.output:
        out_path = Path(args.output)
    else:
        info = json.loads((rd / "batch.json").read_text())
        out_path = rd / "batch_output.jsonl"
        if "parts" in info:                                       # split run: join the outputs of every part
            texts, errs = [], []
            for p in info["parts"]:
                if not p["batch_id"]:
                    sys.exit(f"{p['file']} was never submitted.")
                b = api_client.client.batches.retrieve(p["batch_id"])
                if b.status != "completed":
                    sys.exit(f"{p['file']} is '{b.status}', not completed yet.")
                texts.append(api_client.client.files.content(b.output_file_id).text.rstrip("\n"))
                if b.error_file_id:
                    errs.append(api_client.client.files.content(b.error_file_id).text.rstrip("\n"))
            out_path.write_text("\n".join(texts) + "\n", encoding="utf-8")
            if errs:
                (rd / "batch_errors.jsonl").write_text("\n".join(errs) + "\n", encoding="utf-8")
                print("Some requests errored -> batch_errors.jsonl")
        else:
            b, _ = _batch(rd)
            if b.status != "completed":
                sys.exit(f"Batch is '{b.status}', not completed yet.")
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

    for cid, meta in state["requests"].items():             # failed/empty chunk -> reuse the most recent good historic output
        refs, err = got.get(cid, (None, "no result in batch output"))
        if err:
            src, hrefs = _historic_chunk(cid, meta.get("n_words"), run_id)
            if src:
                got[cid] = (hrefs, None)
                print(f"FALLBACK {cid}: {err} -> used output from run {src}")

    prompt = (rd / f"{stem(run_id)}_prompt_used.txt").read_text(encoding="utf-8")
    logger = RunLogger(COUNTRY, run_type="batch", run_id=run_id)
    logger.set_prompt(prompt)

    results, problems = {}, []
    n_retried = [0]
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
                chunk_text = " ".join(words[meta["word_offset"]: meta["word_offset"] + meta["n_words"]])
                parts = [(refs, 0, chunk_text)]
                if err and COUNTRY == "tur" and not getattr(args, 'no_retry', False):       # failed chunk: retry once as two halves, direct calls
                    parts = _retry_halves(prompt, sid, chunk_text)
                    if parts:
                        n_retried[0] += 1
                        print(f"RETRY {cid}: {err} -> recovered with two half-chunks")
                        err = None
                if err or not parts:
                    problems.append(f"{cid}: {err or 'retry failed'}")
                    problems_for_speech = True
                    continue
                located = []
                for prefs, hoff, htext in parts:
                    for r in pc.locate_references(htext, prefs):
                        if r["location"] is not None:
                            r = {**r, "location": r["location"] + hoff}
                        located.append(r)
                for r in located:
                    loc = r["location"] + meta["word_offset"] if r["location"] is not None else None
                    key = (r["category"], r["extracted_text"].lower(), loc)
                    if loc is not None and key in seen:             # same hit from overlapping chunks
                        continue
                    seen.add(key)
                    llm_refs.append({"category": r["category"], "extracted_text": r["extracted_text"],
                                     "location": loc, **({"surface_text": r["surface_text"]} if r.get("surface_text") else {})})
            if COUNTRY == "usa":                                             # TEMP-USA: general never-a-reference drop list
                from common import generic_drop as _gd
                llm_refs = _gd.drop_generic(llm_refs)
                _gd.recategorize(llm_refs)
            if COUNTRY == "aus":                                             # Australia: never-a-reference drop + recategorise (before repeat fill)
                from common import aus_post as _ap
                llm_refs = _ap.recategorize_aus(_ap.drop_aus(llm_refs))
            if COUNTRY == "tur":                                             # Turkey: never-a-reference drop + titles/descriptors (before repeat fill)
                from common import tur_post as _tp
                llm_refs = _tp.recategorize_tur(_tp.drop_tur(llm_refs))
            if COUNTRY == "che":                                             # Switzerland: bare federal institutions / chambers are never references
                from common import che_post as _cp
                llm_refs = _cp.drop_che(llm_refs)
            if COUNTRY == "por":                                             # never-a-reference drop (bare labels, parties without a place, person titles)
                from common import por_drop as _pd
                llm_refs = _pd.drop_por(llm_refs, rec.get("date"))
            if not problems_for_speech:
                llm_refs.extend(pc.fill_dropped_repeats(words, llm_refs))   # dropped repeats, longest -> shortest
                if COUNTRY == "aus":                                         # Australia: deterministic lexicon recall pass
                    from common import aus_post as _ap
                    llm_refs.extend(_ap.aus_lexicon_pass(words, llm_refs))
                if COUNTRY == "usa":                                         # TEMP-USA: deterministic C_1 recall pass (generic gazetteer)
                    from common import gazetteer_fill as _gf
                    llm_refs.extend(_gf.gazetteer_fill(words, llm_refs))
                    from common import body_lexicon as _bl                   # TEMP-USA: reviewed federal / non-federal body list
                    llm_refs.extend(_bl.body_lexicon_pass(words, llm_refs))
            if COUNTRY == "che":                                             # Switzerland: lexicon recall pass (Schweiz/Suisse, demonyms, army, federal committees)
                from common import che_post as _cp
                llm_refs.extend(_cp.che_lexicon_pass(words, llm_refs))
            if COUNTRY == "tur":                                             # Turkey: lexicon recall pass (Turkiye, Turk, AB, TBMM, ministries...), also when a chunk failed
                from common import tur_post as _tp
                llm_refs.extend(_tp.tur_lexicon_pass(words, llm_refs))
            if rec["kept_segments"] is not None:
                tp.mx.restore_locations(llm_refs, rec["kept_segments"])
        allrefs = sorted(rec["blocks"] + llm_refs, key=lambda x: x.get("location") or 0)
        for n, r in enumerate(allrefs, 1):
            r["reference_id"] = n
        results[sid] = allrefs
        logger.end_speech(tok, rec["chunk_word_counts"] or [rec["word_count"]], usage_list, len(llm_refs),
                          extra={"words_stripped": rec["words_stripped"],
                                 "skipped_reason": tp.SKIP_REASON if rec["skipped"] else ""})

    if n_retried[0]:
        print(f"{n_retried[0]} failed chunk(s) recovered by the half-chunk retry.")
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
    sp = sub.add_parser("split")
    sp.add_argument("run_id")
    sp.add_argument("--max-input-tokens", type=int, default=2_000_000,
                    help="estimated input tokens per batch file (stay under your OpenAI enqueued-token limit)")
    for name in ("submit", "status", "collect"):
        s = sub.add_parser(name)
        s.add_argument("run_id")
        if name == "submit":
            s.add_argument("--all", action="store_true", help="submit every remaining part now")
        if name == "collect":
            s.add_argument("--output", help="use this local batch output .jsonl instead of downloading")
            s.add_argument("--no-upload", action="store_true", help="do not upload results to Dropbox")
            s.add_argument("--no-retry", action="store_true", help="Turkey: do not retry failed chunks as half-chunks")
    args = ap.parse_args()
    {"build": cmd_build, "split": cmd_split, "submit": cmd_submit, "status": cmd_status, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    main()
