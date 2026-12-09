"""
src/production/merge_batch_results.py   -- STAGE 3 of 3

Merges the OpenAI batch output file(s) with preprocessed.jsonl into ONE final
JSON with the same structure for every country.

Per reference the model only returns category + extracted_text. Word positions
are computed here by finding the text in the speech (in order of appearance),
then mapped back to the ORIGINAL speech via kept_segments. Text that cannot be
found verbatim gets location null.

Usage:
    python src/production/merge_batch_results.py --run-id 20261007_101500 \
        --results batch_output_001.jsonl [batch_output_002.jsonl ...]

Output (src/production/runs/<run_id>/):
    final.json              list of speech records (see pipeline_core docstring)
    final_references.csv    one row per reference (for geocoding)
    final_summary.json      status counts, tokens, estimated cost
"""

import argparse
import json
from collections import Counter

import pandas as pd

import pipeline_core as pc
from common import batch_utils

tp = pc.tp
mx = pc.mx


def parse_batch_line(line):
    """Returns (custom_id, refs, usage, error). refs is None when the request failed."""
    cid = line.get("custom_id")
    if line.get("error"):
        return cid, None, None, f"batch_error: {json.dumps(line['error'], ensure_ascii=False)[:300]}"
    resp = line.get("response") or {}
    if resp.get("status_code") != 200:
        return cid, None, None, f"http_{resp.get('status_code')}"
    body = resp.get("body") or {}
    u = body.get("usage") or {}
    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    usage = {"input_tokens": u.get("prompt_tokens", 0), "cached_tokens": cached,
             "output_tokens": u.get("completion_tokens", 0)}
    try:
        content = body["choices"][0]["message"]["content"]
        data = json.loads(content)
    except Exception as e:
        return cid, None, usage, f"unparseable_response: {type(e).__name__}"
    if not isinstance(data, dict):
        return cid, None, usage, "unexpected_response_shape"
    # The prompt says "if a speech has no references, DO NOT return anything", so a
    # missing/empty "results" is a legitimate "no references" answer (same as api_client).
    results = data.get("results") or []
    if isinstance(results, dict):                      # model returned one object instead of a list
        results = [results]
    refs = (results[0].get("references") or []) if results and isinstance(results[0], dict) else []
    if not results and isinstance(data.get("references"), list):   # model dropped the {"results": [...]} wrapper
        refs = data["references"]
    refs = [r for r in refs if isinstance(r, dict)]     # drop corrupted entries (e.g. a bare string in the list)
    return cid, refs, usage, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--results", nargs="+", required=True, help="OpenAI batch output .jsonl file(s)")
    ap.add_argument("--no-repeat-fill", action="store_true",
                    help="do not add mentions of already-extracted references that the LLM dropped")
    args = ap.parse_args()

    out_dir = pc.run_dir(args.run_id)
    records = pc.read_jsonl(out_dir / "preprocessed.jsonl")
    manifest = json.loads((out_dir / "batch_manifest.json").read_text(encoding="utf-8")) \
        if (out_dir / "batch_manifest.json").exists() else {"requests": {}, "prompt_hashes": {}, "model": None}
    requests = manifest["requests"]

    # --- collect per-request results ------------------------------------
    batch = {}
    totals = Counter()
    for path in args.results:
        for line in pc.read_jsonl(path):
            cid, refs, usage, err = parse_batch_line(line)
            batch[cid] = {"refs": refs, "error": err}
            for k, v in (usage or {}).items():
                totals[k] += v

    # --- group requests by speech ---------------------------------------
    by_speech = {}
    for cid, meta in requests.items():
        by_speech.setdefault((meta["country"], meta["speech_id"]), []).append((meta["chunk_index"], cid, meta))

    final, duplicates = [], []
    for r in records:
        key = (r["country"], r["speech_id"])
        if r["status"] == pc.STATUS_DUPLICATE:             # same text as another speech: copy its references below
            duplicates.append(r)
            continue
        blocks = [{**b, "source": "preprocess"} for b in r["blocks"] if b.get("block_type") != "chair_turn"]   # chair turns are cut, never output
        llm_refs, errors = [], []

        if r["status"] == pc.STATUS_PENDING:
            words = r["cleaned_text"].split()
            seen = set()
            for chunk_index, cid, meta in sorted(by_speech.get(key, [])):
                res = batch.get(cid)
                if res is None:
                    errors.append(f"{cid}: no result in the batch output")
                    continue
                if res["error"]:
                    errors.append(f"{cid}: {res['error']}")
                    continue
                chunk_text = " ".join(words[meta["word_offset"]: meta["word_offset"] + meta["n_words"]])
                for ref in pc.locate_references(chunk_text, res["refs"]):
                    loc = ref["location"] + meta["word_offset"] if ref["location"] is not None else None
                    dedupe_key = (ref["category"], ref["extracted_text"].lower(), loc)
                    if loc is not None and dedupe_key in seen:          # same hit from an overlapping chunk
                        continue
                    seen.add(dedupe_key)
                    llm_refs.append({"category": ref["category"], "extracted_text": ref["extracted_text"],
                                     "location": loc, "source": "llm", "block_type": None,
                                     "surface_text": ref.get("surface_text")})   # OCR-broken spelling in the speech, used by repeat fill
            if str(r["country"]).lower() == "usa":                           # TEMP-USA: general never-a-reference drop list
                from common import generic_drop as _gd
                llm_refs = _gd.drop_generic(llm_refs)
                _gd.recategorize(llm_refs)
            if str(r["country"]).lower() == "aus":                           # Australia: never-a-reference drop + recategorise
                from common import aus_post as _ap
                llm_refs = _ap.recategorize_aus(_ap.drop_aus(llm_refs))
            if str(r["country"]).lower() == "tur":                           # Turkey: never-a-reference drop + titles/descriptors
                from common import tur_post as _tp
                llm_refs = _tp.clean_tur(llm_refs)
            if str(r["country"]).lower() == "che":                                             # Switzerland: bare federal institutions / chambers are never references
                from common import che_post as _cp
                llm_refs = _cp.drop_che(llm_refs)
            if str(r["country"]).lower() == "por":                           # never-a-reference drop (bare labels, parties without a place, person titles)
                from common import por_drop as _pd
                llm_refs = _pd.drop_por(llm_refs, (r.get("meta") or {}).get("date"))
            if not args.no_repeat_fill and not errors:
                llm_refs.extend(pc.fill_dropped_repeats(words, llm_refs))   # longest -> shortest, see pipeline_core
                if str(r["country"]).lower() == "aus":                         # Australia: deterministic lexicon recall pass
                    from common import aus_post as _ap
                    llm_refs.extend(_ap.aus_lexicon_pass(words, llm_refs))
                    llm_refs = _ap.context_filter(words, llm_refs)
                if str(r["country"]).lower() == "che":                                             # Switzerland: lexicon recall pass (Schweiz/Suisse, demonyms, army, federal committees)
                    from common import che_post as _cp
                    llm_refs.extend(_cp.che_lexicon_pass(words, llm_refs))
                if str(r["country"]).lower() == "tur":                         # Turkey: deterministic lexicon recall pass
                    from common import tur_post as _tp
                    llm_refs.extend(_tp.tur_lexicon_pass(words, llm_refs))
                if str(r["country"]).lower() == "usa":                         # deterministic C_1 recall pass (generic gazetteer)
                    from common import gazetteer_fill as _gf
                    llm_refs.extend(_gf.gazetteer_fill(words, llm_refs))
                    from common import body_lexicon as _bl                   # TEMP-USA: reviewed federal / non-federal body list
                    llm_refs.extend(_bl.body_lexicon_pass(words, llm_refs))
            if not by_speech.get(key):
                errors.append("speech has no requests in the batch manifest")
            if r["kept_segments"] is not None:
                mx.restore_locations(llm_refs, r["kept_segments"])       # cleaned -> original word positions

        for b in blocks:
            b.setdefault("block_type", None)
        refs = [{"category": x["category"], "extracted_text": x["extracted_text"], "location": x.get("location"),
                 "source": x["source"], "block_type": x.get("block_type")} for x in blocks + llm_refs]
        refs.sort(key=lambda x: (x["location"] is None, x["location"] or 0))
        for n, x in enumerate(refs, 1):
            x["reference_id"] = n
        refs = [{"reference_id": x["reference_id"], **{k: v for k, v in x.items() if k != "reference_id"}} for x in refs]

        if r["status"] == pc.STATUS_NOT_ENOUGH:
            status = pc.STATUS_NOT_ENOUGH
        elif errors:
            status = pc.STATUS_ERROR
        else:
            status = pc.STATUS_PROCESSED if refs else pc.STATUS_NO_REFS

        final.append({
            "speech_id": r["speech_id"], "country": r["country"], "status": status,
            "skip_detail": r["skip_detail"], "text_hash": r.get("text_hash"), "duplicate_of": None,
            "preprocess": r["preprocess"],
            "n_words_original": r["n_words_original"], "n_words_sent": r["n_words_sent"],
            "n_llm_refs": sum(1 for x in llm_refs if x.get("source", "llm") == "llm"),
            "n_repeat_fill_refs": sum(1 for x in llm_refs if x.get("source") == "repeat_fill"), "n_preprocess_blocks": len(blocks),
            "meta": r["meta"],
            "references": refs,
            "error": errors or None,
            "run": {"run_id": args.run_id, "prompt_hash": manifest["prompt_hashes"].get(r["country"]),
                    "model": manifest.get("model")},
        })

    # --- duplicates: same text under another idx -> copy the references of the speech that was extracted ---
    originals = {(f["country"], f["speech_id"]): f for f in final}
    n_dup_resolved = n_dup_pending = 0
    for r in duplicates:
        orig = originals.get((r["country"], r["duplicate_of"]))
        refs, err, status = [], None, pc.STATUS_DUPLICATE
        if orig is not None:                                   # original is in this run
            if orig["status"] == pc.STATUS_ERROR:
                status, err = pc.STATUS_ERROR, [f"original speech {orig['speech_id']} failed"]
            else:
                refs = [{**x, "source": "duplicate_of"} for x in orig["references"]]
                n_dup_resolved += 1
        else:                                                  # original was processed in an earlier run
            n_dup_pending += 1                                 # finalize_country.py copies it from the dataset
        final.append({
            "speech_id": r["speech_id"], "country": r["country"], "status": status, "skip_detail": r["skip_detail"],
            "text_hash": r.get("text_hash"), "duplicate_of": r["duplicate_of"],
            "preprocess": r["preprocess"], "n_words_original": r["n_words_original"], "n_words_sent": 0,
            "n_llm_refs": 0, "n_repeat_fill_refs": 0, "n_preprocess_blocks": 0, "meta": r["meta"],
            "references": [{**x, "reference_id": n} for n, x in enumerate(refs, 1)],
            "error": err,
            "run": {"run_id": args.run_id, "prompt_hash": None, "model": manifest.get("model")},
        })

    (out_dir / "final.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = [{"speech_id": s["speech_id"], "reference_id": x["reference_id"], "country": s["country"], "date": s["meta"]["date"],
             "category": x["category"], "extracted_text": x["extracted_text"], "location": x["location"],
             "source": x["source"], "block_type": x["block_type"]}
            for s in final for x in s["references"]]
    refs_df = pd.DataFrame(rows, columns=["speech_id", "reference_id", "country", "date", "category", "extracted_text",
                                          "location", "source", "block_type"])
    refs_df["location"] = refs_df["location"].astype("Int64")          # whole numbers, blank when unknown
    refs_df.to_csv(out_dir / "final_references.csv", index=False)

    status_counts = Counter(s["status"] for s in final)
    unlocated = sum(1 for x in rows if x["source"] == "llm" and x["location"] is None)
    summary = {"run_id": args.run_id, "n_speeches": len(final), "status_counts": dict(status_counts),
               "n_references": len(rows), "n_llm_references_without_location": unlocated,
               "tokens": dict(totals),
               "estimated_cost_usd": batch_utils.compute_cost(totals["input_tokens"], totals["cached_tokens"],
                                                              totals["output_tokens"])}
    (out_dir / "final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if duplicates:
        print(f"{len(duplicates)} duplicate-text speech(es): references copied for {n_dup_resolved}, "
              f"{n_dup_pending} will be copied from the existing dataset by finalize_country.py")
    print(f"{len(final)} speeches: {dict(status_counts)}")
    print(f"{len(rows)} references ({unlocated} LLM references not found verbatim -> location null). "
          f"Estimated cost ${summary['estimated_cost_usd']}")
    print(f"Saved: final.json, final_references.csv, final_summary.json in {out_dir}")
    if status_counts.get(pc.STATUS_ERROR):
        print("WARNING: some speeches have status 'error' -- see their 'error' field; re-run those requests.")


if __name__ == "__main__":
    main()
