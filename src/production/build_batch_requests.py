"""
src/production/build_batch_requests.py   -- STAGE 2 of 3

Turns preprocessed.jsonl into OpenAI Batch API input files. ONLY speeches with
status "pending" are included -- a speech below the word minimum can never
appear in a batch file (this script re-checks and refuses if one slips in).
Long speeches are split into overlapping chunks, one request per chunk.

Usage:
    python src/production/build_batch_requests.py --run-id 20261007_101500

Output (src/production/runs/<run_id>/):
    batch_input_001.jsonl, batch_input_002.jsonl, ...   (upload these to OpenAI)
    batch_manifest.json                                  (needed by stage 3)
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone

import pipeline_core as pc
from common import api_client, config, batch_utils

tp = pc.tp


def custom_id(country, speech_id, chunk_index):
    return f"{country}__{speech_id}__c{chunk_index:03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--max-requests", type=int, default=batch_utils.MAX_REQUESTS_PER_FILE)
    ap.add_argument("--max-bytes", type=int, default=batch_utils.MAX_FILE_SIZE_BYTES)
    ap.add_argument("--max-input-tokens", type=int, default=None,
                    help="start a new batch file when the estimated input tokens of the current one would exceed "
                         "this (stay under your OpenAI batch queue limit; ~3.6 characters per token is assumed)")
    args = ap.parse_args()

    out_dir = pc.run_dir(args.run_id)
    records = pc.read_jsonl(out_dir / "preprocessed.jsonl")
    pending = [r for r in records if r["status"] == pc.STATUS_PENDING]
    if not pending:
        print("Nothing to send: no pending speeches.")
        return

    prompts = {c: api_client.load_prompt(c) for c in sorted({r["country"] for r in pending})}
    prompt_hashes = {c: hashlib.sha256(p.encode("utf-8")).hexdigest()[:12] for c, p in prompts.items()}

    files, current, current_bytes, current_tokens = [], [], 0, 0
    manifest_requests = {}
    for r in pending:
        cleaned = r["cleaned_text"]
        if not tp.has_enough_text(cleaned):                       # belt and braces
            raise RuntimeError(f"Speech {r['speech_id']} is below the word minimum but marked pending.")
        chunks = pc.chunk_speech(cleaned, r.get("segment_starts"), config.chunk_threshold_for(r["country"]))
        for i, (chunk_text, word_offset) in enumerate(chunks):
            cid = custom_id(r["country"], r["speech_id"], i)
            prompt = prompts[r["country"]] + "\n\n" + api_client.build_batch_text([(r["speech_id"], chunk_text)])
            line = {
                "custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
                "body": {
                    "model": config.OPENAI_MODEL,
                    "temperature": api_client.TEMPERATURE,
                    "seed": 42,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}],
                },
            }
            if r["country"] == "tur":     # cap runaway reasoning loops (normal max ~31K tokens; unbounded they run to 128K with empty output)
                line["body"]["max_completion_tokens"] = 40000
            encoded = json.dumps(line, ensure_ascii=False) + "\n"
            size = len(encoded.encode("utf-8"))
            est_tokens = int(len(prompt) / 3.6)
            if current and (len(current) >= args.max_requests or current_bytes + size > args.max_bytes
                            or (args.max_input_tokens and current_tokens + est_tokens > args.max_input_tokens)):
                files.append(current)
                current, current_bytes, current_tokens = [], 0, 0
            current.append(encoded)
            current_bytes += size
            current_tokens += est_tokens
            manifest_requests[cid] = {
                "speech_id": r["speech_id"], "country": r["country"], "chunk_index": i,
                "n_chunks": len(chunks), "word_offset": word_offset, "n_words": len(chunk_text.split()),
                "file": None,
            }
            manifest_requests[cid]["file"] = len(files) + 1
    if current:
        files.append(current)

    for n, lines in enumerate(files, 1):
        with open(out_dir / f"batch_input_{n:03d}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(lines)

    manifest = {
        "run_id": args.run_id, "created_at": datetime.now(timezone.utc).isoformat(),
        "model": config.OPENAI_MODEL, "prompt_hashes": prompt_hashes,
        "n_pending_speeches": len(pending), "n_requests": len(manifest_requests),
        "n_files": len(files), "requests": manifest_requests,
    }
    (out_dir / "batch_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    skipped = len(records) - len(pending)
    print(f"{len(pending)} speeches -> {len(manifest_requests)} requests in {len(files)} file(s). "
          f"{skipped} speech(es) NOT included (not_enough_words or duplicate text).")
    print(f"Upload {out_dir}/batch_input_*.jsonl to OpenAI, then run merge_batch_results.py with the output file(s).")


if __name__ == "__main__":
    main()
