"""
src/production/batch_submit.py   -- between STAGE 2 and STAGE 3

Sends the batch_input_NNN.jsonl files of a production run to the OpenAI Batch API,
checks their progress, and downloads the output files that merge_batch_results.py needs.

Usage (from the repo root):
    python src/production/batch_submit.py submit  --run-id mex_baseline_1000
    python src/production/batch_submit.py status  --run-id mex_baseline_1000
    python src/production/batch_submit.py collect --run-id mex_baseline_1000
    python src/production/merge_batch_results.py --run-id mex_baseline_1000 \
        --results src/production/runs/mex_baseline_1000/batch_output_001.jsonl

State is kept in src/production/runs/<run_id>/batch_state.json. `submit` refuses to run twice for the
same file (so a run is never paid for twice by accident); delete batch_state.json only if you really
want to resubmit. `submit` sends ONE file at a time (stay under the OpenAI queue limit); repeat it after each
file completes, or use --all.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import openai

import pipeline_core as pc
from common import api_client

client = api_client.client.with_options(timeout=900.0)       # 15 min per call: batch input files are large


def state_path(run_id):
    return pc.run_dir(run_id) / "batch_state.json"


def load_state(run_id):
    p = state_path(run_id)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_state(run_id, state):
    state_path(run_id).write_text(json.dumps(state, indent=2), encoding="utf-8")


RETRY_ERRORS = (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)


def upload_file(path, tries=6):
    """Uploads one batch input file. A dropped connection during a large upload is retried (nothing is billed
    for an upload); the file id is only used once the upload fully succeeded."""
    for i in range(tries):
        try:
            with open(path, "rb") as fh:
                return client.with_options(max_retries=0).files.create(file=fh, purpose="batch")
        except RETRY_ERRORS as e:
            wait = min(90, 5 * 2 ** i)
            print(f"  upload of {path.name} failed ({type(e).__name__}); retry {i + 1}/{tries - 1} in {wait}s")
            if i == tries - 1:
                raise
            time.sleep(wait)


def create_batch(run_id, file_name, file_id, tries=4):
    """Creates the batch. If the connection drops we do NOT blindly create again: the first call may have
    succeeded, so we look for a batch already created for this run + file first (never pay twice)."""
    for i in range(tries):
        try:
            return client.with_options(max_retries=0).batches.create(input_file_id=file_id, endpoint="/v1/chat/completions",
                                         completion_window="24h", metadata={"run_id": run_id, "file": file_name})
        except RETRY_ERRORS as e:
            print(f"  creating the batch failed ({type(e).__name__}); checking whether it was created anyway ...")
            time.sleep(5)
            try:
                for b in client.batches.list(limit=30):
                    md = b.metadata or {}
                    if md.get("run_id") == run_id and md.get("file") == file_name:
                        print(f"  found the batch {b.id} that was created before the error")
                        return b
            except RETRY_ERRORS:
                pass
            if i == tries - 1:
                raise
            time.sleep(min(60, 5 * 2 ** i))


ACTIVE = ("validating", "in_progress", "finalizing", "cancelling")


def cmd_submit(args):
    """Submits the NEXT batch_input file. By default only one file is in the OpenAI queue at a time (so the
    organisation's queued-token limit is never exceeded); run `submit` again once the previous one has completed.
    --all sends every remaining file at once."""
    out_dir = pc.run_dir(args.run_id)
    files = sorted(out_dir.glob("batch_input_*.jsonl"))
    if not files:
        sys.exit(f"No batch_input_*.jsonl in {out_dir}. Run build_batch_requests.py first.")
    state = load_state(args.run_id) or {"run_id": args.run_id, "batches": []}
    done = {b["input_file"] for b in state["batches"]}
    todo = [f for f in files if f.name not in done]
    if not todo:
        sys.exit(f"Run {args.run_id}: all {len(files)} file(s) already submitted. Use status/collect.")
    if not args.all:
        for b in state["batches"]:
            st = client.batches.retrieve(b["batch_id"]).status
            if st in ACTIVE:
                sys.exit(f"{b['input_file']} is still '{st}'. Wait until it completes, then run submit again "
                         f"({len(todo)} file(s) left).")
            if st != "completed":
                sys.exit(f"{b['input_file']} ended as '{st}'. Check status; it must be fixed before sending more.")
        todo = todo[:1]
    for f in todo:
        print(f"uploading {f.name} ({f.stat().st_size / 1e6:.0f} MB) ...")
        up = upload_file(f)
        b = create_batch(args.run_id, f.name, up.id)
        state["batches"].append({"input_file": f.name, "input_file_id": up.id, "batch_id": b.id, "collected_to": None})
        save_state(args.run_id, state)                      # saved after EVERY file: never paid for twice
        print(f"submitted {f.name} -> batch {b.id}")
    left = len(files) - len(state["batches"])
    if left:
        print(f"{left} file(s) still to submit: run `submit` again after this one completes.")


def cmd_status(args):
    state = load_state(args.run_id) or sys.exit("Not submitted yet.")
    for b in state["batches"]:
        r = client.batches.retrieve(b["batch_id"])
        c = r.request_counts
        print(f"{b['input_file']}: {r.status}  completed {c.completed}/{c.total}  failed {c.failed}")


def cmd_collect(args):
    """Downloads every COMPLETED batch of the run (batch_output_NNN.jsonl, NNN = the input file number).
    Batches still running are skipped and reported; run collect again later. Merge only when all are collected."""
    state = load_state(args.run_id) or sys.exit("Not submitted yet.")
    out_dir = pc.run_dir(args.run_id)
    n_files = len(list(out_dir.glob("batch_input_*.jsonl")))
    waiting, got = [], 0
    for b in state["batches"]:
        if b.get("collected_to") and (out_dir / b["collected_to"]).exists():
            continue                                   # already downloaded
        r = client.batches.retrieve(b["batch_id"])
        if r.status != "completed":
            waiting.append(f"{b['input_file']} ('{r.status}', {r.request_counts.completed}/{r.request_counts.total})")
            continue
        n = int(b["input_file"].split("_")[-1].split(".")[0])      # batch_input_003 -> batch_output_003
        out = out_dir / f"batch_output_{n:03d}.jsonl"
        out.write_bytes(client.files.content(r.output_file_id).content)
        b["collected_to"] = out.name
        got += 1
        print(f"saved {out}")
        if r.error_file_id:
            err = out_dir / f"batch_errors_{n:03d}.jsonl"
            err.write_bytes(client.files.content(r.error_file_id).content)
            print(f"  some requests failed -> {err}")
        save_state(args.run_id, state)
    left = n_files - len(state["batches"])
    print(f"\n{got} batch output file(s) saved.")
    if left:
        print(f"NOT SUBMITTED yet: {left} file(s) - run `submit` for them.")
    if waiting:
        print("NOT FINISHED yet: " + "; ".join(waiting) + " - run `collect` again later.")
    if left or waiting:
        print("Do NOT merge until every batch is collected.")
    else:
        outs = " ".join(f"src/production/runs/{args.run_id}/batch_output_{k:03d}.jsonl" for k in range(1, n_files + 1))
        print("All collected. Merge with:\n  python src/production/merge_batch_results.py --run-id "
              f"{args.run_id} --results {outs}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["submit", "status", "collect"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--all", action="store_true", help="submit: send every remaining file now (default: one at a time)")
    a = ap.parse_args()
    {"submit": cmd_submit, "status": cmd_status, "collect": cmd_collect}[a.command](a)
