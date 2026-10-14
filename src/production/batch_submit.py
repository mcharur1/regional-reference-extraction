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
same run id (so a run is never paid for twice by accident); delete batch_state.json only if you really
want to resubmit.
"""

import argparse
import json
import sys
from pathlib import Path

import pipeline_core as pc
from common import api_client

client = api_client.client


def state_path(run_id):
    return pc.run_dir(run_id) / "batch_state.json"


def load_state(run_id):
    p = state_path(run_id)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_state(run_id, state):
    state_path(run_id).write_text(json.dumps(state, indent=2), encoding="utf-8")


def cmd_submit(args):
    out_dir = pc.run_dir(args.run_id)
    if load_state(args.run_id):
        sys.exit(f"Run {args.run_id} was already submitted (see {state_path(args.run_id)}). Use status/collect.")
    files = sorted(out_dir.glob("batch_input_*.jsonl"))
    if not files:
        sys.exit(f"No batch_input_*.jsonl in {out_dir}. Run build_batch_requests.py first.")
    batches = []
    for f in files:
        with open(f, "rb") as fh:
            up = client.files.create(file=fh, purpose="batch")
        b = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions", completion_window="24h",
                                  metadata={"run_id": args.run_id, "file": f.name})
        batches.append({"input_file": f.name, "input_file_id": up.id, "batch_id": b.id, "collected_to": None})
        print(f"submitted {f.name} -> batch {b.id}")
    save_state(args.run_id, {"run_id": args.run_id, "batches": batches})


def cmd_status(args):
    state = load_state(args.run_id) or sys.exit("Not submitted yet.")
    for b in state["batches"]:
        r = client.batches.retrieve(b["batch_id"])
        c = r.request_counts
        print(f"{b['input_file']}: {r.status}  completed {c.completed}/{c.total}  failed {c.failed}")


def cmd_collect(args):
    state = load_state(args.run_id) or sys.exit("Not submitted yet.")
    out_dir = pc.run_dir(args.run_id)
    for n, b in enumerate(state["batches"], 1):
        r = client.batches.retrieve(b["batch_id"])
        if r.status != "completed":
            sys.exit(f"{b['input_file']} is '{r.status}', not completed yet.")
        out = out_dir / f"batch_output_{n:03d}.jsonl"
        out.write_bytes(client.files.content(r.output_file_id).content)
        b["collected_to"] = out.name
        print(f"saved {out}")
        if r.error_file_id:
            err = out_dir / f"batch_errors_{n:03d}.jsonl"
            err.write_bytes(client.files.content(r.error_file_id).content)
            print(f"  some requests failed -> {err}")
    save_state(args.run_id, state)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["submit", "status", "collect"])
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    {"submit": cmd_submit, "status": cmd_status, "collect": cmd_collect}[a.command](a)
