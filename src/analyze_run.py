"""
src/analyze_run.py

Pulls one run's (or every run's) logs, scores, and predictions from its
dedicated Dropbox run folder and merges them into one per-speech dataset.

Usage:
    python -m src.analyze_run -- the latest
    python -m src.analyze_run --run-id 20260910_091500
    python -m src.analyze_run --all-runs
"""

import sys, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from common import config
from common.dropbox_utilities import list_files, download_file

COUNTRY_KEY = config.COUNTRY
SAMPLE_KEY = 180
RUN_PREFIX = f"{COUNTRY_KEY.lower()}_sample{SAMPLE_KEY}"
if COUNTRY_KEY.lower() == "usa": RUN_PREFIX = "usa_corrected180"  # TEMP-USA: own name for the USA gold/runs; delete this line to revert


def filestem(run_id):
    return f"{RUN_PREFIX}_{run_id}"


def _download(dropbox_path, local_name, as_csv=False):
    local_path = config.LOCAL_TEMP_FOLDER / "analysis_cache" / local_name
    local_path.parent.mkdir(parents=True, exist_ok=True)
    download_file(dropbox_path, local_path)
    return pd.read_csv(local_path) if as_csv else json.load(open(local_path, "r", encoding="utf-8"))


def list_available_run_ids(country_key):
    """Run folders live directly under temp_output/ -- list that directory
    and treat every entry as a run_id (folders, not files, at this level)."""
    entries = list_files(f"{config.DROPBOX_TEMP_OUTPUT_FOLDER}")
    return sorted(e for e in entries if not e.startswith("."))


def load_run(country_key, run_id):
    run_dir = f"{config.DROPBOX_TEMP_OUTPUT_FOLDER}/{run_id}"
    stem = filestem(run_id)

    summary = _download(f"{run_dir}/logs/{run_id}_run_summary.json", f"{run_id}_run_summary.json")
    speech_log = _download(f"{run_dir}/logs/{run_id}_speech_log.csv", f"{run_id}_speech_log.csv", as_csv=True)
    scores = _download(f"{run_dir}/{stem}_scores.json", f"{run_id}_scores.json")
    predictions = _download(f"{run_dir}/{stem}_predictions.json", f"{run_id}_predictions.json")

    df = speech_log.copy()
    df["speech_id"] = df["speech_id"].astype(str)
    by_speech = scores.get("by_speech", {})

    def sf(sid, field, default=None):
        return by_speech.get(str(sid), {}).get(field, default)

    for field, default in [("status", None), ("tp", 0), ("fp", 0), ("fn", 0),
                            ("precision", None), ("recall", None), ("f1", None)]:
        col = "score_status" if field == "status" else field
        df[col] = df["speech_id"].apply(lambda sid, f=field, d=default: sf(sid, f, d))

    df["missed_references"] = df["speech_id"].apply(lambda sid: json.dumps(sf(sid, "missed_references", [])))
    df["extra_predictions"] = df["speech_id"].apply(lambda sid: json.dumps(sf(sid, "extra_predictions", [])))
    df["predicted_references"] = df["speech_id"].apply(lambda sid: json.dumps(predictions.get(str(sid), [])))

    for key in ["run_id", "run_type", "country", "prompt_hash", "run_start_utc",
                "run_end_utc", "run_duration_seconds", "total_estimated_cost_usd",
                "avg_cost_per_speech_usd"]:
        df[key] = summary.get(key)

    df["cost_per_1k_tokens_usd"] = (
        df["estimated_cost_usd"] / ((df["input_tokens"] + df["output_tokens"]) / 1000)
    ).round(6)
    return df


def build_run_level_summary(per_speech_df):
    g = per_speech_df.groupby("run_id").agg(
        country=("country", "first"), run_start_utc=("run_start_utc", "first"),
        num_speeches=("speech_id", "count"), num_chunked=("num_chunks", lambda x: (x > 1).sum()),
        total_api_calls=("num_api_calls", "sum"), total_input_tokens=("input_tokens", "sum"),
        total_output_tokens=("output_tokens", "sum"), total_cost_usd=("estimated_cost_usd", "sum"),
        avg_precision=("precision", "mean"), avg_recall=("recall", "mean"), avg_f1=("f1", "mean"),
        total_tp=("tp", "sum"), total_fp=("fp", "sum"), total_fn=("fn", "sum"),
    ).reset_index()
    g["avg_cost_per_speech_usd"] = (g["total_cost_usd"] / g["num_speeches"]).round(6)
    return g.sort_values("run_start_utc")


def save_outputs(per_speech_df, run_summary_df, label):
    out_dir = config.LOCAL_TEMP_FOLDER.parent / "validation" / "results" / "_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_speech_df.to_csv(out_dir / f"{label}_per_speech.csv", index=False)
    run_summary_df.to_csv(out_dir / f"{label}_run_summary.csv", index=False)
    excel_path = out_dir / f"{label}_analysis.xlsx"
    with pd.ExcelWriter(excel_path) as writer:
        run_summary_df.to_excel(writer, sheet_name="Run Summary", index=False)
        per_speech_df.to_excel(writer, sheet_name="Per Speech Detail", index=False)
    print(f"\nSaved: {label}_per_speech.csv, {label}_run_summary.csv, {excel_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--all-runs", action="store_true")
    args = parser.parse_args()
    config.check_config()

    if args.all_runs:
        run_ids = list_available_run_ids(COUNTRY_KEY)
        print(f"Found {len(run_ids)} run(s) for {COUNTRY_KEY}: {run_ids}")
        dfs = []
        for rid in run_ids:
            try:
                dfs.append(load_run(COUNTRY_KEY, rid))
            except Exception as e:
                print(f"  Skipping {rid} -- {e}")
        per_speech_df = pd.concat(dfs, ignore_index=True)
        label = f"{COUNTRY_KEY.lower()}_all_runs"
    else:
        run_id = args.run_id or list_available_run_ids(COUNTRY_KEY)[-1]
        print(f"Analyzing run: {run_id}")
        per_speech_df = load_run(COUNTRY_KEY, run_id)
        label = f"{COUNTRY_KEY.lower()}_{run_id}"

    run_summary_df = build_run_level_summary(per_speech_df)
    save_outputs(per_speech_df, run_summary_df, label)
    print(f"\n{run_summary_df.to_string(index=False)}")