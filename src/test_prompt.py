"""
src/test_prompt.py

Runs the LLM against a chosen country/sample's gold-standard speeches.
run_id is generated ONCE at the very start, before anything else -- this
is what lets the gold file be snapshotted at true run start, not
after-the-fact.

Run: python -m src.test_prompt
"""

import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from datetime import datetime, timezone
from common import config, api_client, scoring
from common.dropbox_utilities import download_file, upload_file
from common.run_logger import RunLogger

COUNTRY_KEY = config.COUNTRY
SAMPLE_KEY = 180
RUN_PREFIX = f"{COUNTRY_KEY.lower()}_sample{SAMPLE_KEY}"
GOLD_FILE = f"{RUN_PREFIX}.xlsx"

COL_MAP = {
    "id": "idx", "text": "text",
    "gold_c1": "Regional References (state, city, minicipality, parishes...)",
    "gold_c2": "Institutional Refereces (schools, museums, factories...)",
    "gold_c3": "Parliamentary Procedural or Government Bodies",
}


def new_run_id():
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def filestem(run_id):
    """The shared {country}{sample}{run_id} prefix used in every filename."""
    return f"{RUN_PREFIX}_{run_id}"


# ---------------------------------------------------------------------------
# GOLD FILE -- download the LIVE master, then snapshot a frozen copy into
# this run's own folder (local + Dropbox), so the run always has a
# traceable, permanent record of exactly what gold state it used.
# ---------------------------------------------------------------------------

def load_and_snapshot_gold(run_id):
    live_local_path = config.LOCAL_TEMP_FOLDER / GOLD_FILE
    live_dropbox_path = f"{config.dropbox_country_root(COUNTRY_KEY)}/{GOLD_FILE}"
    download_file(live_dropbox_path, live_local_path)  # always fresh, overwrites local cache

    df = pd.read_excel(live_local_path)
    print(f"Loaded {len(df)} speeches for {RUN_PREFIX} (fresh from Dropbox). "
          f"Columns: {list(df.columns)}")

    # Snapshot: a frozen, run-specific copy -- never touched again after this
    run_dir = config.local_run_dir(COUNTRY_KEY, run_id)
    snapshot_path = run_dir / f"{filestem(run_id)}_gold.xlsx"
    df.to_excel(snapshot_path, index=False)

    dropbox_snapshot_path = f"{config.dropbox_run_dir(COUNTRY_KEY, run_id)}/{snapshot_path.name}"
    upload_file(snapshot_path, dropbox_snapshot_path)
    print(f"Snapshotted gold file for this run: {snapshot_path.name}")

    return df


def get_speeches(df, speech_ids=None):
    if speech_ids is not None:
        if not isinstance(speech_ids, list):
            speech_ids = [speech_ids]
        df = df[df[COL_MAP["id"]].isin(speech_ids)]
    return list(zip(df[COL_MAP["id"]], df[COL_MAP["text"]]))


# ---------------------------------------------------------------------------
# RUN THE LLM
# ---------------------------------------------------------------------------

def run_speeches(speeches, run_id, prompt_text=None, verbose=True, progress_callback=None):
    config.check_config()
    # NEW: allow an edited, unsaved prompt to override the on-disk file.
    # Old behavior (load from prompts/<country>.txt) is preserved when prompt_text is None.
    prompt = prompt_text if prompt_text is not None else api_client.load_prompt(COUNTRY_KEY)

    logger = RunLogger(COUNTRY_KEY, run_type="test", run_id=run_id)
    logger.set_prompt(prompt)

    all_results = {}
    total = len(speeches)
    for idx, (speech_id, text) in enumerate(speeches, 1):
        word_count = len(text.split())
        token = logger.start_speech(speech_id, word_count)

        if verbose:
            print(f"\n[{idx}/{total}] Speech ID: {speech_id} ({word_count} words)")

        refs, call_count, usage_list = api_client.process_speech(prompt, speech_id, text, verbose=verbose)
        all_results[str(speech_id)] = refs

        if word_count <= api_client.CHUNK_WORD_THRESHOLD:
            chunk_word_counts = [word_count]
        else:
            chunks = api_client.split_speech_into_chunks(text, max_words=api_client.CHUNK_WORD_THRESHOLD)
            chunk_word_counts = [len(c[0].split()) for c in chunks]

        logger.end_speech(token, chunk_word_counts, usage_list, len(refs))

        # NEW: let a caller (the UI) observe progress without changing return semantics.
        if progress_callback:
            progress_callback(idx, total, speech_id, refs)

        if verbose:
            for r in refs:
                print(f"  [{r.get('category')}] {r.get('extracted_text')} (word {r.get('location')})")
            if not refs:
                print("  (no references extracted)")

    logger.finalize(upload=True)
    return all_results


# ---------------------------------------------------------------------------
# SAVE -- everything into this run's dedicated local + Dropbox folder
# ---------------------------------------------------------------------------

def _save_and_upload(local_path, run_id, filename):
    dropbox_path = f"{config.dropbox_run_dir(COUNTRY_KEY, run_id)}/{filename}"
    upload_file(local_path, dropbox_path)


def save_predictions_json(results, run_id):
    run_dir = config.local_run_dir(COUNTRY_KEY, run_id)
    path = run_dir / f"{filestem(run_id)}_predictions.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved predictions: {path.name}")
    _save_and_upload(path, run_id, path.name)
    return path


def save_gold_json(run_id):
    run_dir = config.local_run_dir(COUNTRY_KEY, run_id)
    gold_excel = run_dir / f"{filestem(run_id)}_gold.xlsx"  # the snapshot, not the live master
    path = run_dir / f"{filestem(run_id)}_gold.json"
    golds = scoring.convert_excel_to_json(
        gold_excel, output_json_path=path, col_map={
            "C_1": COL_MAP["gold_c1"], "C_2": COL_MAP["gold_c2"], "C_3": COL_MAP["gold_c3"],
        }, id_col=COL_MAP["id"], text_col=COL_MAP["text"],
    )
    print(f"Saved gold: {path.name}")
    _save_and_upload(path, run_id, path.name)
    return golds, path


def save_comparison_csv(df, results, run_id):
    formatted = {}
    for speech_id, refs in results.items():
        for cat in ["C_1", "C_2", "C_3"]:
            items = [f"{r.get('extracted_text')} (loc: {r.get('location')})"
                     for r in refs if r.get("category") == cat]
            formatted.setdefault(speech_id, {})[f"Pred_{cat}"] = "; ".join(items) if items else "NONE"
        formatted[speech_id]["Raw_JSON_Pred"] = json.dumps(refs, ensure_ascii=False)

    preds_df = pd.DataFrame.from_dict(formatted, orient="index")
    preds_df.index.name = COL_MAP["id"]
    df_copy = df.copy()
    df_copy[COL_MAP["id"]] = df_copy[COL_MAP["id"]].astype(str)
    merged = df_copy.merge(preds_df, on=COL_MAP["id"], how="left")

    run_dir = config.local_run_dir(COUNTRY_KEY, run_id)
    path = run_dir / f"{filestem(run_id)}_comparison.csv"
    merged.to_csv(path, index=False)
    print(f"Saved comparison: {path.name}")
    _save_and_upload(path, run_id, path.name)


def save_score_report(preds, golds, run_id):
    report = scoring.score_all(preds, golds)
    run_dir = config.local_run_dir(COUNTRY_KEY, run_id)
    path = run_dir / f"{filestem(run_id)}_scores.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved score report: {path.name}")
    _save_and_upload(path, run_id, path.name)

    print(f"Overall: precision={report['overall']['precision']} "
          f"recall={report['overall']['recall']} f1={report['overall']['f1']} | "
          f"{report['overall']['speeches_evaluated']} evaluated, "
          f"{report['overall']['speeches_no_references']} had no references either side")
    return report


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    start_time = time.perf_counter() # Generates UTC timestamp
    run_id = new_run_id()   # generated FIRST -- everything else keys off this
    print(f"Run ID: {run_id}")

    #TARGET_IDS = 11111 # Run a single speech with id 1111
    #TARGET_IDS = None # Run all speeches in file
    TARGET_IDS = [134059,497692] ### UPDATE


    df = load_and_snapshot_gold(run_id)   # gold archived at true run start
    speeches = get_speeches(df, speech_ids=TARGET_IDS)

    if not speeches:
        print("No speeches matched TARGET_IDS.")
    else:
        results = run_speeches(speeches, run_id)
        save_predictions_json(results, run_id)
        golds, _ = save_gold_json(run_id)
        save_comparison_csv(df, results, run_id)
        save_score_report(results, golds, run_id)

    elapsed_time = time.perf_counter() - start_time
    minutes, seconds = divmod(elapsed_time, 60)
    print(f"\nExecution finished in {int(minutes)}m {seconds:.2f}s.")