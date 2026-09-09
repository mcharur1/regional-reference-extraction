"""
src/test_prompt.py

Runs the LLM against a chosen country/sample's gold-standard speeches,
scores the result, and saves everything to validation/results/ AND
Dropbox. Every run starts from a clean slate FOR THAT country+sample ONLY.

Run: python -m src.test_prompt
"""

import sys
import json
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from common import config, api_client, scoring
from common.dropbox_utilities import download_file, upload_file
from common.run_logger import RunLogger

### Configuration

COUNTRY_KEY = config.COUNTRY
SAMPLE_KEY = 180

RUN_PREFIX = f"{COUNTRY_KEY.lower()}_sample{SAMPLE_KEY}"
GOLD_FILE = f"{RUN_PREFIX}.xlsx"

COL_MAP = {
    "id": "idx",
    "text": "text",
    "gold_c1": "Regional References (state, city, minicipality, parishes...)",
    "gold_c2": "Institutional Refereces (schools, museums, factories...)",
    "gold_c3": "Parliamentary Procedural or Government Bodies",
}


### Clean previous gold file

def clean_previous_outputs():
    removed = []
    for path in config.VALIDATION_RESULTS_FOLDER.glob(f"{RUN_PREFIX}_*"):
        path.unlink()
        removed.append(path.name)
    if removed:
        print(f"Cleared {len(removed)} previous file(s) for '{RUN_PREFIX}': {removed}")


# Load gold speeches from Dropbox

def load_speeches():
    local_path = config.LOCAL_TEMP_FOLDER / GOLD_FILE
    dropbox_path = f"{config.DROPBOX_COUNTRY_FOLDER}/{GOLD_FILE}"
    download_file(dropbox_path, local_path)   # always overwrites local_path
    df = pd.read_excel(local_path)
    print(f"Loaded {len(df)} speeches for {RUN_PREFIX} (fresh from Dropbox). "
          f"Columns: {list(df.columns)}")
    return df


def get_speeches(df, speech_ids=None):
    if speech_ids is not None:
        if not isinstance(speech_ids, list):
            speech_ids = [speech_ids]
        df = df[df[COL_MAP["id"]].isin(speech_ids)]
    return list(zip(df[COL_MAP["id"]], df[COL_MAP["text"]]))


### Run the LLM

def run_speeches(speeches, verbose=True):
    config.check_config()
    prompt = api_client.load_prompt(COUNTRY_KEY)

    logger = RunLogger(COUNTRY_KEY, run_type="test")
    logger.set_prompt(prompt)

    all_results = {}

    for idx, (speech_id, text) in enumerate(speeches, 1):
        word_count = len(text.split())
        token = logger.start_speech(speech_id, word_count)

        if verbose:
            print(f"\n[{idx}/{len(speeches)}] Speech ID: {speech_id} ({word_count} words)")

        refs, call_count, usage_list = api_client.process_speech(prompt, speech_id, text, verbose=verbose)
        all_results[str(speech_id)] = refs

        if word_count <= api_client.CHUNK_WORD_THRESHOLD:
            chunk_word_counts = [word_count]
        else:
            chunks = api_client.split_speech_into_chunks(text, max_words=api_client.CHUNK_WORD_THRESHOLD)
            chunk_word_counts = [len(c[0].split()) for c in chunks]

        logger.end_speech(token, chunk_word_counts, usage_list, len(refs))

        if verbose:
            for r in refs:
                print(f"  [{r.get('category')}] {r.get('extracted_text')} (word {r.get('location')})")
            if not refs:
                print("  (no references extracted)")

    logger.finalize(upload=True)
    return all_results, logger.run_id


### Save results (locally and remote to Dropbox) by run_id

def _save_and_upload(local_path, dropbox_filename, run_id):
    dropbox_path = f"{config.DROPBOX_TEMP_OUTPUT_FOLDER}/{run_id}/{dropbox_filename}"
    upload_file(local_path, dropbox_path)
    return dropbox_path

def save_gold_excel_copy(run_id):
    path = config.VALIDATION_RESULTS_FOLDER / run_id / f"{RUN_PREFIX}_{run_id}_gold.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    src_file = config.LOCAL_TEMP_FOLDER / GOLD_FILE
    path.write_bytes(src_file.read_bytes())
    _save_and_upload(path, path.name, run_id)

def save_predictions_json(results, run_id):
    path = config.VALIDATION_RESULTS_FOLDER / run_id / f"{RUN_PREFIX}_{run_id}_predictions.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved predictions: {path.name}")
    _save_and_upload(path, path.name, run_id)
    return path


def save_gold_json(run_id):
    """Bug fix: run_id is now an actual parameter, not an undefined bare
    name. Also now uploaded to Dropbox like every other output."""
    path = config.VALIDATION_RESULTS_FOLDER / run_id / f"{RUN_PREFIX}_{run_id}_gold.json"
    golds = scoring.convert_excel_to_json(
        config.LOCAL_TEMP_FOLDER / GOLD_FILE, output_json_path=path, col_map={
            "C_1": COL_MAP["gold_c1"], "C_2": COL_MAP["gold_c2"], "C_3": COL_MAP["gold_c3"],
        }, id_col=COL_MAP["id"], text_col=COL_MAP["text"],
    )
    print(f"Saved gold: {path.name}")
    _save_and_upload(path, path.name, run_id)
    return golds, path


def save_comparison_excel(df, results, run_id):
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

    path = config.VALIDATION_RESULTS_FOLDER / run_id / f"{RUN_PREFIX}_{run_id}_comparison.xlsx"
    merged.to_excel(path, index=False)
    print(f"Saved comparison Excel: {path.name}")
    _save_and_upload(path, path.name, run_id)


def save_score_report(preds, golds, run_id):
    report = scoring.score_all(preds, golds)
    path = config.VALIDATION_RESULTS_FOLDER / run_id / f"{RUN_PREFIX}_{run_id}_scores.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved score report: {path.name}")
    _save_and_upload(path, path.name, run_id)

    print(f"Overall: precision={report['overall']['precision']} "
          f"recall={report['overall']['recall']} f1={report['overall']['f1']} | "
          f"{report['overall']['speeches_evaluated']} evaluated, "
          f"{report['overall']['speeches_no_references']} had no references either side")
    return report


#### Main

if __name__ == "__main__":
    start_time = time.perf_counter()
    #TARGET_IDS = [int,int]     # Run several speech id
    #TARGET_IDS = None          # Run all speeches
    TARGET_IDS = 134059         # Run a single speech

    # clean_previous_outputs()   # uncomment to clear this country+sample's prior local files

    df = load_speeches()
    speeches = get_speeches(df, speech_ids=TARGET_IDS)

    if not speeches:
        print("No speeches matched TARGET_IDS.")
    else:
        results, run_id = run_speeches(speeches)
        save_predictions_json(results, run_id)
        golds, _ = save_gold_json(run_id)
        save_comparison_excel(df, results, run_id)
        save_score_report(results, golds, run_id)
        save_gold_excel_copy(run_id)

    elapsed_time = time.perf_counter() - start_time
    minutes, seconds = divmod(elapsed_time, 60)
    print(f"\nExecution finished in {int(minutes)}m {seconds:.2f}s (Total: {elapsed_time:.2f} seconds).")