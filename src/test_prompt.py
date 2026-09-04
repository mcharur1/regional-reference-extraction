"""
src/test_prompt.py

Runs the LLM against a chosen country/sample's gold-standard speeches,
scores the result, and saves everything to validation/results/. Every run
starts from a clean slate FOR THAT country+sample ONLY -- other
countries/samples already in validation/results are untouched.

Run: python -m src.test_prompt
"""

import sys
import json
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from common import config, api_client, scoring
from common.dropbox_utilities import download_file

# ---------------------------------------------------------------------------
# CONFIG -- change these two lines to switch country/sample
# ---------------------------------------------------------------------------

COUNTRY_KEY = "canada"      # "canada" | "mexico" | "spain" | "switzerland" | "portugal" | "usa.txt" | "Turkey" | "australia"
SAMPLE_KEY = 180      # int

RUN_PREFIX = f"{COUNTRY_KEY.lower()}_sample{SAMPLE_KEY}"
GOLD_FILE = f"{RUN_PREFIX}.xlsx"

COL_MAP = {
    "id": "idx",
    "text": "text",
    "gold_c1": "Regional References (state, city, minicipality, parishes...)",
    "gold_c2": "Institutional Refereces (schools, museums, factories...)",
    "gold_c3": "Parliamentary Procedural or Government Bodies",
}


# ---------------------------------------------------------------------------
# CLEAN SLATE -- only this run's own prior files, nothing else
# ---------------------------------------------------------------------------

def clean_previous_outputs():
    """Deletes only files whose name starts with RUN_PREFIX in
    validation/results/. A prior Mexico or Spain run is untouched."""
    removed = []
    for path in config.VALIDATION_RESULTS_FOLDER.glob(f"{RUN_PREFIX}_*"):
        path.unlink()
        removed.append(path.name)
    if removed:
        print(f"Cleared {len(removed)} previous file(s) for '{RUN_PREFIX}': {removed}")


# ---------------------------------------------------------------------------
# LOAD GOLD DATA (cached input only -- temp_output is never a results home)
# ---------------------------------------------------------------------------

def load_speeches():
    local_path = config.LOCAL_TEMP_FOLDER / GOLD_FILE
    if not local_path.exists():
        dropbox_path = f"{config.DROPBOX_VALIDATION_FOLDER}/{GOLD_FILE}"
        download_file(dropbox_path, local_path)
    df = pd.read_excel(local_path)
    print(f"Loaded {len(df)} speeches for {RUN_PREFIX}. Columns: {list(df.columns)}")
    return df


def get_speeches(df, speech_ids=None):
    """speech_ids: None = all speeches, int = one, list = several."""
    if speech_ids is not None:
        if not isinstance(speech_ids, list):
            speech_ids = [speech_ids]
        df = df[df[COL_MAP["id"]].isin(speech_ids)]
    return list(zip(df[COL_MAP["id"]], df[COL_MAP["text"]]))


# ---------------------------------------------------------------------------
# RUN THE LLM
# ---------------------------------------------------------------------------

def run_speeches(speeches, verbose=True):
    config.check_config()
    prompt = api_client.load_prompt(COUNTRY_KEY)

    all_results = {}
    total_calls = 0

    for idx, (speech_id, text) in enumerate(speeches, 1):
        if verbose:
            print(f"\n[{idx}/{len(speeches)}] Speech ID: {speech_id}")

        refs, call_count, usage_list = api_client.process_speech(prompt, speech_id, text, verbose=verbose)
        all_results[str(speech_id)] = refs
        total_calls += call_count

        if verbose:
            total_input = sum(u.get('input_tokens', 0) for u in usage_list)
            total_cached = sum(u.get('cached_tokens', 0) for u in usage_list)
            total_output = sum(u.get('output_tokens', 0) for u in usage_list)
            print(f"  {call_count} call(s) | tokens: input={total_input} "
                  f"cached={total_cached} output={total_output}")
            for r in refs:
                print(f"  [{r.get('category')}] {r.get('extracted_text')} (word {r.get('location')})")
            if not refs:
                print("  (no references extracted)")

    if verbose:
        print(f"\nTotal API calls for {len(speeches)} speeches: {total_calls}")

    return all_results


# ---------------------------------------------------------------------------
# SAVE -- everything goes to validation/results/, nothing lingers elsewhere
# ---------------------------------------------------------------------------

def save_predictions_json(results):
    path = config.VALIDATION_RESULTS_FOLDER / f"{RUN_PREFIX}_predictions.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved predictions: {path}")
    return path


def save_gold_json():
    path = config.VALIDATION_RESULTS_FOLDER / f"{RUN_PREFIX}_gold.json"
    return scoring.convert_excel_to_json(
        config.LOCAL_TEMP_FOLDER / GOLD_FILE, output_json_path=path, col_map={
            "C_1": COL_MAP["gold_c1"], "C_2": COL_MAP["gold_c2"], "C_3": COL_MAP["gold_c3"],
        }, id_col=COL_MAP["id"], text_col=COL_MAP["text"],
    ), path


def save_comparison_excel(df, results):
    """Side-by-side Excel for manual eyeballing -- predictions next to gold."""
    formatted = {}
    for speech_id, refs in results.items():
        for cat in ["C_1", "C_2", "C_3"]:
            items = [f"{r.get('Regional reference')} (loc: {r.get('Location')})"
                     for r in refs if r.get("Category") == cat]
            formatted.setdefault(speech_id, {})[f"Pred_{cat}"] = "; ".join(items) if items else "NONE"
        formatted[speech_id]["Raw_JSON_Pred"] = json.dumps(refs, ensure_ascii=False)

    preds_df = pd.DataFrame.from_dict(formatted, orient="index")
    preds_df.index.name = COL_MAP["id"]
    df_copy = df.copy()
    df_copy[COL_MAP["id"]] = df_copy[COL_MAP["id"]].astype(str)
    merged = df_copy.merge(preds_df, on=COL_MAP["id"], how="left")

    path = config.VALIDATION_RESULTS_FOLDER / f"{RUN_PREFIX}_comparison.xlsx"
    merged.to_excel(path, index=False)
    print(f"Saved comparison Excel: {path}")


def save_score_report(preds, golds):
    report = scoring.score_all(preds, golds)
    path = config.VALIDATION_RESULTS_FOLDER / f"{RUN_PREFIX}_scores.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved score report: {path}")
    print(f"Overall: precision={report['overall']['precision']} "
          f"recall={report['overall']['recall']} f1={report['overall']['f1']} | "
          f"{report['overall']['speeches_evaluated']} evaluated, "
          f"{report['overall']['speeches_no_references']} had no references either side")
    return report


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    start_time = time.perf_counter()
    # TARGET_IDS: None = all speeches, int = one, list = several
    #TARGET_IDS = [1980255, 2663590, 740230, 308313, 89062,2418656]
    TARGET_IDS = [2054113,134059,1697392,497692,583424,883283,401207,1717493,2575828,738881,1732782,917547,2656549,268279,1612780,2324404,1980255,2342298,1355955,638132,2299046,747734,2715825,933658,1849319,2549622,1556277,1351234,1197019,2626621,1675422,452324,1649285,2338220,2418656,1934234,510370,928300,2163385,1943746,740230,308313,1157846,1425444,1657285,353825,1004583,54388,2739374,2265886,662984,2313204,2572822,2708749,706727,2644195,2422919,1771518,2319229,932501,180892,1646556,163126,1811312,1362214,1198772,1380018,1747263,1392059,251488,1713345,798138,2015138,1335695,457247,2679858,2663590,112533,2136338,2404249,2681578,336011,2384308,1852790,2375993,1528078,1115297,559111,360915,2267002,392502,2135422,89062,2178430,2297942,362261,1428905]
    #TARGET_IDS = None

    clean_previous_outputs()
    df = load_speeches()
    speeches = get_speeches(df, speech_ids=TARGET_IDS)

    if not speeches:
        print("No speeches matched TARGET_IDS.")
    else:
        results = run_speeches(speeches)
        save_predictions_json(results)
        golds, _ = save_gold_json()
        save_comparison_excel(df, results)
        save_score_report(results, golds)

    elapsed_time = time.perf_counter() - start_time
    minutes, seconds = divmod(elapsed_time, 60)
    print(f"\nExecution finished in {int(minutes)}m {seconds:.2f}s (Total: {elapsed_time:.2f} seconds).")