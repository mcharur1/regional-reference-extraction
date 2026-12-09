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
from common import mexico_preprocess as mx
from common import usa_preprocess as up
from common import por_preprocess as pp
from common import tur_preprocess as tu
from common import che_preprocess as ch

COUNTRY_KEY = config.COUNTRY
IS_USA = COUNTRY_KEY.lower() in ("usa", "us")
IS_PORTUGAL = COUNTRY_KEY.lower() in ("por", "portugal")
IS_TURKEY = COUNTRY_KEY.lower() in ("tur", "turkey", "turkiye", "türkiye")
IS_SWITZERLAND = COUNTRY_KEY.lower() in ("che", "switzerland", "suisse", "schweiz", "suiza")
IS_MEXICO = COUNTRY_KEY.lower() in ("mex", "mexico")   # config.COUNTRY is "mex"; the old == "mexico" check never matched
SAMPLE_KEY = 180
RUN_PREFIX = f"{COUNTRY_KEY.lower()}_sample{SAMPLE_KEY}"
if COUNTRY_KEY.lower() == "usa": RUN_PREFIX = "usa_corrected180"  # TEMP-USA: own name for the USA gold/runs; delete this line to revert
GOLD_FILE = f"{RUN_PREFIX}.xlsx"
PREPROCESS_ROUTING = False

# A speech is sent to the LLM only if it has at least this many REAL words
# (whitespace-separated tokens containing a letter), AFTER any preprocessing.
MIN_WORDS_FOR_LLM = 3
SKIP_REASON = f"speech didn't meet {MIN_WORDS_FOR_LLM} word minimum threshold"
_SKIPPED = {}          # run_id -> {speech_id: {"reason", "words_found", "min_words"}}


def count_words(text):
    """Real words: tokens containing at least one letter. Symbols/digits-only
    tokens ("—", "»", "2015") don't count; non-strings (NaN/None) count as 0."""
    if not isinstance(text, str):
        return 0
    return sum(1 for tok in text.split() if any(c.isalpha() for c in tok))


def has_enough_text(text, minimum=MIN_WORDS_FOR_LLM):
    return count_words(text) >= minimum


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

PREPROCESS_ROUTING = False   # tier D: also strip "Se turna a la Comisión..." lines


def preprocess_speech(text):
    """Country hook: Mexico strips procedural boilerplate, everyone else passes through unchanged."""
    if IS_MEXICO:
        return mx.strip_procedural_blocks(text, strip_routing=PREPROCESS_ROUTING)
    if IS_USA:
        return up.strip_procedural_blocks(text)
    if IS_PORTUGAL:
        return pp.strip_procedural_blocks(text)
    if IS_TURKEY:
        return tu.strip_procedural_blocks(text)       # speaker headers + signer lists -> one C_3 each, never sent to the LLM
    if IS_SWITZERLAND:
        return ch.strip_procedural_blocks(text)       # speaker labels (canton in label -> one C_3), [VS]/[PAGE] tags, split words rejoined
    return {"cleaned_text": text, "blocks": [], "kept_segments": None}


def process_one_speech(prompt, speech_id, text, verbose=False):
    """Preprocess (Mexico only) + LLM for ONE speech. Returns the merged,
    location-sorted reference list: stripped C_3 blocks + LLM references."""
    text = text if isinstance(text, str) else ""
    pre = preprocess_speech(text)
    cleaned = pre["cleaned_text"]
    if has_enough_text(cleaned):
        refs, _, _ = api_client.process_speech(prompt, speech_id, cleaned, verbose=verbose)
        if pre["kept_segments"] is not None:
            (up if IS_USA else mx).restore_locations(refs, pre["kept_segments"])
    else:
        refs = []
    refs = sorted(pre["blocks"] + refs, key=lambda r: r.get("location") or 0)
    for n, r in enumerate(refs, 1):
        r["reference_id"] = n
    return refs


def score_for_country(preds, golds):
    """scoring.score_all, with the Mexico block-covered adjustment applied.
    Returns (report, n_gold_covered). Use this everywhere a run is scored."""
    n_cov = 0
    if IS_MEXICO:
        preds, golds, n_cov = mx.exclude_block_covered_references(preds, golds)
    elif IS_USA:
        preds, golds, n_cov = up.exclude_block_covered_references(preds, golds)
    elif IS_TURKEY:
        preds, golds, n_cov = tu.exclude_block_covered_references(preds, golds)
    elif IS_SWITZERLAND:
        preds, golds, n_cov = ch.exclude_block_covered_references(preds, golds)
    return scoring.score_all(preds, golds), n_cov


def run_speeches(speeches, run_id, prompt_text=None, verbose=True, progress_callback=None):
    config.check_config()
    # An edited, unsaved prompt (from the UI) overrides the on-disk file.
    prompt = prompt_text if prompt_text is not None else api_client.load_prompt(COUNTRY_KEY)

    logger = RunLogger(COUNTRY_KEY, run_type="test", run_id=run_id)
    logger.set_prompt(prompt)

    all_results = {}
    total = len(speeches)
    for idx, (speech_id, text) in enumerate(speeches, 1):
        text = text if isinstance(text, str) else ""        # NaN / empty cell -> no words, no API call
        word_count = len(text.split())
        token = logger.start_speech(speech_id, word_count)

        pre = preprocess_speech(text)
        cleaned = pre["cleaned_text"]
        cleaned_wc = len(cleaned.split())
        stripped = word_count - cleaned_wc

        if verbose:
            note = f", {stripped} stripped as procedural" if pre["blocks"] else ""
            print(f"\n[{idx}/{total}] Speech ID: {speech_id} ({word_count} words{note})")

        skipped_reason = ""
        enough_text = has_enough_text(cleaned)         # every country
        if enough_text:
            refs, call_count, usage_list = api_client.process_speech(prompt, speech_id, cleaned, verbose=verbose)
            if pre["kept_segments"] is not None:
                mx.restore_locations(refs, pre["kept_segments"])
        else:
            refs, call_count, usage_list = [], 0, []      # fewer than MIN_WORDS_FOR_LLM real words: no API call
            skipped_reason = SKIP_REASON
            _SKIPPED.setdefault(run_id, {})[str(speech_id)] = {
                "reason": SKIP_REASON, "words_found": count_words(cleaned), "min_words": MIN_WORDS_FOR_LLM,
            }
            print(f"  [skipped] Speech {speech_id}: {SKIP_REASON} "
                  f"({count_words(cleaned)} real word(s) after preprocessing) -- not sent to the LLM")

        llm_ref_count = len(refs)
        refs = sorted(pre["blocks"] + refs, key=lambda r: r.get("location") or 0)
        for n, r in enumerate(refs, 1):
            r["reference_id"] = n
        all_results[str(speech_id)] = refs

        if not api_client.needs_chunking(cleaned_wc):
            chunk_word_counts = [cleaned_wc]
        else:
            chunks = api_client.split_speech_into_chunks(cleaned, max_words=api_client.CHUNK_WORD_THRESHOLD)
            chunk_word_counts = [len(c[0].split()) for c in chunks]

        logger.end_speech(token, chunk_word_counts, usage_list, llm_ref_count,
                          extra={"words_stripped": stripped, "skipped_reason": skipped_reason})

        # Let a caller (the UI) observe progress without changing return semantics.
        if progress_callback:
            progress_callback(idx, total, speech_id, refs)

        if verbose:
            for r in refs:
                tag = " (stripped block)" if r.get("source") == "preprocess" else ""
                print(f"  [{r.get('category')}] {r.get('extracted_text')[:90]} (word {r.get('location')}){tag}")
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

    # predictions.json must stay {speech_id: [references]} (scoring + UI read it),
    # so speeches that never reached the LLM are recorded in a companion file.
    skipped = _SKIPPED.get(run_id, {})
    if skipped:
        skipped_path = run_dir / f"{filestem(run_id)}_skipped_speeches.json"
        with open(skipped_path, "w", encoding="utf-8") as f:
            json.dump(skipped, f, indent=2, ensure_ascii=False)
        print(f"WARNING: {len(skipped)} speech(es) skipped ({SKIP_REASON}): {sorted(skipped)} -> {skipped_path.name}")
        _save_and_upload(skipped_path, run_id, skipped_path.name)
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
        formatted[speech_id]["Skipped_Reason"] = _SKIPPED.get(run_id, {}).get(str(speech_id), {}).get("reason", "")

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
    report, n_cov = score_for_country(preds, golds)
    if IS_MEXICO or IS_TURKEY or IS_SWITZERLAND:
        print(f"{COUNTRY_KEY}: {n_cov} gold references lie inside stripped procedural blocks "
              f"and are excluded from scoring (block entries are excluded from predictions too).")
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