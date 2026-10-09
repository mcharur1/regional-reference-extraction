"""
ui/backend.py — Everything the Streamlit app needs, on top of the existing
src/ scripts. No business logic lives in ui/app.py; this module is the only
thing that talks to src.*.
"""

import sys
from pathlib import Path

# --- MUST be the very first thing that runs, before ANY `import src.*` or
# `from common import ...` line below. Streamlit only auto-adds the folder
# containing the launched script (ui/) to sys.path -- not the repo root, and
# not the CWD -- so without this, `import src.test_prompt` fails with
# "ModuleNotFoundError: No module named 'src'".
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import json
import time
import hashlib
import threading
import traceback
from datetime import datetime, timezone

import pandas as pd

import src.test_prompt as test_prompt                     # noqa: E402
import src.review_discrepancies as review_discrepancies    # noqa: E402
from common import config as cfg                            # noqa: E402
from common import api_client, scoring                       # noqa: E402
from common.dropbox_utilities import download_file, upload_file  # noqa: E402

COUNTRY_NAMES = {
    "can": "Canada", "usa": "United States", "aus": "Australia", "esp": "Spain",
    "mex": "Mexico", "che": "Switzerland", "por": "Portugal", "tur": "Turkey",
}

CATEGORY_TO_GOLD_COL_KEY = {"C_1": "gold_c1", "C_2": "gold_c2", "C_3": "gold_c3"}

# ---------------------------------------------------------------------------
# Setup / identity
# ---------------------------------------------------------------------------

def active_country():
    code = cfg.COUNTRY
    return {"code": code, "name": COUNTRY_NAMES.get(code, code.upper())}


def config_status():
    """Human-readable check, used to show a friendly setup screen instead of
    a stack trace if .env is incomplete."""
    missing = []
    for name in ["OPENAI_API_KEY", "DROPBOX_APP_KEY", "DROPBOX_APP_SECRET", "DROPBOX_REFRESH_TOKEN"]:
        if not getattr(cfg, name, None):
            missing.append(name)
    prompt_path = REPO_ROOT / "prompts" / f"{cfg.COUNTRY}.txt"
    if not prompt_path.exists():
        missing.append(f"prompts/{cfg.COUNTRY}.txt")
    return {"ok": not missing, "missing": missing}


def _country_results_dir():
    """.../src/validation/results/<country>/ -- the folder that directly
    contains one subfolder per run_id."""
    return cfg.VALIDATION_RESULTS_FOLDER


def gold_column_name(category):
    """Maps 'C_1'/'C_2'/'C_3' to the actual Excel column header, so an edit
    reminder can tell the RA EXACTLY which column to fix."""
    key = CATEGORY_TO_GOLD_COL_KEY.get(category)
    return test_prompt.COL_MAP.get(key, category)


def gold_master_filename():
    return test_prompt.GOLD_FILE


# ---------------------------------------------------------------------------
# Prompt (session-only editing — nothing here writes to prompts/*.txt EXCEPT
# save_as_official() / revert_to_changelog_entry(), both explicit user actions)
# ---------------------------------------------------------------------------

def load_prompt_from_disk():
    return api_client.load_prompt(cfg.COUNTRY)


def prompt_hash(text):
    """Same scheme RunLogger already uses (sha256, first 12 hex chars), so
    a hash shown in the UI always matches what ends up in a run's own
    prompt_hash field if you ever cross-reference the two."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Gold sample cache (used by Quick Test + the speech picker)
# ---------------------------------------------------------------------------

_gold_cache = {}  # country_code -> {"df": ..., "gold_json": ..., "loaded_at": ...}


def get_gold(force_refresh=False):
    code = cfg.COUNTRY
    if force_refresh or code not in _gold_cache:
        gold_file = f"{code.lower()}_sample180.xlsx"
        local_path = cfg.LOCAL_TEMP_FOLDER / gold_file
        dropbox_path = f"{cfg.dropbox_country_root(code)}/{gold_file}"
        download_file(dropbox_path, local_path)

        df = pd.read_excel(local_path)
        gold_json = scoring.convert_excel_to_json(
            local_path,
            col_map={
                "C_1": test_prompt.COL_MAP["gold_c1"],
                "C_2": test_prompt.COL_MAP["gold_c2"],
                "C_3": test_prompt.COL_MAP["gold_c3"],
            },
            id_col=test_prompt.COL_MAP["id"],
            text_col=test_prompt.COL_MAP["text"],
        )
        _gold_cache[code] = {"df": df, "gold_json": gold_json, "loaded_at": datetime.now(timezone.utc)}
    return _gold_cache[code]


def speech_picker_options(preview_chars=90):
    """[(speech_id, label), ...] for building a multiselect."""
    df = get_gold()["df"]
    id_col, text_col = test_prompt.COL_MAP["id"], test_prompt.COL_MAP["text"]
    out = []
    for _, row in df.iterrows():
        sid = row[id_col]
        preview = str(row[text_col])[:preview_chars].replace("\n", " ")
        out.append((sid, f"{sid} — {preview}…"))
    return out


# ---------------------------------------------------------------------------
# QUICK TEST — fast, saved locally (own run_id), no Dropbox write unless
# explicitly archived
# ---------------------------------------------------------------------------

def _save_local_run_artifacts(run_id, prompt_text, preds, gold_subset, report, run_type):
    """Gives a quick test the same run_id-folder shape as a full run, so it
    shows up in the Review tab AND the History tab too. Local only -- no
    Dropbox call here."""
    run_dir = cfg.local_run_dir(cfg.COUNTRY, run_id)
    stem = test_prompt.filestem(run_id)

    (run_dir / f"{stem}_prompt_used.txt").write_text(prompt_text, encoding="utf-8")
    (run_dir / f"{stem}_predictions.json").write_text(
        json.dumps(preds, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / f"{stem}_gold.json").write_text(
        json.dumps(gold_subset, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / f"{stem}_scores.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / f"{stem}_run_meta.json").write_text(json.dumps({
        "run_id": run_id, "run_type": run_type, "country": cfg.COUNTRY,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "num_speeches": len(preds), "overall": report.get("overall", {}),
        "uploaded_to_dropbox": False,
    }, indent=2), encoding="utf-8")
    return run_dir


def quick_test(prompt_text, speech_ids):
    if not speech_ids:
        raise ValueError("Pick at least one speech to test.")
    cfg.check_config()
    gold = get_gold()
    df, gold_json = gold["df"], gold["gold_json"]
    id_col, text_col = test_prompt.COL_MAP["id"], test_prompt.COL_MAP["text"]

    run_id = test_prompt.new_run_id()
    subset = df[df[id_col].isin(speech_ids)]
    preds = {}
    t0 = time.time()
    for _, row in subset.iterrows():
        sid, text = row[id_col], row[text_col]
        preds[str(sid)] = test_prompt.process_one_speech(prompt_text, sid, text, verbose=False)
    elapsed = time.time() - t0

    gold_subset = {sid: gold_json.get(sid, []) for sid in map(str, speech_ids)}
    report, _ = test_prompt.score_for_country(preds, gold_subset)

    _save_local_run_artifacts(run_id, prompt_text, preds, gold_subset, report, run_type="quick")

    return {"run_id": run_id, "preds": preds, "report": report, "elapsed_seconds": elapsed}


def push_original_run_to_dropbox(run_id):
    """For a quick-test run you've decided is worth keeping. Full-sample
    runs already auto-upload via test_prompt.py -- this is only for quick
    tests, which are local-only by default."""
    cfg.check_config()
    d = cfg.local_run_dir(cfg.COUNTRY, run_id)
    stem = test_prompt.filestem(run_id)
    dropbox_dir = cfg.dropbox_run_dir(cfg.COUNTRY, run_id)
    names = [f"{stem}_predictions.json", f"{stem}_gold.json", f"{stem}_scores.json",
              f"{stem}_prompt_used.txt", f"{stem}_run_meta.json"]
    uploaded = []
    for name in names:
        p = d / name
        if p.exists():
            upload_file(p, f"{dropbox_dir}/{name}")
            uploaded.append(name)
    meta_path = d / f"{stem}_run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["uploaded_to_dropbox"] = True
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return uploaded


# ---------------------------------------------------------------------------
# FULL SAMPLE TEST — background thread + on-disk progress, mirrors test_prompt.py
# ---------------------------------------------------------------------------

_full_run_state = {}  # in-memory, shared across all Streamlit sessions in this process


def _progress_path(run_id):
    return cfg.local_run_dir(cfg.COUNTRY, run_id) / "progress.json"


def _write_progress(run_id, **fields):
    path = _progress_path(run_id)
    data = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data.update(fields)
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_progress(run_id):
    path = _progress_path(run_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _worker(run_id, prompt_text):
    partial_path = cfg.local_run_dir(cfg.COUNTRY, run_id) / f"{run_id}_predictions_partial.json"
    partial_results = {}

    def cb(idx, total, speech_id, refs):
        partial_results[str(speech_id)] = refs
        _write_progress(run_id, status="running", current=idx, total=total, last_speech_id=speech_id)
        if idx % 5 == 0 or idx == total:  # cheap, not-every-speech disk write
            partial_path.write_text(json.dumps(partial_results, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        _write_progress(run_id, status="running", current=0, total=0,
                         started_at=datetime.now(timezone.utc).isoformat())
        df = test_prompt.load_and_snapshot_gold(run_id)
        run_dir = cfg.local_run_dir(cfg.COUNTRY, run_id)
        stem = test_prompt.filestem(run_id)
        (run_dir / f"{stem}_prompt_used.txt").write_text(prompt_text, encoding="utf-8")
        speeches = test_prompt.get_speeches(df, speech_ids=None)
        _write_progress(run_id, status="running", current=0, total=len(speeches))

        results = test_prompt.run_speeches(speeches, run_id, prompt_text=prompt_text,
                                            verbose=False, progress_callback=cb)
        test_prompt.save_predictions_json(results, run_id)
        golds, _ = test_prompt.save_gold_json(run_id)
        test_prompt.save_comparison_csv(df, results, run_id)
        report = test_prompt.save_score_report(results, golds, run_id)
        (run_dir / f"{stem}_run_meta.json").write_text(json.dumps({
            "run_id": run_id, "run_type": "full", "country": cfg.COUNTRY,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "num_speeches": len(results), "overall": report["overall"], "uploaded_to_dropbox": True,
        }, indent=2), encoding="utf-8")

        _write_progress(run_id, status="done", finished_at=datetime.now(timezone.utc).isoformat(),
                         overall=report["overall"])
    except Exception:
        _write_progress(run_id, status="error", error=traceback.format_exc(),
                         finished_at=datetime.now(timezone.utc).isoformat())


def is_full_test_running():
    t = _full_run_state.get("thread")
    return t is not None and t.is_alive()


def start_full_sample_test(prompt_text):
    if is_full_test_running():
        raise RuntimeError("A full sample test is already running for this country. Wait for it to finish.")
    cfg.check_config()
    run_id = test_prompt.new_run_id()
    thread = threading.Thread(target=_worker, args=(run_id, prompt_text), daemon=False)
    _full_run_state["thread"] = thread
    _full_run_state["run_id"] = run_id
    thread.start()
    return run_id


def _latest_local_run_id():
    """Newest run_id under this country's results folder that has a
    progress.json -- i.e. a full-sample run (quick tests never write one)."""
    base = _country_results_dir()
    if not base.exists():
        return None
    candidates = sorted(
        (d.name for d in base.iterdir() if d.is_dir() and (d / "progress.json").exists()),
        reverse=True,
    )
    return candidates[0] if candidates else None


def get_full_test_status():
    """Single source of truth for the UI: works whether the run started in
    THIS process (live thread) or was started before a container restart /
    is being viewed from a second browser tab."""
    run_id = _full_run_state.get("run_id") or _latest_local_run_id()
    if run_id is None:
        return {"state": "idle"}

    progress = _read_progress(run_id) or {}
    thread_alive = is_full_test_running() and _full_run_state.get("run_id") == run_id
    status = progress.get("status", "unknown")
    if status == "running" and not thread_alive:
        status = "interrupted"  # process restarted / crashed without a clean error write
    return {"state": status, "run_id": run_id, **progress}


def load_run_score_report(run_id):
    stem = test_prompt.filestem(run_id)
    path = cfg.local_run_dir(cfg.COUNTRY, run_id) / f"{stem}_scores.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_comparison_csv_path(run_id):
    stem = test_prompt.filestem(run_id)
    return cfg.local_run_dir(cfg.COUNTRY, run_id) / f"{stem}_comparison.csv"


# ---------------------------------------------------------------------------
# REVIEW TAB — list runs, load one, per-speech diff view, edits, rescore, save
#
# CHANGED: matching now works INSTANCE BY INSTANCE using each entry's
# reference_id, instead of grouping by (category, text) with a "count".
# This means duplicates are never collapsed: if "french" appears 3 times in
# gold and 2 times in predictions, this produces 2 matched rows and 1
# missed row, each independently editable/confirmable -- not one ambiguous
# row with a hidden count.
# ---------------------------------------------------------------------------

def list_local_runs():
    """Every locally saved run for this country that has both gold.json and
    predictions.json -- i.e. everything reviewable, quick or full."""
    country_dir = _country_results_dir()
    if not country_dir.exists():
        return []
    runs = []
    for d in sorted(country_dir.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        run_id = d.name
        stem = test_prompt.filestem(run_id)
        if not (d / f"{stem}_gold.json").exists() or not (d / f"{stem}_predictions.json").exists():
            continue

        overall, run_type, num_speeches = None, "unknown", None

        scores_path = d / f"{stem}_scores.json"
        if scores_path.exists():
            try:
                overall = json.loads(scores_path.read_text(encoding="utf-8")).get("overall")
            except Exception:
                overall = None

        meta_path = d / f"{stem}_run_meta.json"
        summary_path = d / "logs" / f"{run_id}_run_summary.json"
        try:
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                run_type, num_speeches = meta.get("run_type", "unknown"), meta.get("num_speeches")
            elif summary_path.exists():
                summ = json.loads(summary_path.read_text(encoding="utf-8"))
                run_type, num_speeches = "full", summ.get("total_speeches")
        except Exception:
            pass

        runs.append({"run_id": run_id, "run_type": run_type, "num_speeches": num_speeches, "overall": overall})
    return runs


def load_run_for_review(run_id):
    """Loads fresh dict/list objects from disk -- edits made in the UI stay
    isolated to this in-memory copy until explicitly/auto- saved."""
    d = cfg.local_run_dir(cfg.COUNTRY, run_id)
    stem = test_prompt.filestem(run_id)
    gold_path, pred_path = d / f"{stem}_gold.json", d / f"{stem}_predictions.json"

    # Prefer a PREVIOUSLY-reviewed version if one exists on disk, so reopening
    # a run you already worked on resumes where you left off instead of
    # reverting to the original model output / original gold.
    reviewed_gold_path = d / f"{stem}_gold_reviewed.json"
    reviewed_pred_path = d / f"{stem}_predictions_reviewed.json"
    review_log_path = d / f"{stem}_review_log.json"

    gold_src = reviewed_gold_path if reviewed_gold_path.exists() else gold_path
    pred_src = reviewed_pred_path if reviewed_pred_path.exists() else pred_path

    gold = json.loads(gold_src.read_text(encoding="utf-8"))
    preds = json.loads(pred_src.read_text(encoding="utf-8"))
    review_log = json.loads(review_log_path.read_text(encoding="utf-8")) if review_log_path.exists() else {}
    scores_path = d / f"{stem}_scores.json"
    original_report = json.loads(scores_path.read_text(encoding="utf-8")) if scores_path.exists() else None

    return {"run_id": run_id, "stem": stem, "gold": gold, "preds": preds,
            "review_log": review_log, "original_report": original_report}


def _norm(text):
    return (text or "").strip().lower()


def _find_near_matches_dedup(missed, extra):
    """Wraps review_discrepancies._find_near_matches with a GREEDY 1:1 dedup.
    Without this, if there are 2 duplicate missed items and 2 duplicate
    extra items that are all near-similar to each other, the underlying
    function returns all 2x2=4 combinations -- which would render as 4
    confusing near-match cards instead of (at most) 2 sensible ones. Highest
    similarity pairs are kept first; once an instance is used, it's removed
    from consideration for any other pairing."""
    all_pairs = review_discrepancies._find_near_matches(missed, extra)
    all_pairs.sort(key=lambda p: -p[2])
    used_missed, used_extra, result = set(), set(), []
    for m, e, sim in all_pairs:
        if id(m) in used_missed or id(e) in used_extra:
            continue
        used_missed.add(id(m))
        used_extra.add(id(e))
        result.append((m, e, sim))
    return result


def build_speech_review(preds, gold, speech_id):
    """Every individual reference instance for one speech -- matched,
    missed, or extra -- expanded so duplicates are never collapsed. Each
    row carries the specific reference_id(s) behind it, so an edit or a
    'confirm as genuine' action applies to that ONE instance only, never
    to every occurrence of that text."""
    speech_id = str(speech_id)
    gold_refs = gold.get(speech_id, [])
    pred_refs = preds.get(speech_id, [])

    totals = scoring.score_speech(pred_refs, gold_refs, by_category=True)

    view = {"speech_id": speech_id, "totals": totals, "categories": {}}
    for cat in ["C_1", "C_2", "C_3"]:
        gold_items = [r for r in gold_refs if r.get("category") == cat]
        pred_items = [r for r in pred_refs if r.get("category") == cat]

        gold_by_text, pred_by_text = {}, {}
        for r in gold_items:
            gold_by_text.setdefault(_norm(r.get("extracted_text")), []).append(r)
        for r in pred_items:
            pred_by_text.setdefault(_norm(r.get("extracted_text")), []).append(r)

        matched, missed, extra = [], [], []
        for text_key in sorted(set(gold_by_text) | set(pred_by_text)):
            g_list = gold_by_text.get(text_key, [])
            p_list = pred_by_text.get(text_key, [])
            n = min(len(g_list), len(p_list))

            for i in range(n):
                matched.append({
                    "text": g_list[i].get("extracted_text"),
                    "gold_ref_id": g_list[i].get("reference_id"),
                    "pred_ref_id": p_list[i].get("reference_id"),
                })
            for i in range(n, len(g_list)):
                missed.append({
                    "text": g_list[i].get("extracted_text"),
                    "gold_ref_id": g_list[i].get("reference_id"),
                    "pred_ref_id": None,
                })
            for i in range(n, len(p_list)):
                extra.append({
                    "text": p_list[i].get("extracted_text"),
                    "gold_ref_id": None,
                    "pred_ref_id": p_list[i].get("reference_id"),
                })

        near = _find_near_matches_dedup(missed, extra)
        near_missed_ids = {id(p[0]) for p in near}
        near_extra_ids = {id(p[1]) for p in near}

        view["categories"][cat] = {
            "matched": matched,
            "near_matches": [{"missed": m, "extra": e, "similarity": s} for m, e, s in near],
            "plain_missed": [m for m in missed if id(m) not in near_missed_ids],
            "plain_extra": [e for e in extra if id(e) not in near_extra_ids],
        }
    return view


# --- Instance-level edits (ref_id based, so duplicates never get confused) -

def apply_instance_edit(gold, preds, speech_id, category,
                         gold_ref_id, pred_ref_id, gold_text_old, pred_text_old,
                         gold_text_new, pred_text_new):
    """Edits ONE specific instance-pair, identified by its reference_id(s) --
    NOT by matching on text, so duplicates (e.g. 3 'french' entries) can
    never be edited by accident. A ref_id of None means 'no existing entry
    on this side' -- typing text into that box ADDS a brand-new entry
    instead of updating one. Returns (changed, gold_was_edited)."""
    speech_id = str(speech_id)
    gold_text_old, gold_text_new = (gold_text_old or "").strip(), (gold_text_new or "").strip()
    pred_text_old, pred_text_new = (pred_text_old or "").strip(), (pred_text_new or "").strip()
    changed, gold_edited = False, False

    if gold_text_new != gold_text_old:
        refs = gold.setdefault(speech_id, [])
        if gold_ref_id is not None:
            for i, ref in enumerate(refs):
                if ref.get("reference_id") == gold_ref_id:
                    if gold_text_new:
                        ref["extracted_text"] = gold_text_new
                    else:
                        del refs[i]
                    break
        elif gold_text_new:
            next_id = max([r.get("reference_id", 0) for r in refs], default=0) + 1
            refs.append({"reference_id": next_id, "extracted_text": gold_text_new,
                         "location": None, "category": category})
        changed, gold_edited = True, True

    if pred_text_new != pred_text_old:
        refs = preds.setdefault(speech_id, [])
        if pred_ref_id is not None:
            for i, ref in enumerate(refs):
                if ref.get("reference_id") == pred_ref_id:
                    if pred_text_new:
                        ref["extracted_text"] = pred_text_new
                    else:
                        del refs[i]
                    break
        elif pred_text_new:
            next_id = max([r.get("reference_id", 0) for r in refs], default=0) + 1
            refs.append({"reference_id": next_id, "extracted_text": pred_text_new,
                         "location": None, "category": category})
        changed = True

    return changed, gold_edited


# --- Confirm-as-genuine tracking --------------------------------------------

def _issue_key(speech_id, category, kind, gold_ref_id, pred_ref_id):
    """Keyed on reference_id(s), NOT text -- so two duplicate 'french' rows
    (different reference_ids) get different, independent confirm states."""
    raw = f"{speech_id}|{category}|{kind}|{gold_ref_id}|{pred_ref_id}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]


def is_issue_confirmed(review_log, key):
    return key in review_log.get("_confirmed_issues", {})


def confirm_issue(review_log, key, note=""):
    review_log.setdefault("_confirmed_issues", {})[key] = note or "confirmed genuine, left unchanged"


def reopen_issue(review_log, key):
    review_log.get("_confirmed_issues", {}).pop(key, None)


# --- Gold-edit -> "update the Excel master too" reminders -------------------

def record_gold_edit_reminder(review_log, speech_id, category, old_text, new_text):
    review_log.setdefault("_pending_excel_updates", []).append({
        "speech_id": str(speech_id), "category": category,
        "column": gold_column_name(category),
        "old_text": old_text, "new_text": new_text,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    })


def pending_excel_updates(review_log):
    return review_log.get("_pending_excel_updates", [])


def clear_gold_edit_reminders(review_log):
    review_log["_pending_excel_updates"] = []


def mark_speech_reviewed(review_log, speech_id, note=""):
    review_log[str(speech_id)] = note or "reviewed"


def rescore(preds, gold):
    """Free, no API call -- exactly what re_score_from_gold.py does, called
    directly. Uses the full raw lists, so duplicate counting here was
    ALWAYS correct -- only the review UI's display was ever the problem."""
    return test_prompt.score_for_country(preds, gold)[0]


def save_reviewed_files(run_id, gold, preds, review_log):
    """Same outputs re_score_from_gold.py produces -- originals (_gold.json,
    _predictions.json, _scores.json) are never touched. Called both by the
    explicit 'Save review locally' button AND automatically after every
    single edit, so a crashed tab never loses review progress."""
    d = cfg.local_run_dir(cfg.COUNTRY, run_id)
    stem = test_prompt.filestem(run_id)

    paths = {
        "gold_reviewed": d / f"{stem}_gold_reviewed.json",
        "preds_reviewed": d / f"{stem}_predictions_reviewed.json",
        "review_log": d / f"{stem}_review_log.json",
        "rescored": d / f"{stem}_rescored.json",
        "audit": d / f"{stem}_rescored_audit.csv",
    }
    paths["gold_reviewed"].write_text(json.dumps(gold, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["preds_reviewed"].write_text(json.dumps(preds, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["review_log"].write_text(json.dumps(review_log, indent=2, ensure_ascii=False), encoding="utf-8")

    report, _ = test_prompt.score_for_country(preds, gold)
    paths["rescored"].write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    scoring.export_audit_csv(report, paths["audit"])
    return report, paths


REVIEW_FILES_TO_UPLOAD = {
    "_gold_reviewed.json": "_gold_reviewed.json",
    "_predictions_reviewed.json": "_predictions_reviewed.json",
    "_rescored.json": "_rescored.json",
    "_rescored_audit.csv": "_rescored_audit.csv",
    "_review_log.json": "_review_log.json",
}


def push_reviewed_to_dropbox(run_id):
    """Mirrors upload_changes_to_dropbox.py exactly -- distinct filenames,
    originals from test_prompt.py never overwritten."""
    cfg.check_config()
    d = cfg.local_run_dir(cfg.COUNTRY, run_id)
    stem = test_prompt.filestem(run_id)
    dropbox_dir = cfg.dropbox_run_dir(cfg.COUNTRY, run_id)

    uploaded, skipped = [], []
    for local_suffix, remote_suffix in REVIEW_FILES_TO_UPLOAD.items():
        local_path = d / f"{stem}{local_suffix}"
        if not local_path.exists():
            skipped.append(local_path.name)
            continue
        remote_name = f"{stem}{remote_suffix}"
        upload_file(local_path, f"{dropbox_dir}/{remote_name}")
        uploaded.append(remote_name)
    return {"uploaded": uploaded, "skipped": skipped, "dropbox_dir": dropbox_dir}


# ---------------------------------------------------------------------------
# PROMPT VERSIONING / CHANGELOG — "Save as official" + full history + revert
#
# Lives in prompts/{country}_changelog.json -- INSIDE the git-tracked folder,
# alongside {country}.txt. Rides the same ./prompts:/app/prompts Docker
# volume, so it's part of what an RA commits and merges to main.
# ---------------------------------------------------------------------------

CHANGELOG_DROPBOX_FILENAME = "changelog.json"  # secondary backup copy only; git is the source of truth


def _changelog_path():
    return REPO_ROOT / "prompts" / f"{cfg.COUNTRY}_changelog.json"


def load_changelog(pull_from_dropbox_if_missing=True):
    """Local (git-tracked) file is always preferred. Dropbox is only a
    fallback for a brand-new checkout that predates this feature, or if the
    file was somehow deleted locally."""
    path = _changelog_path()
    if not path.exists() and pull_from_dropbox_if_missing:
        try:
            dropbox_path = f"{cfg.dropbox_country_root(cfg.COUNTRY)}/{CHANGELOG_DROPBOX_FILENAME}"
            download_file(dropbox_path, path)
        except Exception:
            pass  # no remote changelog yet -- fine, this will be the first save ever
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_changelog_locally(entries):
    path = _changelog_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def list_all_tested_versions():
    """Every locally saved run for this country that recorded which exact
    prompt text produced it -- the raw material for the 'All tested
    versions' half of the History tab, and for auto-matching a saved
    official version back to whichever run(s) actually tested it."""
    country_dir = _country_results_dir()
    if not country_dir.exists():
        return []
    out = []
    for d in sorted(country_dir.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        run_id = d.name
        stem = test_prompt.filestem(run_id)
        prompt_path = d / f"{stem}_prompt_used.txt"
        if not prompt_path.exists():
            continue  # older run from before prompt snapshotting existed
        text = prompt_path.read_text(encoding="utf-8")

        rescored_path = d / f"{stem}_rescored.json"
        scores_path = d / f"{stem}_scores.json"
        overall, score_source = None, None
        try:
            if rescored_path.exists():
                overall = json.loads(rescored_path.read_text(encoding="utf-8")).get("overall")
                score_source = "rescored (post-review)"
            elif scores_path.exists():
                overall = json.loads(scores_path.read_text(encoding="utf-8")).get("overall")
                score_source = "original"
        except Exception:
            pass

        meta_path = d / f"{stem}_run_meta.json"
        run_type = "unknown"
        try:
            if meta_path.exists():
                run_type = json.loads(meta_path.read_text(encoding="utf-8")).get("run_type", "unknown")
            elif (d / "logs" / f"{run_id}_run_summary.json").exists():
                run_type = "full"
        except Exception:
            pass

        out.append({
            "run_id": run_id, "run_type": run_type, "overall": overall,
            "score_source": score_source, "prompt_hash": prompt_hash(text),
            "prompt_text": text,
        })
    return out


def find_runs_matching_prompt_hash(h):
    return [r for r in list_all_tested_versions() if r["prompt_hash"] == h]


def save_as_official(prompt_text, message):
    """Writes prompt_text to prompts/{country}.txt and appends a permanent
    changelog entry with the required note to
    prompts/{country}_changelog.json (also committed to main). Auto-attaches
    the best known score for this EXACT text, preferring a
    reviewed/rescored score over a raw one."""
    if not message or not message.strip():
        raise ValueError("A changelog message is required.")

    prompt_path = REPO_ROOT / "prompts" / f"{cfg.COUNTRY}.txt"
    prompt_path.write_text(prompt_text, encoding="utf-8")

    h = prompt_hash(prompt_text)
    matched = find_runs_matching_prompt_hash(h)
    scored = [r["overall"] for r in matched if r.get("overall")]
    best_score = max(scored, key=lambda o: o.get("f1") or 0) if scored else None

    entries = load_changelog()
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "message": message.strip(),
        "prompt_hash": h,
        "prompt_snapshot": prompt_text,
        "matched_run_ids": [r["run_id"] for r in matched],
        "best_known_score": best_score,
        "country": cfg.COUNTRY,
    }
    entries.append(entry)
    _save_changelog_locally(entries)

    dropbox_synced = True
    try:
        changelog_path = _changelog_path()
        upload_file(changelog_path, f"{cfg.dropbox_country_root(cfg.COUNTRY)}/{CHANGELOG_DROPBOX_FILENAME}")
        upload_file(prompt_path, f"{cfg.dropbox_country_root(cfg.COUNTRY)}/{cfg.COUNTRY}_official_prompt_backup.txt")
    except Exception:
        dropbox_synced = False

    entry["dropbox_synced"] = dropbox_synced
    return entry


def revert_to_changelog_entry(index):
    """One-click revert: re-saves an OLD changelog entry's exact text as the
    new official version, with an auto-generated message. This is just a
    normal save under the hood -- so the revert itself also becomes a
    permanent, logged changelog entry, not a silent overwrite."""
    entries = load_changelog()
    if index < 0 or index >= len(entries):
        raise IndexError("No such changelog entry.")
    old = entries[index]
    auto_message = f"Reverted to version saved {old['timestamp']} — original note: \"{old['message']}\""
    return save_as_official(old["prompt_snapshot"], auto_message)