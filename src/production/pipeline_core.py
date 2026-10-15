"""
src/production/pipeline_core.py

Shared helpers for the 3-stage production pipeline (identical output structure
for EVERY country):

    1. preprocess_speeches.py     raw table -> preprocessed.jsonl
                                  (country-specific cleaning + 3-word minimum;
                                   decides which speeches may ever be sent)
    2. build_batch_requests.py    preprocessed.jsonl -> batch_input_NNN.jsonl
                                  + batch_manifest.json  (pending speeches ONLY)
    3. merge_batch_results.py     OpenAI batch output + preprocessed.jsonl
                                  -> final.json (+ final_references.csv)

Input table columns: text, idx, date, country.

Final record per speech (same keys for every country):
    speech_id, country, status, skip_detail, preprocess{applied, n_blocks},
    n_words_original, n_words_sent, n_llm_refs, n_preprocess_blocks, meta{date},
    references[...], error, run{run_id, prompt_hash, model}

status:  processed | processed_no_references | not_enough_words | duplicate | error
"""

import sys
import json
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))

import pandas as pd                                            # noqa: E402
import test_prompt as tp                                       # noqa: E402  (word-minimum logic lives there)
from common import mexico_preprocess as mx                     # noqa: E402

RUNS_DIR = Path(__file__).resolve().parent / "runs"
REQUIRED_COLUMNS = ["text", "idx", "date", "country"]

STATUS_PROCESSED = "processed"
STATUS_NO_REFS = "processed_no_references"
STATUS_NOT_ENOUGH = "not_enough_words"
STATUS_ERROR = "error"
STATUS_PENDING = "pending"          # only exists in preprocessed.jsonl, never in final output
STATUS_DUPLICATE = "duplicate"      # same text as another speech (different idx): never sent, references copied

def text_hash(raw_text):
    """Fingerprint of a speech's text (case and whitespace ignored). Two speeches with different idx but the
    same text get the same hash, so the text is extracted only once."""
    import hashlib
    import re
    norm = re.sub(r"\s+", " ", raw_text if isinstance(raw_text, str) else "").strip().lower()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16] if norm else None


# ---------------------------------------------------------------------------
# Countries
# ---------------------------------------------------------------------------
COUNTRY_ALIASES = {
    "aus": "aus", "australia": "aus",
    "can": "can", "canada": "can", "canadá": "can",
    "che": "che", "switzerland": "che", "suisse": "che", "schweiz": "che", "suiza": "che",
    "esp": "esp", "spain": "esp", "españa": "esp", "espana": "esp",
    "mex": "mex", "mexico": "mex", "méxico": "mex",
    "por": "por", "portugal": "por",
    "tur": "tur", "turkey": "tur", "türkiye": "tur", "turkiye": "tur",
    "usa": "usa", "us": "usa", "united states": "usa", "united states of america": "usa",
}


def normalize_country(value):
    key = str(value).strip().lower()
    if key not in COUNTRY_ALIASES:
        raise ValueError(f"Unknown country value {value!r} in the 'country' column. "
                         f"Add it to COUNTRY_ALIASES in pipeline_core.py.")
    return COUNTRY_ALIASES[key]


def _preprocess_mexico(text):
    out = mx.strip_procedural_blocks(text, strip_routing=tp.PREPROCESS_ROUTING)
    return {**out, "applied": "mexico_procedural"}


# Countries not listed here have NO preprocessing (text passes through unchanged).
PREPROCESSORS = {"mex": _preprocess_mexico}


def preprocess_text(country, text):
    fn = PREPROCESSORS.get(country)
    if fn is None:
        return {"cleaned_text": text, "blocks": [], "kept_segments": None, "applied": None}
    return fn(text)


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

def run_dir(run_id):
    d = RUNS_DIR / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_table(path, default_country=None):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    elif ext in (".rds", ".rdata"):
        import pyreadr
        df = pyreadr.read_r(str(path))[None]
    elif ext in (".json", ".jsonl"):
        df = pd.read_json(path, lines=(ext == ".jsonl"))
    else:
        raise ValueError(f"Unsupported input type: {ext}")
    if default_country and "country" not in df.columns:
        df["country"] = default_country                  # file has no country column
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required column(s): {missing}. Found: {list(df.columns)}")
    return df


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fmt_id(value):
    """idx as a clean string: 123.0 (float from an .rds) -> "123"."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def fmt_date(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except Exception:
        return str(value)


# ---------------------------------------------------------------------------
# Locating references in the speech (replaces asking the LLM to count words)
# ---------------------------------------------------------------------------

def locate_references(chunk_text, refs):
    """For each LLM reference (category + extracted_text) find its 1-based word
    position INSIDE chunk_text. Matches are taken in order of appearance
    (a name mentioned twice gets two positions); the search falls back to the
    start of the chunk if the model listed references out of order. Text that
    cannot be found verbatim gets location None.
    Returns [{"category","extracted_text","location"}]."""
    import re
    located, ptr = [], 0
    for ref in refs:
        text = (ref.get("extracted_text") or "").strip()
        cat = ref.get("category")
        if not text or not cat:
            continue
        exact, loose = re.compile(re.escape(text)), re.compile(re.escape(text), re.IGNORECASE)
        # exact case first (from the pointer, then from the start), then case-insensitive
        m = exact.search(chunk_text, ptr)
        moved = bool(m)
        if not m:
            m = exact.search(chunk_text)
        if not m:
            m = loose.search(chunk_text, ptr)
            moved = bool(m)
        if not m:
            m = loose.search(chunk_text)
        if m and moved:
            ptr = m.end()
        if m:
            prefix = chunk_text[:m.start()]
            n_before = len(prefix.split())
            # a match that starts INSIDE a token (e.g. after "(" or a quote) belongs to the
            # token already begun in the prefix, so it must not be counted as a new word
            mid_token = m.start() > 0 and not chunk_text[m.start() - 1].isspace()
            loc = n_before if (mid_token and n_before) else n_before + 1
        else:
            loc = None
        located.append({"category": cat, "extracted_text": text, "location": loc})
    return located


# ---------------------------------------------------------------------------
# Repeat fill-in: mentions the LLM dropped but had already extracted elsewhere
# ---------------------------------------------------------------------------
_CAT_PRIORITY = {"C_3": 3, "C_2": 2, "C_1": 1}      # on equal length: C_3 before C_2 before C_1
_LEADING = None


def _strip_leading(text):
    """Drop a leading a / an / the / hon. (articles never count for matching)."""
    import re
    return re.sub(r"^(?:the|an|a|hon\.?)\s+", "", text.strip(), flags=re.IGNORECASE)


def fill_dropped_repeats(cleaned_words, refs, min_chars=2):
    """Find mentions of already-extracted references that the LLM skipped.

    cleaned_words : the speech as a word list (the same words the chunks were cut from).
    refs          : the LLM references of this speech, each {"category","extracted_text","location"}
                    with location = 1-based word position in cleaned_words (None when not found).
                    NOT modified.
    Returns a list of NEW references {"category","extracted_text","location","source":"repeat_fill",
    "block_type":None}, ready to be appended before positions are mapped back to the original text.

    Method: take the distinct extracted texts (leading article removed), longest first (on equal
    length C_3, then C_2, then C_1). Each text claims every whole-word, case-sensitive occurrence in
    the speech that does not overlap a reference already extracted or already claimed -- so
    "Canada" is never added inside an extracted "Bank of Canada". A text the LLM labelled with
    several categories takes its most frequent one (ties: C_3 > C_2 > C_1).
    """
    import re
    from collections import Counter, defaultdict
    if not refs or not cleaned_words:
        return []
    joined = " ".join(cleaned_words)
    starts, pos = [], 0
    for w in cleaned_words:
        starts.append(pos)
        pos += len(w) + 1

    # characters already covered by the references the LLM returned
    covered = []
    for r in refs:
        text, loc = (r.get("extracted_text") or "").strip(), r.get("location")
        if not text or loc is None or not (1 <= loc <= len(starts)):
            continue
        lo = starts[loc - 1]
        window = joined[lo: lo + len(text) + 40]
        i = window.find(text)
        if i < 0:
            i = window.lower().find(text.lower())
        covered.append((lo + i, lo + i + len(text)) if i >= 0
                       else (lo, lo + len(cleaned_words[loc - 1])))

    cats = defaultdict(Counter)
    for r in refs:
        t = _strip_leading(r.get("extracted_text") or "")
        if len(t) >= min_chars and r.get("category") in _CAT_PRIORITY:
            cats[t][r["category"]] += 1
    cand = []
    for t, c in cats.items():
        best = max(c, key=lambda k: (c[k], _CAT_PRIORITY[k]))
        cand.append((t, best))
    cand.sort(key=lambda tc: (-len(tc[0]), -_CAT_PRIORITY[tc[1]], tc[0]))

    new = []
    for t, cat in cand:
        for m in re.finditer(r"(?<!\w)" + re.escape(t) + r"(?!\w)", joined):
            a, b = m.span()
            if any(a < e and b > s for s, e in covered):
                continue
            covered.append((a, b))
            new.append({"category": cat, "extracted_text": t, "location": joined.count(" ", 0, a) + 1,
                        "source": "repeat_fill", "block_type": None})
    new.sort(key=lambda x: x["location"])
    return new
