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
from common import por_preprocess as pp                        # noqa: E402
from common import usa_preprocess as up                        # noqa: E402
from common import che_preprocess as ch                        # noqa: E402
from common import tur_preprocess as tu                        # noqa: E402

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
def _preprocess_usa(text):
    out = up.strip_procedural_blocks(text)
    return {**out, "applied": "usa_noise"}


def _preprocess_portugal(text):
    out = pp.strip_procedural_blocks(text)
    return {**out, "applied": "portugal_salutation"}


def _preprocess_turkey(text):
    out = tu.strip_procedural_blocks(text)
    return {**out, "applied": "turkey_header_signature"}


def _preprocess_switzerland(text):
    out = ch.strip_procedural_blocks(text)
    return {**out, "applied": "switzerland_label_marker_splitwords"}


PREPROCESSORS = {"che": _preprocess_switzerland, "mex": _preprocess_mexico, "usa": _preprocess_usa, "por": _preprocess_portugal, "tur": _preprocess_turkey}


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
        from common.rds_read import read_rds_df
        df = read_rds_df(path, usecols=REQUIRED_COLUMNS + ["word_count"])   # usecols only applies to the fallback reader
    elif ext in (".json", ".jsonl"):
        df = pd.read_json(path, lines=(ext == ".jsonl"))
    else:
        raise ValueError(f"Unsupported input type: {ext}")
    if default_country and "country" not in df.columns:
        df["country"] = default_country                  # file has no country column
    if "date" not in df.columns and str(default_country or (df["country"].iloc[0] if len(df) else "")).lower() == "tur":
        df["date"] = None             # tur_full_corpus.rds has no speech-date column; date stays empty (only carried through to the output)
        print("[load] Turkey input has no 'date' column -> date left empty")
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

def _squeeze(text):
    """Lower-cased letters/digits of `text` only, plus the index of each of them in `text`."""
    chars, idx = [], []
    for i, ch in enumerate(text):
        if ch.isalnum():
            low = ch.lower()                      # Turkish "İ".lower() is TWO characters: keep chars and idx the same length
            chars.append(low)
            idx.extend([i] * len(low))
    return "".join(chars), idx


def _tolerant_find(chunk_text, text, start=0, squeezed=None):
    """OCR-tolerant search: find `text` in `chunk_text` ignoring stray spaces / punctuation INSIDE it
    ("Philippines" in "P hilippines", "Pocomoke City, MD" in "Pocomoke City. md").
    Only used when the verbatim search failed. The hit must start and end on a token edge and may not be
    much longer than the text (so dotted leaders / unrelated words are never bridged).
    Returns (start, end) character span or None."""
    import bisect
    target = "".join(ch.lower() for ch in text if ch.isalnum())
    if len(target) < 4:
        return None
    sq, idx = squeezed if squeezed is not None else _squeeze(chunk_text)
    pos = sq.find(target, bisect.bisect_left(idx, start))
    while pos != -1:
        a, b = idx[pos], idx[pos + len(target) - 1] + 1
        if ((a == 0 or not chunk_text[a - 1].isalnum()) and (b >= len(chunk_text) or not chunk_text[b].isalnum())
                and b - a <= 2 * len(text) + 6):
            return a, b
        pos = sq.find(target, pos + 1)
    return None


def _levenshtein_le(a, b, k):
    """True when the edit distance between a and b is <= k (banded DP, tiny strings)."""
    if abs(len(a) - len(b)) > k:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1] <= k


def _fuzzy_find(chunk_text, text, start=0, squeezed=None):
    """Last resort for references whose letters the model OCR-CORRECTED ("Cameroon" for the scanned
    "Camneroon", "Hong Kong" for "Bong Kong", "South Dakota" for "Soutb Dakota"). Compares the squeezed
    text with every window of the squeezed speech that starts at the same first letters (or ends with the
    same last letters), allowing 1 edit per 6 letters (max 2). The hit must start and end on token edges.
    Returns (start, end) or None. Only texts of >= 6 letters are tried."""
    import bisect
    target = "".join(ch.lower() for ch in text if ch.isalnum())
    n = len(target)
    if n < 6:
        return None
    k = 1 if n < 12 else 2
    sq, idx = squeezed if squeezed is not None else _squeeze(chunk_text)
    lo_pos = bisect.bisect_left(idx, start)
    anchors = {target[:3], target[-3:]}
    best = None
    for anc in anchors:
        pos = sq.find(anc, lo_pos)
        while pos != -1:
            for off in ((0, -(n - 3)) if anc == target[:3] and anc != target[-3:] else
                        (-(n - 3),) if anc == target[-3:] and anc != target[:3] else (0, -(n - 3))):
                a0 = pos + off
                if a0 < 0:
                    continue
                for ln in range(n - k, n + k + 1):
                    if a0 + ln > len(sq):
                        continue
                    if _levenshtein_le(sq[a0:a0 + ln], target, k):
                        a, b = idx[a0], idx[a0 + ln - 1] + 1
                        if ((a == 0 or not chunk_text[a - 1].isalnum())
                                and (b >= len(chunk_text) or not chunk_text[b].isalnum())
                                and b - a <= 2 * len(text) + 6):
                            if best is None or a < best[0]:
                                best = (a, b)
            pos = sq.find(anc, pos + 1)
        if best:
            break
    return best


_ART_RE_L = None


def strip_articles(text):
    """Remove a leading and/or trailing article (the / a / an) from an extracted text. The reference is
    the same one with or without it, and the gold is written without them."""
    import re
    t = (text or "").strip()
    t = re.sub(r"^(?:the|a|an)\s+", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+(?:the|a|an)$", "", t, flags=re.IGNORECASE)
    return t.strip()


def chunk_speech(cleaned, segment_starts=None, max_words=None):
    """Like api_client.split_speech_into_chunks, but a speech made of several records glued under one id
    (USA: record-ID boundaries -> `segment_starts`) is chunked one record at a time, so every record is
    processed as its own speech. Offsets stay word offsets in `cleaned`; the speech id is unchanged."""
    from common import api_client
    max_words = api_client.CHUNK_WORD_THRESHOLD if max_words is None else max_words
    words = cleaned.split()
    if not segment_starts or len(segment_starts) < 2:
        return api_client.split_speech_into_chunks(cleaned, max_words=max_words)
    bounds = list(segment_starts) + [len(words)]
    chunks = []
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            continue
        for ct, off in api_client.split_speech_into_chunks(" ".join(words[a:b]), max_words=max_words):
            chunks.append((ct, a + off))
    return chunks


def locate_references(chunk_text, refs):
    """For each LLM reference (category + extracted_text) find its 1-based word
    position INSIDE chunk_text. Matches are taken in order of appearance
    (a name mentioned twice gets two positions); the search falls back to the
    start of the chunk if the model listed references out of order.
    Leading/trailing articles ("the", "a", "an") are dropped from extracted_text first.
    Search order: verbatim (exact case) -> verbatim (any case) -> OCR-tolerant (stray spaces or
    punctuation inside the text are ignored) -> fuzzy (the model corrected an OCR misspelling). When only the tolerant search succeeds the text as it is
    WRITTEN in the speech is returned as "surface_text" (extracted_text stays the repaired form), which
    fill_dropped_repeats uses to find the other occurrences of the same broken spelling.
    Text that cannot be found at all gets location None.
    Returns [{"category","extracted_text","location"}] (+ "surface_text" for tolerant hits)."""
    import re
    located, ptr, squeezed = [], 0, None
    for ref in refs:
        text = strip_articles(ref.get("extracted_text") or "")
        cat = ref.get("category")
        m_cat = re.match(r"\s*(C_[123])\b", str(cat or ""))      # repair e.g. "C_1},{" -> "C_1"
        cat = m_cat.group(1) if m_cat else None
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
        span, surface = (m.span(), None) if m else (None, None)
        if not m:
            squeezed = squeezed or _squeeze(chunk_text)
            span = _tolerant_find(chunk_text, text, ptr, squeezed)
            moved = bool(span)
            if not span:
                span = _tolerant_find(chunk_text, text, 0, squeezed)
            if not span:
                span = _fuzzy_find(chunk_text, text, ptr, squeezed) or _fuzzy_find(chunk_text, text, 0, squeezed)
                moved = bool(span)
            if span:
                surface = chunk_text[span[0]:span[1]]
        if span and moved:
            ptr = span[1]
        if span:
            start = span[0]
            n_before = len(chunk_text[:start].split())
            # a match that starts INSIDE a token (e.g. after "(" or a quote) belongs to the
            # token already begun in the prefix, so it must not be counted as a new word
            mid_token = start > 0 and not chunk_text[start - 1].isspace()
            loc = n_before if (mid_token and n_before) else n_before + 1
        else:
            loc = None
        out = {"category": cat, "extracted_text": text, "location": loc}
        if surface:
            out["surface_text"] = surface
        located.append(out)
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
        text, loc = (r.get("surface_text") or r.get("extracted_text") or "").strip(), r.get("location")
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
    surfaces = defaultdict(set)       # clean text -> the OCR-broken spellings found for it in this speech
    for r in refs:
        t = _strip_leading(r.get("extracted_text") or "")
        if len(t) >= min_chars and r.get("category") in _CAT_PRIORITY:
            cats[t][r["category"]] += 1
            if r.get("surface_text"):
                surfaces[t].add(_strip_leading(r["surface_text"]))
    cand = []                         # (text searched for in the speech, text reported, category)
    for t, c in cats.items():
        best = max(c, key=lambda k: (c[k], _CAT_PRIORITY[k]))
        for term in {t} | surfaces[t]:
            cand.append((term, t, best))
    cand.sort(key=lambda x: (-len(x[0]), -_CAT_PRIORITY[x[2]], x[0]))

    new = []
    for term, t, cat in cand:
        for m in re.finditer(r"(?<!\w)" + re.escape(term) + r"(?!\w)", joined):
            a, b = m.span()
            if any(a < e and b > s for s, e in covered):
                continue
            covered.append((a, b))
            new.append({"category": cat, "extracted_text": t, "location": joined.count(" ", 0, a) + 1,
                        "source": "repeat_fill", "block_type": None})
    new.sort(key=lambda x: x["location"])
    return new
