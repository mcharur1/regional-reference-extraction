"""
USA pre-processing (same interface as mexico_preprocess.py).

Congressional-Record scans carry non-speech debris that the LLM should never see:

  source_header   "[From the New York Times. Oct. 5. 1982]" -- the credit line above a
                  reprinted article (OCR variants: "[ rom the", "[From toledoblade.com.")
  record_id       "\\r\\n970103844|" -- database record-ID prefix glued to the start of each
                  paragraph/speech
  running_header  "E 5072 October 29. 1.981 CONGRESSIONAL RECORD -- Extensions of Remarks"
                  page furniture dropped into the middle of a sentence by the OCR
  page_marker     a floating "E 5063" page number

Source headers are removed and recorded as ONE C_2 reference each (the newspaper/broadcaster is
an institution; source="preprocess", like Mexico's signature blocks).  The other patterns are
pure noise and are dropped silently ("removed" lists everything cut, for auditing).  Word positions are still tracked through kept_segments so
restore_locations() works unchanged.
"""
import re

MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*"

# "[From the Washington Post. June 18. 1990]" -- tolerate a dropped/garbled first letter and
# a missing closing bracket (then stop at the date).
SOURCE_HEADER_RE = re.compile(
    r"\[\s*[A-Za-z]{0,2}\s*(?:rom|ROM)\b[^\]\[]{0,160}?\]"
    r"|\[\s*From\b[^\]\[]{0,160}?\b" + MONTHS + r"\.?\s+\d{1,2}\.?\s*,?\s*[\d.]{4,6}\s*\]?"
)

RECORD_ID_RE = re.compile(r"(?:\r?\n)?\s*\d{6,}\|")

PAGE_MARKER = r"[EHS]\s?\d{3,5}"
DATE_MARKER = MONTHS + r"\s+\d{1,2}\.?\s*,?\s*[\d.]{4,6}"
RECORD_WORD = r"(?:CONG\w*\s*)?[A-Z$]{0,6}S{1,2}\w{0,3}ONAL\s*RECORD"
RUNNING_HEADER_RE = re.compile(
    r"(?:" + PAGE_MARKER + r"\s+)?(?:" + DATE_MARKER + r"\s+)?"
    + RECORD_WORD + r"\s*[-–—]?\s*(?:Extens\w*\s+of\s+Remarks|SENATE|HOUSE(?:\s+OF\s+REPRESENTATIVES)?)"
    r"(?:\s+" + PAGE_MARKER + r")?"
)
# Page markers floating alone ("E 5063 E 5064")
PAGE_ONLY_RE = re.compile(r"(?<![\w.])" + PAGE_MARKER + r"(?:\s+" + DATE_MARKER + r")?(?![\w.])")
# Truncated header remnant: "E 5072 October 29. 1.981 CONGRE"
HEADER_REMNANT_RE = re.compile(r"(?<![\w.])" + PAGE_MARKER + r"\s+" + DATE_MARKER + r"\s+CONG\w*(?![\w.])")


# Block types recorded as references: the newspaper/broadcaster in a source header is an institution (C_2;
# it would be C_3 only if the outlet were run by the federal government), as with the Mexico signature
# blocks. Everything else removed here is pure noise and is dropped silently.
EMIT_AS_REF = {"source_header"}


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def find_blocks(text):
    """Sorted (start, end, kind) spans over the ORIGINAL text; earlier tier wins overlaps."""
    spans = []

    def add(s, e, kind):
        cand = (s, e, kind)
        if e > s and not any(_overlaps(cand, x) for x in spans):
            spans.append(cand)

    for m in SOURCE_HEADER_RE.finditer(text):
        add(m.start(), m.end(), "source_header")
    for m in RUNNING_HEADER_RE.finditer(text):
        add(m.start(), m.end(), "running_header")
    for m in HEADER_REMNANT_RE.finditer(text):
        add(m.start(), m.end(), "running_header")
    for m in PAGE_ONLY_RE.finditer(text):
        add(m.start(), m.end(), "page_marker")
    for m in RECORD_ID_RE.finditer(text):
        add(m.start(), m.end(), "record_id")
    return sorted(spans)


_SENTENCE_END = re.compile(r"[.?!:;)\"'\]\u201d-]$")


def _segment_starts(text, spans):
    """Word offsets (in the CLEANED text) where a new record starts. A record ID that follows a finished
    sentence starts a different speech glued onto this idx by the dataset; one that interrupts a sentence
    is just a page break and is not a boundary. Always begins with 0."""
    starts, cursor, n_kept = [0], 0, 0
    last_kept = ""
    for (s, e, kind) in spans:
        seg = text[cursor:s]
        if seg.split():
            n_kept += len(seg.split())
            last_kept = seg.strip()
        if kind == "record_id" and n_kept > 0 and _SENTENCE_END.search(last_kept) and n_kept != starts[-1]:
            starts.append(n_kept)
        cursor = e
    return starts


def strip_procedural_blocks(text, **_):
    """Same return shape as mexico_preprocess.strip_procedural_blocks.
    blocks = one C_2 entry per source header (source="preprocess"); other removed noise is only listed in `removed`."""
    text = str(text)
    spans = find_blocks(text)
    kept_segments, kept_text, removed, blocks = [], [], [], []
    cursor = 0
    for (s, e, kind) in spans:
        if s > cursor:
            seg = text[cursor:s]
            n = len(seg.split())
            if n:
                kept_segments.append((len(text[:cursor].split()), n))
                kept_text.append(seg.strip())
        block_text = " ".join(text[s:e].split())
        removed.append({"text": block_text, "block_type": kind, "location": len(text[:s].split()) + 1})
        if kind in EMIT_AS_REF:
            blocks.append({"extracted_text": block_text, "location": len(text[:s].split()) + 1,
                           "category": "C_2", "source": "preprocess", "block_type": kind})
        cursor = e
    tail = text[cursor:]
    if tail.split():
        kept_segments.append((len(text[:cursor].split()), len(tail.split())))
        kept_text.append(tail.strip())
    cleaned = " ".join(" ".join(kept_text).split())
    segment_starts = _segment_starts(text, spans)
    for i, b in enumerate(blocks, 1):
        b["reference_id"] = i
    return {"cleaned_text": cleaned, "blocks": blocks, "kept_segments": kept_segments, "removed": removed,
            "segment_starts": segment_starts}


def restore_locations(refs, kept_segments):
    from common import mexico_preprocess as mx
    return mx.restore_locations(refs, kept_segments)


def exclude_block_covered_references(preds, golds):
    """FOR SCORING ONLY (same idea as Mexico's helper). Each removed source header is ONE C_2 entry in the
    predictions, whereas the hand-coded gold lists the pieces inside it ("New York" in "[From the New York
    Times...]"). Block entries are dropped from the predictions and count-aware gold entries lying inside a
    block are dropped from the gold. Comparison ignores case, punctuation and spaces (OCR damage).
    Returns (preds, golds, n_gold_covered)."""
    sq = lambda x: "".join(c for c in str(x).lower() if c.isalnum())
    clean_preds, clean_golds, covered = {}, {}, 0
    for sid in map(str, preds):
        p_refs = preds.get(sid, preds.get(int(sid) if sid.isdigit() else sid, []))
        g_refs = golds.get(sid, golds.get(int(sid) if sid.isdigit() else sid, []))
        blocks = [sq(r["extracted_text"]) for r in p_refs if r.get("source") == "preprocess"]
        clean_preds[sid] = [r for r in p_refs if r.get("source") != "preprocess"]
        budget, kept = {}, []
        for g in g_refs:
            key = sq(g["extracted_text"])
            if key not in budget:
                budget[key] = sum(b.count(key) for b in blocks) if key else 0
            if budget[key] > 0:
                budget[key] -= 1
                covered += 1
            else:
                kept.append(g)
        clean_golds[sid] = kept
    return clean_preds, clean_golds, covered
