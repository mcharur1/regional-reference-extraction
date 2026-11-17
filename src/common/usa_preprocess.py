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

Source headers are removed and recorded as ONE C_3 reference each (a credit line inserted into the record is
parliamentary procedural format, not a mention by the speaker; source="preprocess", like Mexico's signature blocks).  The other patterns are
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


# Block types recorded as references: a source header is a credit line inserted into the record = parliamentary
# procedural format, so it is ALWAYS C_3 (decided by context, not by the outlet), as with the Mexico signature
# blocks. Everything else removed here is pure noise and is dropped silently.
EMIT_AS_REF = {"source_header", "procedural_insertion", "member_phrase"}
MEMBER_PASS = True        # set False to leave Member phrases to the LLM



try:
    from common import gazetteer_usa as _gz
except ImportError:                       # run as a script
    import gazetteer_usa as _gz

# ---- MEMBER PHRASE PASS --------------------------------------------------------------------------------------------
# A Member of Congress named WITH a place ("the gentleman from Montana", "my friend from Vermont", "Mr. KELLER of Idaho")
# is ALWAYS one whole C_3 reference.  Python finds it before the LLM sees the text, records it as one C_3 reference
# (source="member_pass") and removes it from the text sent to the LLM, so the state can never come back alone as C_1.
# Only high-precision forms are matched; anything else is left to the LLM and its prompt rules.
_STATES = sorted([x.replace("_", " ") for x in _gz.STATES] + ["Puerto Rico", "Guam", "American Samoa", "Virgin Islands", "District of Columbia",
                                                               "Northern Mariana Islands", "Northern Marianas"], key=len, reverse=True)
_ST = "(?:" + "|".join(re.escape(x) for x in _STATES) + ")"
_PLACE = (r"(?:(?:the\s+)?(?:[A-Za-z]+(?:-[A-Za-z]+)?\s+(?:Congressional\s+)?District\s+of\s+)?(?:the\s+)?(?:great\s+)?"
          r"(?:(?:State|Commonwealth|Territory)\s+of\s+)?" + _ST + r")")
_MOD = r"(?:(?:my|our|distinguished|honorable|able|good|dear|esteemed|fine|senior|junior|great|learned|ranking|new)\s+)*"
_DET = r"(?:(?:the|my|our|distinguished|honorable|able|good|dear|senior|junior)\s+)"
_TAIL = r"(?:,?\s+(?:Mr|Mrs|Ms)\.\s+(?-i:[A-Z][A-Za-z'\u2019-]+)(?:\s+(?-i:[A-Z][A-Za-z'\u2019-]+)){0,2})?"
_NOUN_FREE = r"(?:gentlemen|gentleman|gentlewomen|gentlewoman|gentlelady|gentleladies|ladies|lady|Senators?)"
_NOUN_DET = r"(?:Representatives?|Delegates?|Members?|colleagues?|Congressm[ae]n|Congresswom[ae]n)"
_FRIEND = r"(?:friends?)"
_CONJ = r"(?:\s+and\s+(?:colleague|friend|neighbor)s?)?"
MEMBER_RE = re.compile(
    r"(?:the\s+)?(?P<p>(?:" + _MOD + _NOUN_FREE + r"|" + _DET + _MOD + _NOUN_DET + r"|(?:my|our)\s+" + _MOD + _FRIEND + r")" + _CONJ +
    r"\s+(?:from|of|for)\s+" + _PLACE + _TAIL + r")\b", re.I)
_NAME = r"(?-i:[A-Z][A-Za-z'’-]+|[A-Z]{2,})"
MEMBER_NAME_RE = re.compile(r"(?P<p>(?:Mr|Mrs|Ms|Senator|Representative|Congressman|Congresswoman|Delegate)\.?\s+(?:" + _NAME + r"\s+){1,3}?of\s+" + _PLACE + r")\b", re.I)

# ---- PROCEDURAL INSERTIONS -----------------------------------------------------------------------------------------
# bracketed bill / report / law / roll-call references and speaker tags: parliamentary format, not a mention by the speaker.
_BILL = r"(?:H\.?\s?R\.?|S\.?|H\.?\s?J\.?\s?Res\.?|S\.?\s?J\.?\s?Res\.?|H\.?\s?Con\.?\s?Res\.?|S\.?\s?Con\.?\s?Res\.?|H\.?\s?Res\.?|S\.?\s?Res\.?)"
PROC_INSERT_RE = re.compile(
    r"[\(\[]\s*" + _BILL + r"\s*\d+[A-Za-z]?\s*[\)\]]"
    r"|[\(\[]\s*(?:Rept?\.?|Report)\s*(?:No\.?)?\s*\d[\d\-]*\s*[\)\]]"
    r"|[\(\[]\s*Public\s+Law\s+\d+[\-\d]*\s*[\)\]]"
    r"|[\(\[]\s*\d+\s*U\.?\s?S\.?\s?C\.?\s*[\d§a-z\(\)\- ]*[\)\]]"
    r"|[\(\[]\s*\d+\s*Stat\.?\s*\d+\s*[\)\]]"
    r"|\[\s*Roll\s+(?:Call\s+)?No\.?\s*\d+\s*\]"
    r"|[\(\[]\s*(?:The\s+)?(?:Chairman|Chairwoman|Speaker|Acting\s+Chairman|Mr\.|Mrs\.|Ms\.)(?:\s+[A-Z][A-Za-z'’-]+){0,2}\s*[\)\]]"
    # --- unbracketed precedent / bill citations; each needs a NUMBER so it cannot swallow a real place or institution ---
    r"|\bChapter\s+\d+\.?\s*,?\s*Section\s+\d+\.\d+\s*:?"                          # "Chapter 28. section 19.1:"
    r"|\bSection\s+\d+\.\d+\s*:"                                                       # "section 19.3:"
    r"|\b(?:House|Senate)\s+(?:Joint\s+|Concurrent\s+)?Resolution\s+\d+\b"            # "House Joint Resolution 3"
    r"|\bRule\s+[IVXL]+\.?\s*,?\s*Sections?\s+\d+(?:\.\d+)?\.?"                      # "Rule XXVIII. Section 912."
    r"|\bProcedure\s+in\s+the\s+House\.?(?=\s+\d+(?:st|nd|rd|th)\s+Congress)", re.I)       # heading of a precedent citation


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
    for m in PROC_INSERT_RE.finditer(text):
        add(m.start(), m.end(), "procedural_insertion")
    if MEMBER_PASS:
        for rx in (MEMBER_RE, MEMBER_NAME_RE):
            for m in rx.finditer(text):
                add(m.start("p"), m.end("p"), "member_phrase")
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


OCR_CLEAN = True      # set False to send the text exactly as scanned


def strip_procedural_blocks(text, **_):
    """Same return shape as mexico_preprocess.strip_procedural_blocks.
    blocks = one C_3 entry per source header (source="preprocess"); other removed noise is only listed in `removed`."""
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
        if kind == "member_phrase":
            block_text = re.sub(r"^the\s+", "", block_text, flags=re.I)
        removed.append({"text": block_text, "block_type": kind, "location": len(text[:s].split()) + 1})
        if kind in EMIT_AS_REF:
            blocks.append({"extracted_text": block_text, "location": len(text[:s].split()) + 1,
                           "category": "C_3", "source": "member_pass" if kind == "member_phrase" else "preprocess", "block_type": kind})
        cursor = e
    tail = text[cursor:]
    if tail.split():
        kept_segments.append((len(text[:cursor].split()), len(tail.split())))
        kept_text.append(tail.strip())
    cleaned = " ".join(" ".join(kept_text).split())
    segment_starts = _segment_starts(text, spans)
    for i, b in enumerate(blocks, 1):
        b["reference_id"] = i
    ocr_changes = []
    if OCR_CLEAN:                       # general OCR repair BEFORE the text goes to the LLM (word map keeps positions valid)
        from common import ocr_clean as oc
        r = oc.ocr_clean_words(cleaned, kept_segments, segment_starts)
        cleaned, kept_segments, segment_starts, ocr_changes = r["cleaned_text"], r["kept_segments"], r["segment_starts"], r["changes"]
    return {"cleaned_text": cleaned, "blocks": blocks, "kept_segments": kept_segments, "removed": removed,
            "segment_starts": segment_starts, "ocr_changes": ocr_changes}


def restore_locations(refs, kept_segments):
    from common import mexico_preprocess as mx
    return mx.restore_locations(refs, kept_segments)


def exclude_block_covered_references(preds, golds):
    """FOR SCORING ONLY (same idea as Mexico's helper). Each removed source header is ONE C_3 entry in the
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
