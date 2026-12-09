"""
Switzerland pre-processing (same interface as tur_preprocess.py / usa_preprocess.py).  Runs BEFORE the LLM.

The Nationalrat record carries transcription format that is not something the speaker says about a place.  It is cut out of the
text and never reaches the LLM (so the prompt does not mention it):

  speaker_label   "Surname:", "Surname Firstname:", "M. Surname, rapporteur:", "Frau Surname:", "Bundesrat Surname:",
                  "Surname Firstname (R, SZ), Sprecher der Minderheit:" -- at the start of a speech and at every change of speaker
                  inside it (start of a line).  The label is removed.  Only a label that names a CANTON (the "(R, SZ)" bracket)
                  or an INSTITUTION ("rapporteur de la Commission des finances", "Erste Gruppe"; about 10 in 60,000) is returned as
                  ONE C_3 reference (source="preprocess", block_type="speaker_label"); the others hold neither,
                  so they are removed without a reference (block_type "speaker_label_plain", scoring only).
  marker          "[VS]", "[NB]", "[PAGE 654]" and similar bracketed transcript tags ("[VS]" would otherwise be read as the canton
                  Valais).  Removed, no reference.

Then (not a block, a repair of the transcription): words the transcript split with a stray space, "Bun desrat", "Bundes rat",
"Kan tone", "ein drückliches", are rejoined when the joined word is common in the corpus and one of the pieces is not a word
(vocabulary: data/che_vocab.json, built by build_che_vocab.py).  Word positions stay valid through kept_segments.
"""
import json
import re
from pathlib import Path

from common import mexico_preprocess as _mx

restore_locations = _mx.restore_locations
exclude_block_covered_references = _mx.exclude_block_covered_references

_UP = "A-ZÄÖÜÉÈÀÂÊÎÔÛÇ"
_LOW = "a-zäöüéèàâêîôûçß"
_NAME = rf"(?:[{_UP}][{_UP}{_LOW}'’\-]+|(?:de|von|van|du|di|da|la|le|del|della|zu|am|im|d'|Von|De|Du)(?= ))"
_NAMES = rf"{_NAME}(?: {_NAME}){{0,3}}"
_TITLE = r"(?:Herr|Frau|M\.|Mme|Mlle|Monsieur|Madame|Signor|Signora|Sig\.|Sig\.ra|On\.|Bundesrat|Bundesrätin|Bundespräsident(?:in)?|Präsident(?:in)?|Président(?:e)?|Conseiller fédéral|Conseillère fédérale|Consigliere federale|Consigliera federale)"
_PAREN = rf"\((?:[{_UP}][{_UP}{_LOW}.]{{0,5}}),\s*([{_UP}]{{2}})\)"
_ROLE = (r",\s*(?:Berichterstatter(?:in)?|Sprecher(?:in)?|Kommissionssprecher(?:in)?|Referent(?:in)?|Präsident(?:in)?|Bundesrat|Bundesrätin|"
         r"rapporteu(?:r|se)|porte-parole|président(?:e)?|conseiller fédéral|conseillère fédérale|consigliere federale|"
         r"relatore|relatrice|portavoce)[^:\n]{0,60}")
LABEL_RE = re.compile(
    rf"(?:(?<=\n)|^)[ \t]*(?:{_TITLE} )?{_NAMES}(?: {_PAREN})?(?:{_ROLE})?(?: {_PAREN})?(?:{_ROLE})? ?:(?=\s)", re.M)
_STOP = {"beispiel", "antrag", "ziffer", "frage", "antwort", "fazit", "artikel", "art", "ergebnis", "erstens", "zweitens", "drittens",
         "ad", "zum", "zur", "zu", "im", "beim", "bei", "nach", "vor", "der", "die", "das", "den", "dem", "le", "la", "les", "pour", "sur", "en", "au", "aux", "dans", "bemerkung", "begründung", "fall", "exemple", "question", "réponse", "article", "motion", "postulat", "interpellation"}
MARKER_RE = re.compile(r"\[(?:VS|NB|PAGE\s*\d+|Page\s*\d+)\]")


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def find_blocks(text):
    """Sorted list of (start, end, block_type) over the ORIGINAL text."""
    spans = []
    for m in LABEL_RE.finditer(text):
        s, e = m.start(), m.end()
        while s < e and text[s] in " \t":
            s += 1
        body = text[s:e]
        if not _PAREN_ANY.search(body) and not re.match(rf"{_TITLE} ", body) and "," not in body:
            first = body[:-1].strip().lower()
            if first.split()[0] in _STOP or first in _STOP or len(first) < 3:          # bare "Beispiel:" is not a speaker
                continue
        kind = "speaker_label" if (_PAREN_ANY.search(body) or _INST_ANY.search(body)) else "speaker_label_plain"
        spans.append((s, e, kind))
    for m in MARKER_RE.finditer(text):
        c = (m.start(), m.end(), "marker")
        if not any(_overlaps(c, s) for s in spans):
            spans.append(c)
    return sorted(spans)


_PAREN_ANY = re.compile(_PAREN)
# an institution named in the label ("Berichterstatter der Kommission", "rapporteur de la Commission des finances", "Erste Gruppe")
_INST_ANY = re.compile(r"\b(?:Kommission\w*|Commission\w*|commission\w*|commissione|Gruppe|groupe|gruppo|Fraktion|conférence|Konferenz|Departement|département|dipartimento|Amt)\b")
EMIT = {"speaker_label"}                                   # block types returned as a C_3 reference


# ---------------------------------------------------------------------------
# Split words: "Bun desrat" -> "Bundesrat"
# ---------------------------------------------------------------------------
_VOCAB = None
_CORE = re.compile(r"^([^\w]*)([^\W\d_]+)([^\w]*)$")


def vocab():
    global _VOCAB
    if _VOCAB is None:
        p = Path(__file__).parent / "data" / "che_vocab.json"
        _VOCAB = json.load(open(p, encoding="utf-8")) if p.exists() else {}
    return _VOCAB


def _f(w):
    return vocab().get(w.lower(), 0)


MIN_JOINED = 15      # the joined word must occur at least this often in the corpus
RATIO = 8            # ... and at least this many times more often than the rarer of its two pieces


def join_split_words(words):
    """words: list[str]. Returns (new_words, src_idx, changes); src_idx[j] = index in `words` of the first source word of new word j."""
    new, src, changes = [], [], []
    i, n = 0, len(words)
    while i < n:
        w = words[i]
        if i + 1 < n:
            x = words[i + 1]
            a_end = w.endswith("-")                                   # "Eidge- nossen": word cut at the end of a line
            ma = _CORE.match(w[:-1] if a_end else w)
            mb = _CORE.match(x)
            if ma and mb and not ma.group(3) and not mb.group(1) and len(ma.group(2)) >= 2 and len(mb.group(2)) >= 2:
                a, b = ma.group(2), mb.group(2)
                ab = a + b
                fa, fb, fab = _f(a), _f(b), _f(ab)
                ok = False
                if a_end:
                    ok = b[0].islower() and fab >= 5 and fab >= RATIO * max(1, min(fa, fb))
                else:
                    ok = fab >= MIN_JOINED and fab >= RATIO * max(1, min(fa, fb)) and (b[0].islower() or a[0].isupper() is False or True)
                    if ok and b[0].isupper():
                        ok = False                                    # never glue a capitalised word onto the previous one
                if ok:
                    new.append(ma.group(1) + ab + mb.group(3)); src.append(i)
                    changes.append((i, f"{w} {x}", new[-1], "split_word")); i += 2; continue
        new.append(w); src.append(i); i += 1
    return new, src, changes


def _remap(cleaned_text, kept_segments):
    """Applies join_split_words and keeps kept_segments valid (same logic as ocr_clean.ocr_clean_words)."""
    words = cleaned_text.split()
    new, src, changes = join_split_words(words)
    if not changes:
        return cleaned_text, kept_segments, []
    raw = []
    for st, nw in (kept_segments or [(0, len(words))]):
        raw.extend(range(st, st + nw))
    segs = []
    for j, s in enumerate(src):
        r = raw[s] if s < len(raw) else (raw[-1] if raw else s)
        if segs and segs[-1][0] + segs[-1][1] == r and (j == 0 or src[j] != src[j - 1]):
            segs[-1] = (segs[-1][0], segs[-1][1] + 1)
        else:
            segs.append((r, 1))
    return " ".join(new), segs, changes


def strip_procedural_blocks(text, join_words=True):
    """
    Returns a dict (same shape as tur_preprocess.strip_procedural_blocks):
      cleaned_text    text to send to the LLM (labels/markers removed, split words rejoined)
      blocks          C_3 reference dicts (speaker labels that name a canton), "location" = word position in the ORIGINAL speech
      kept_segments   [(orig_word_start_0based, n_words), ...] for restoring LLM word positions
      removed         every removed span with its type (for audits)
      word_joins      the rejoined words
    """
    text = str(text)
    spans = find_blocks(text)
    blocks, removed, kept_segments, kept_text, cursor = [], [], [], [], 0
    for (s, e, kind) in spans:
        if s > cursor:
            seg = text[cursor:s]
            n = len(seg.split())
            if n:
                kept_segments.append((len(text[:cursor].split()), n))
                kept_text.append(seg.strip())
        block_text = " ".join(text[s:e].split())
        loc = len(text[:s].split()) + 1
        removed.append({"text": block_text, "block_type": kind, "location": loc})
        if kind in EMIT:
            blocks.append({"extracted_text": block_text, "location": loc, "category": "C_3", "source": "preprocess", "block_type": kind})
        cursor = e
    tail = text[cursor:]
    if tail.split():
        kept_segments.append((len(text[:cursor].split()), len(tail.split())))
        kept_text.append(tail.strip())
    cleaned = " ".join(" ".join(kept_text).split())
    for i, b in enumerate(blocks, 1):
        b["reference_id"] = i
    joins = []
    if join_words:
        cleaned, kept_segments, joins = _remap(cleaned, kept_segments)
    return {"cleaned_text": cleaned, "blocks": blocks, "kept_segments": kept_segments, "removed": removed, "word_joins": joins}
