"""
common/mexico_preprocess.py

Deterministic removal of procedural boilerplate from Mexican parliamentary
speeches BEFORE they reach the LLM. Everything removed is recorded as a C_3
reference (so nothing is silently lost) and the remaining text is what the
model sees.

What gets removed (all of it is document formatting, never a substantive
claim about a place):

  A0. ESCUDO BLOCK         «Escudo[ Nacional ...]. <anything> Presente(s)   (one C_3 block)
  A. OPENING + ADDRESSEE   «Escudo Nacional ... . [office] . [addressee] . Presente(s).
                           (also «Escudo.  /  «[Office]. [addressee]. Presente.)
  B. LETTERHEAD ONLY       «Escudo Nacional ... . [short header lines]   (no addressee)
  B2. INSTITUTION LETTERHEAD  «Tribunal Superior de Justicia de Campeche.  (no Escudo, with or without Presente)
  A2. INSTITUTION BLOCK    «[institution]. ... Presente(s)  (period optional)
  C. CLOSING               Atentamente [place, date ...] everything up to the next « (or end of speech)
  D. ROUTING LINE (opt.)   Se turna a la Comisión de X, para su conocimiento.
  E. DIVIDERS (silent)     ———— o ————  (removed, not recorded -- no content)

Key design facts, all verified against the 6,530-speech CSV and the raw sample:
  * One speech often contains SEVERAL back-to-back documents, so every
    pattern is applied globally, not just once at the start.
  * « and » are frequently unbalanced (the speech is cut mid-document), so
    blocks are bounded by length and by the next « -- never by pairing.
  * The cp1252 em-dash arrives as U+0097; it is treated as a dash.
  * "Presente(s)" and "Atentamente" are matched ONLY in their capitalised,
    boundary-anchored form. Case-insensitive matching also hits ordinary
    words ("aquí presentes", "las que presente", "solicitamos a usted,
    atentamente, ...") and would delete real speech text.
"""

import re
import unicodedata

DASH = "\u0097\u2014\u2013\\-"        # cp1252 em dash (U+0097), em dash, en dash, hyphen (escaped for use inside [...])
CAP = "A-ZÁÉÍÓÚÑ"

# End of an addressee block: capitalised "Presente"/"Presentes", followed by a
# period, OR (no punctuation) by a capital letter / opening quote / "Asunto", OR
# by the end of the text. Lowercase "presente(s)" is never matched.
PRESENTE_END = (
    r"\bPresentes?\b(?:\s*\.|(?=\s+(?:[%s¿¡«\"“]|Asunto\b)|\s*$))" % CAP
)
# Some headers have no "Presente" at all; "Asunto:" then ends the block. The word
# "Asunto:" itself belongs to the block; the subject text after it goes to the LLM.
ASUNTO_START = r"\bAsunto\s*:[ \t]*"

# Maximum characters a single header/addressee or closing block may span.
# Calibrate on the full corpus (distance from « to "Presente.") before
# raising these; they exist so a stray match can never swallow a speech.
MAX_OPENING_CHARS = 600
MAX_CLOSING_CHARS = 500
MAX_HEADER_FRAGMENTS = 4

# ---------------------------------------------------------------------------
# A. Opening block ending in the addressee line "Presente(s)."
#    Starts at a document opener « (or the very start of the text, for
#    documents whose « was cut off) and may not cross another « or ».
# ---------------------------------------------------------------------------
OPENING_ADDRESSEE_RE = re.compile(
    r"«"
    r"[^«»]{0,%d}?"
    r"[.%s]\s{0,3}"
    r"Presentes?(?:\s*\.|\s+(?=[%s¿¡]))" % (MAX_OPENING_CHARS, DASH, CAP)
)
# Same block when its « was cut off (the speech starts mid-document). Only
# accepted within the first MAX_UNMARKED_OPENING_CHARS of the text, so a
# capitalised "Presente." deep inside a speech can never trigger it.
MAX_UNMARKED_OPENING_CHARS = 300
OPENING_UNMARKED_RE = re.compile(
    r"^\s*(?:[^«»]{0,%d}?[.%s]\s{0,3})?Presentes?\s*\." % (MAX_UNMARKED_OPENING_CHARS, DASH)
)

# ---------------------------------------------------------------------------
# A0. ESCUDO BLOCK: everything from «Escudo Nacional de los Estados Unidos
#     Mexicanos|de México.  (or the short form «Escudo.) up to and including the
#     first capitalised "Presente(s)" (period optional, see PRESENTE_END), or up
#     to just before "Asunto:" if that comes first. ONE C_3 reference, removed
#     from the speech. It may not cross a closing » or the start of another
#     «Escudo (a different document) and is capped at MAX_ESCUDO_BLOCK_CHARS so a
#     missing terminator can never swallow a speech.
# ---------------------------------------------------------------------------
MAX_ESCUDO_BLOCK_CHARS = 800
ESCUDO_BLOCK_RE = re.compile(
    r"«\s*Escudo(?:\s+Nacional\s+de\s+los\s+Estados\s+Unidos\s+(?:Mexicanos|de\s+M[eé]xico))?\s*\."
    r"(?:(?!«\s*Escudo)[^»]){0,%d}?"
    r"(?:%s|%s)" % (MAX_ESCUDO_BLOCK_CHARS, PRESENTE_END, ASUNTO_START)
)

# ---------------------------------------------------------------------------
# B. Letterhead with NO addressee line: «Escudo[ Nacional de los Estados Unidos
#    Mexicanos]. followed by SHORT header lines (institution names,
#    "Bicentenario de la Independencia.", "LXII Legislatura.", "México, DF.").
#    Deliberately conservative: a header line must be <= 6 words, start with a
#    capital/digit and contain no sentence connectors. The first line that
#    fails ends the block, so the document title / body is never consumed.
#    Anything not stripped here is still handled by the prompt's C_3 rules.
# ---------------------------------------------------------------------------
LETTERHEAD_START_RE = re.compile(
    r"«\s*Escudo(?:\s+Nacional\s+de\s+los\s+Estados\s+Unidos\s+(?:Mexicanos|de\s+M[eé]xico))?\s*\."
)
_CONNECTORS = re.compile(
    r"\b(?:que|se|con|por|para|del\s+que|mediante|relativo|relativa|exhorta|presenta|informa)\b", re.I
)
MAX_HEADER_FRAGMENT_WORDS = 6
MAX_ADDRESSEE_WORDS = 60


def _fold(w):
    return "".join(c for c in unicodedata.normalize("NFD", w.lower()) if unicodedata.category(c) != "Mn")


# A period after a single letter ("Ernesto H.", "D.G.P.L.") or after one of these
# abbreviations is NOT the end of a sentence.
_ABBREVIATIONS = {_fold(w) for w in (
    "Dr Dra Lic Licda Mtro Mtra Ing Arq Prof Sr Sra Srta Gral Dip Sen Hon Gob Pdte Av Col Núm Num Tel Ext"
).split()}


def _sentence_end(text, pos, limit=400):
    """Offset just past the next sentence-ending period at/after `pos`, skipping
    initials and abbreviations. None if « or » comes first or no period within `limit`."""
    stop = min(len(text), pos + limit)
    for i in range(pos, stop):
        ch = text[i]
        if ch in "«»":
            return None
        if ch == ".":
            tok = re.search(r"([^\W\d_]+)$", text[pos:i])
            word = tok.group(1) if tok else ""
            if len(word) == 1 or _fold(word) in _ABBREVIATIONS:
                continue                       # initial / abbreviation, keep going
            return i + 1
    return None


_HEADER_START_RE = re.compile(r"[\s%s]*(?=[%s0-9])" % (DASH, CAP))


def _letterhead_span(text, end):
    """Extends a letterhead that currently ends at offset `end` over any
    further short header lines; returns the final end offset."""
    for _ in range(MAX_HEADER_FRAGMENTS):
        m = _HEADER_START_RE.match(text, end)
        if not m:
            break
        e = _sentence_end(text, m.end(), 300)
        if e is None:
            break
        frag = text[m.end():e - 1]
        if len(frag.split()) > MAX_HEADER_FRAGMENT_WORDS or _CONNECTORS.search(frag):
            break
        end = e
    return end


def _addressee_span(text, end):
    """If the text right after a letterhead starts with an addressee title
    (Dr., Maestro, Diputado, ...), consume that whole sentence -- the addressee
    line of an office with no "Presente"/"Asunto". Returns the new end offset."""
    if _ADDRESSEE_TITLE_RE.match(text, end):
        e = _sentence_end(text, end, 500)
        if e is not None and len(text[end:e].split()) <= MAX_ADDRESSEE_WORDS:
            return e
    return end


# ---------------------------------------------------------------------------
# B2. Letterhead that names the ISSUING INSTITUTION instead of the Escudo:
#     «Tribunal Superior de Justicia de Campeche.   «Instituto Electoral del
#     Estado de Guanajuato.   (with or without a following "Presente").
#     « also opens document TITLES that must never be stripped
#     («Dictamen de la Comisión..., «Acta de la sesión..., «Iniciativa...), so a
#     line only counts as a letterhead when ALL of these hold:
#       1. its first word is an institution noun (INSTITUTION_HEADS below),
#       2. it is 2-14 words with no verb-like word (que, se, informa, ...),
#       3. it is followed by an original line break (period + 2+ spaces or a
#          dash, or just 2+ spaces / a dash) OR directly by an addressee title
#          (Diputado, Senador, Presidente, Secretarios, ...) -- a sentence in
#          running text is neither.
#     Only the institution line(s) are stripped; the addressee line that
#     follows is left to Tier A (when "Presente" follows) or to the LLM.
#     Extend INSTITUTION_HEADS as you meet new ones; an unlisted institution is
#     simply left to the LLM, never wrongly stripped.
# ---------------------------------------------------------------------------
INSTITUTION_HEADS = {_fold(w) for w in (
    "Instituto Congreso Consejería Comisión Secretaría Gobierno Auditoría Universidad Tribunal Banco "
    "Financiera Despacho Embajada Senado Cámara Poder Procuraduría Fiscalía Suprema Junta Presidencia "
    "Oficina Dirección Coordinación Unidad Comité Consejo Asamblea Legislatura Ayuntamiento Municipio "
    "Servicio Sistema Agencia Administración Subsecretaría Jefatura Defensoría Tesorería Contraloría "
    "Órgano Delegación Colegio Academia Hospital Fondo Fideicomiso Corte Gubernatura"
).split()}
MAX_INSTITUTION_LINE_WORDS = 14
_AFTER_OPENER_RE = re.compile(r"«\s*(?:De(?:l)?\s+(?:(?:la|el|los|las)\s+)?)?")
_LINE_END_RE = re.compile(r"\.|[\u0097\u2014]|\s{2,}")
_LINE_BREAK_AFTER_RE = re.compile(r"\s{2,}|[\u0097\u2014]")
# Older documents separate the letterhead from the addressee with a single
# space, which looks like an ordinary sentence boundary. A capitalised
# addressee title right after the period is the other reliable signal.
_ADDRESSEE_TITLE_RE = re.compile(
    r"\s*(?:Diputad[oa]s?|Senador(?:a|es)?|Presidente|Presidenta|Secretari[oa]s?|Licenciad[oa]|Lic|"
    r"Maestr[oa]|Mtr[oa]|Doctor(?:a)?|Dra|Dr|Ing|Arq|Prof|Ciudadan[oa]s?|Honorable|Excelent[ií]simo|Comisionad[oa]|"
    r"Pleno|Integrantes|Titular|Gobernador(?:a)?|Director(?:a)?|Fiscal|Magistrad[oa]s?|Ministr[oa]s?|"
    r"Embajador(?:a)?)\b"
)
_VERBISH = re.compile(
    r"\b(?:que|se|es|fue|ser[aá]|informa|inform[oó]|exhorta|presenta|solicita|remite|comunica|hace|ha|han)\b", re.I
)


# A2. INSTITUTION BLOCK: «<institution>. ... Presente(s)  (period optional) or up
#     to just before "Asunto:". Starts with any « whose first word is an
#     institution noun (INSTITUTION_HEADS: Secretaría, Gobierno, Congreso,
#     Comisión, Consejería, Instituto, ...). No « or » may occur inside.
MAX_INSTITUTION_BLOCK_CHARS = 700
_INSTITUTION_BLOCK_BODY_RE = re.compile(
    r"[^«»]{0,%d}?(?:%s|%s)" % (MAX_INSTITUTION_BLOCK_CHARS, PRESENTE_END, ASUNTO_START)
)


def _institution_block_span(text, start):
    """End offset of an institution letterhead + addressee block opening at the
    « at `start`, or None."""
    pre = _AFTER_OPENER_RE.match(text, start)
    first = re.match(r"[^\W\d_]+", text[pre.end():])
    if not first or _fold(first.group(0)) not in INSTITUTION_HEADS:
        return None
    m = _INSTITUTION_BLOCK_BODY_RE.match(text, pre.end())
    return m.end() if m and m.end() > pre.end() else None


def _institution_letterhead_span(text, start):
    """End offset of an institution-name letterhead beginning at the « at
    `start`, or None if the line does not qualify."""
    pre = _AFTER_OPENER_RE.match(text, start)
    body_start = pre.end()
    first = re.match(r"[^\W\d_]+", text[body_start:])
    if not first or _fold(first.group(0)) not in INSTITUTION_HEADS:
        return None
    e = _LINE_END_RE.search(text, body_start)
    if not e:
        return None
    frag = text[body_start:e.start()]
    n_words = len(frag.split())
    if not (2 <= n_words <= MAX_INSTITUTION_LINE_WORDS) or _VERBISH.search(frag):
        return None
    if e.group(0) == ".":
        if not (_LINE_BREAK_AFTER_RE.match(text, e.end()) or _ADDRESSEE_TITLE_RE.match(text, e.end())):
            return None                      # plain running text, not a letterhead line
        end = e.end()
    else:
        end = e.start()                      # line ended by a dash or a double space
    return _letterhead_span(text, end)


# ---------------------------------------------------------------------------
# C. Closing block. "Atentamente" must be capitalised and followed by a place,
#    date, name or bracket -- never a lowercase verb (adverb use). EVERYTHING
#    after it is one C_3 string up to (not including) the next « in the SAME
#    speech, or to the end of the text. A » does NOT end the block (» is
#    unreliable; the signature text can continue past it). The next « opens a
#    new document and is handled by the opening tiers; text in between that is
#    not part of any block goes to the LLM when it has more than 3 words.
#    NOTE: if a speech has "Atentamente" and no later «, the whole remainder is
#    removed.
# ---------------------------------------------------------------------------
_ATENTAMENTE = r"\bAtentamente\b(?=[\s%s:.,]*[%s«(»]|\s*$)" % (DASH, CAP)

CLOSING_RE = re.compile(_ATENTAMENTE + r"[^«]*")

# ---------------------------------------------------------------------------
# D. Routing line (optional): "Se turna a la Comisión de Salud, para su conocimiento."
# ---------------------------------------------------------------------------
ROUTING_RE = re.compile(
    r"(?:(?<=»)|(?<=\.)|(?<=\s)|^)\s*"
    r"(?:Se\s+turnan?|Túrnese|Túrnense|Turnese|Remítase|Remítanse|Remitase|Se\s+remiten?)\s+a\s+(?:la|las|el|los)\b"
    r"[^.«»]{0,300}\."
)

# ---------------------------------------------------------------------------
# E. Divider lines made of dashes: removed silently
# ---------------------------------------------------------------------------
DIVIDER_RE = re.compile(r"[%s]{3,}(?:\s*[oO]\s*[%s]{3,})?" % (DASH, DASH))


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def find_blocks(text, strip_routing=False):
    """Returns a sorted list of (start, end, block_type) over the ORIGINAL text.
    Tier priority: A0 > A2 > A > C > B > B2 > D (an earlier tier wins any overlap)."""
    spans = []

    def add(start, end, kind):
        cand = (start, end, kind)
        if end > start and not any(_overlaps(cand, s) for s in spans):
            spans.append(cand)

    for m in ESCUDO_BLOCK_RE.finditer(text):
        add(m.start(), m.end(), "escudo_block")
    for m in re.finditer("«", text):
        end = _institution_block_span(text, m.start())
        if end:
            add(m.start(), end, "institution_block")
    for m in OPENING_ADDRESSEE_RE.finditer(text):
        add(m.start(), m.end(), "opening_addressee")
    m = OPENING_UNMARKED_RE.match(text)
    if m:
        add(m.start(), m.end(), "opening_addressee")
    for m in CLOSING_RE.finditer(text):
        add(m.start(), m.end(), "closing")
    for m in LETTERHEAD_START_RE.finditer(text):
        add(m.start(), _addressee_span(text, _letterhead_span(text, m.end())), "letterhead")
    for m in re.finditer("«", text):
        end = _institution_letterhead_span(text, m.start())
        if end:
            add(m.start(), end, "letterhead_institution")
    if strip_routing:
        for m in ROUTING_RE.finditer(text):
            add(m.start(), m.end(), "routing")

    return sorted(spans)


def strip_procedural_blocks(text, strip_routing=False):
    """
    Returns a dict:
      cleaned_text    text to send to the LLM (kept segments joined by one space)
      blocks          list of C_3 reference dicts, one per removed block, with
                      "location" = word position in the ORIGINAL speech
      kept_segments   [(orig_word_start_0based, n_words), ...] for restoring
                      LLM word positions to original coordinates
    """
    text = str(text)
    spans = find_blocks(text, strip_routing=strip_routing)

    blocks, kept_segments, kept_text = [], [], []
    cursor = 0
    for (s, e, kind) in spans:
        if s > cursor:
            seg = text[cursor:s]
            n = len(seg.split())
            if n:
                kept_segments.append((len(text[:cursor].split()), n))
                kept_text.append(seg.strip())
        block_text = " ".join(text[s:e].split())
        blocks.append({
            "extracted_text": block_text,
            "location": len(text[:s].split()) + 1,
            "category": "C_3",
            "source": "preprocess",
            "block_type": kind,
        })
        cursor = e
    tail = text[cursor:]
    if tail.split():
        kept_segments.append((len(text[:cursor].split()), len(tail.split())))
        kept_text.append(tail.strip())

    cleaned = " ".join(kept_text)
    cleaned = DIVIDER_RE.sub(" ", cleaned)           # silent noise removal
    cleaned = " ".join(cleaned.split())

    for i, b in enumerate(blocks, 1):
        b["reference_id"] = i
    return {"cleaned_text": cleaned, "blocks": blocks, "kept_segments": kept_segments}


def restore_locations(refs, kept_segments):
    """Maps word positions the LLM reported (relative to cleaned_text) back to
    positions in the ORIGINAL speech. Accurate to +/-1 word at block edges."""
    for ref in refs:
        loc = ref.get("location")
        if not isinstance(loc, int) or loc < 1:
            continue
        remaining = loc - 1
        for orig_start, n in kept_segments:
            if remaining < n:
                ref["location"] = orig_start + remaining + 1
                break
            remaining -= n
    return refs


def exclude_block_covered_references(preds, golds):
    """
    FOR SCORING ONLY. Each removed block is stored in the predictions as ONE
    long C_3 entry (source == "preprocess"), whereas the hand-coded gold lists
    the individual references inside it ("México, DF", "Cámara de Senadores"...).
    Comparing those directly would show the block as a false positive and the
    gold entries as misses. This helper puts both sides on equal footing:
      * predictions: the block-level entries are dropped,
      * gold: references that sit inside a removed block are dropped -- COUNT
        AWARE, so if "Cámara de Diputados" is in the gold twice and only one
        of those occurrences lies inside a block, only one is dropped and the
        body occurrence is still scored against the LLM.
    Returns (preds, golds, n_gold_covered).
    """
    norm = lambda x: " ".join(str(x).lower().split())
    clean_preds, clean_golds, covered = {}, {}, 0
    for sid in map(str, preds):                        # only speeches that were actually run
        p_refs = preds.get(sid, preds.get(int(sid) if sid.isdigit() else sid, []))
        g_refs = golds.get(sid, golds.get(int(sid) if sid.isdigit() else sid, []))
        block_texts = [norm(r["extracted_text"]) for r in p_refs if r.get("source") == "preprocess"]
        clean_preds[sid] = [r for r in p_refs if r.get("source") != "preprocess"]

        budget = {}                                    # occurrences of each gold text inside blocks
        for g in g_refs:
            key = norm(g["extracted_text"])
            if key not in budget:
                budget[key] = sum(bt.count(key) for bt in block_texts)
        kept = []
        for g in g_refs:
            key = norm(g["extracted_text"])
            if budget.get(key, 0) > 0:
                budget[key] -= 1
                covered += 1
            else:
                kept.append(g)
        clean_golds[sid] = kept
    return clean_preds, clean_golds, covered