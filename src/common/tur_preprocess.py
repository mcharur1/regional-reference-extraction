"""
Turkey pre-processing (same interface as mexico_preprocess.py / usa_preprocess.py).  Runs BEFORE the LLM.

The TBMM record carries two kinds of parliamentary-procedural format that name a province but are not something the speaker
says about a place.  Both are cut out of the text, returned as ONE C_3 reference each (source="preprocess"), and never
reach the LLM (so the prompt does not mention them):

  speaker_header   "NAME SURNAME (Province) -"  at the start of a speech (94% of speeches) and at every change of speaker
                   inside a speech.  Variants: second name in brackets "ORHAN SAHIN (ORHAN SAFA SAHIN) (ANKARA) :", group
                   prefix "CHP GRUBU ADINA MUSTAFA OZYUREK (Mersin) -", role bracket after the province (kept in the text).
                   The reference is the name through the closing bracket of the province.
                   "(Devamla)" ("continuing"), "(Devam)" and any bracket that is not one of the 81 provinces are NOT headers.
  signature_list   the signers of a motion: after "arz ve talep ederiz", "arz ederiz", "teklif ederiz", "Saygilarimizla",
                   "imza sahipleri:" come the signers, either as "1 - Name (Province) 2 - Name (Province)" or as names
                   followed by their provinces ("Ali X Veli Y Gaziantep Istanbul").  The reference is the whole run, from the
                   first signer to the LAST province (a run needs at least one province, so ordinary speech is never cut).

Text is matched ASCII-folded and case-insensitively (93% of the corpus has no Turkish letters), but the reference text is copied
exactly as printed.
"""
import re

from common import mexico_preprocess as _mx

restore_locations = _mx.restore_locations
exclude_block_covered_references = _mx.exclude_block_covered_references

_TR = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosucgiosuaiuaiu")


def _fold(s):
    """Length-preserving ASCII fold + lower case (so offsets in the folded string are offsets in the original)."""
    return s.translate(_TR).lower()


PROVINCES = """adana adiyaman afyonkarahisar agri aksaray amasya ankara antalya ardahan artvin aydin balikesir bartin batman bayburt
bilecik bingol bitlis bolu burdur bursa canakkale cankiri corum denizli diyarbakir duzce edirne elazig erzincan erzurum
eskisehir gaziantep giresun gumushane hakkari hatay igdir isparta istanbul izmir kahramanmaras karabuk karaman kars
kastamonu kayseri kilis kirikkale kirklareli kirsehir kocaeli konya kutahya malatya manisa mardin mersin mugla mus nevsehir
nigde ordu osmaniye rize sakarya samsun sanliurfa siirt sinop sirnak sivas tekirdag tokat trabzon tunceli usak van yalova
yozgat zonguldak""".split()
# historical / short forms printed in the record
_ALIASES = ["icel", "afyon", "urfa", "k.maras", "maras", "gaziantep", "izmit", "mersin(icel"]
PROV = set(PROVINCES) | set(_ALIASES)
assert len(set(PROVINCES)) == 81, len(set(PROVINCES))

_L = "a-zA-ZçğıöşüÇĞİÖŞÜâîûÂÎÛ"

# ---------------------------------------------------------------------------
# A. Speaker header:  NAME (Province) -  /  NAME (NAME) (PROVINCE) :
# ---------------------------------------------------------------------------
_UP = "A-ZÇĞİÖŞÜÂÎÛ"
_NAMEWORD = rf"[{_UP}][{_UP}'’.\-]*"
HEADER_RE = re.compile(
    rf"(?<![{_L}0-9])"
    rf"((?:{_NAMEWORD} ){{0,4}}{_NAMEWORD}"                      # NAME words in capitals (2-5 words)
    rf"(?: \([{_UP}][{_UP}'’. \-]*\))?"                          # optional second name in brackets
    rf" \(\s*([{_L}.]{{2,20}})\s*\))"                            # (Province)
    rf"(?=\s*(?:\([^()]{{1,40}}\)\s*)?[:\-–—])"                  # then  -  or  :  (optionally after a role bracket)
)
_GROUP_WORDS = {"BASKAN", "BASKANI", "BASKANVEKILI", "TBMM", "TL", "MADDE", "TURKIYE", "BUYUK", "MILLET", "MECLISI"}


def _header_spans(text, folded):
    out = []
    for m in HEADER_RE.finditer(text):
        prov = _fold(m.group(2)).strip()
        if prov not in PROV:
            continue                                              # (Devamla), (Devam), role brackets ...
        start = m.start(1)
        # drop leading capitalised words that belong to the previous sentence (e.g. "... TL  MEHMET MUS (Istanbul)")
        words = text[start:m.end(1)].split(" ")
        while len(words) > 2 and _fold(words[0].strip("()")) in _fold(" ".join(_GROUP_WORDS)).split() and words[0].isupper():
            start += len(words[0]) + 1
            words = words[1:]
        out.append((start, m.end(1), "speaker_header"))
    return out


# ---------------------------------------------------------------------------
# B. Signature / signer list after a motion
# ---------------------------------------------------------------------------
TRIGGER_RE = re.compile(
    r"(?:\b(?:arz|teklif|talep|rica)\s+(?:ve\s+(?:arz|teklif|talep|rica)\s+)?ederiz\b\.?"
    r"|\bsaygilarimizla\b\.?|\bsaygilarimla\b\.?|\bimza\s+sahipleri\s*:?)"
)
_TOKEN_RE = re.compile(r"\s*(\S+)")
_STOP = set("sayin baskan baskanim bakan bakanim komisyon hukumet kabul oylariniza madde gecici onerge onergenin diger".split())
_NUM_RE = re.compile(r"^\d{1,3}[)\-.]?$")
_NAMETOK_RE = re.compile(rf"^\(?[{_UP}][{_L}'’.\-]*[,;.]?\)?$")        # Title-case word, initial ("M."), "(Mardin)", "Istanbul)"
MAX_SIGNERS_WORDS = 400


def _signature_spans(text, folded):
    out, taken_until = [], 0
    for tm in TRIGGER_RE.finditer(folded):
        if tm.start() < taken_until:
            continue
        pos, start, last_prov_end, n_prov, n_tok = tm.end(), None, None, 0, 0
        while n_tok < MAX_SIGNERS_WORDS:
            m = _TOKEN_RE.match(text, pos)
            if not m:
                break
            tok = m.group(1)
            core = _fold(tok.strip("()[],;.:"))
            if tok in ("-", "–", "—") or _NUM_RE.match(tok):
                pass                                               # list numbering / dash
            elif core in _STOP and not (core in PROV):
                break
            elif _NAMETOK_RE.match(tok):
                if start is None:
                    start = m.start(1)
                if core in PROV:
                    n_prov += 1
                    last_prov_end = m.end(1)
            elif _fold(tok) in ("ve",) and start is not None:
                pass
            else:
                break
            if start is None and (tok in ("-", "–", "—") or _NUM_RE.match(tok)):
                start = m.start(1)
            pos = m.end(1)
            n_tok += 1
        if start is not None and n_prov >= 1 and last_prov_end:
            # a closing "Saygilarimizla." right before the list belongs to the block
            s = tm.start() if _fold(tm.group(0)).startswith("saygilarim") else start
            # the list must begin straight after the trigger (only filler between)
            if len(text[tm.end():start].split()) <= 1:
                out.append((s, last_prov_end, "signature_list"))
                taken_until = last_prov_end
    return out


# ---------------------------------------------------------------------------
# B2. Signer list WITHOUT a trigger phrase (e.g. at the end of the amended article text, or after a closing quote):
#     an unbroken run of Title-case words (names, initials, provinces) with no comma inside, no "Milletvekili", and at least two provinces printed side by side.
#     Real lists of places in speech ("Agri, Ardahan, Kars") always carry commas, so they never match.
# ---------------------------------------------------------------------------
MIN_RUN_TOKENS = 5
MIN_RUN_PROVINCES = 2


def _is_name_token(tok):
    t = tok.strip("()")
    if not t or t[-1] in ",;:!?":
        return False
    if not _NAMETOK_RE.match(tok):
        return False
    core = t.rstrip(".")
    return len(core) <= 2 or any(c.islower() for c in core)           # no ALL-CAPS words (headers, headings)


def _untriggered_signature_spans(text):
    out, run = [], []

    def close():
        if len(run) >= MIN_RUN_TOKENS:
            provs = [i for i, (_, _, c) in enumerate(run) if c in PROV]
            adjacent = any(b - a == 1 for a, b in zip(provs, provs[1:]))      # signer provinces are printed side by side
            has_mp_word = any(c.startswith("milletvekil") for _, _, c in run)  # agenda titles ("X Milletvekili Ali Y'nin ...")
            if len(provs) >= MIN_RUN_PROVINCES and adjacent and not has_mp_word:
                out.append((run[0][0], run[provs[-1]][1], "signature_list"))

    for m in _TOKEN_RE.finditer(text):
        tok = m.group(1)
        core = _fold(tok.strip("()[],;.:"))
        if _is_name_token(tok) and not (core in _STOP and core not in PROV):
            run.append((m.start(1), m.end(1), core))
        else:
            close()
            run = []
    close()
    return out


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]



# ---------------------------------------------------------------------------
# C. Chair (presiding officer) turns and the session-opening block
#    The record of an MP sometimes contains the chair's own words ("BASKAN - ...").  The MP makes no claim about anything the
#    chair says, so the whole turn is cut before the LLM (block_type "chair_turn": used for scoring only, never written to the
#    production output).  The session-opening list "BASKAN: Baskan Vekili X KATIP UYELER: Name (Province), ..." is a C_3 block.
# ---------------------------------------------------------------------------
_CHAIR_RE = re.compile(r"(?<![A-Za-z\u00c0-\u017f0-9])BA[S\u015e]KAN\s*-\s")
_OTHER_LABEL_RE = re.compile(rf"\s([{_UP}]{{3,}}(?: [{_UP}.]{{2,}}){{1,5}})\s*(?:\([^)]{{2,25}}\))?\s*[-\u2013:]\s")
_SESSION_OPEN_RE = re.compile(r"BA[S\u015e]KAN\s*:\s*Ba[s\u015f]kan\s?[Vv]ekili\b.{0,300}?KATIP\s+[U\u00dc]YELER\s*:.{0,600}?(?=\s*\d?\s*BA[S\u015e]KAN\s*-\s)", re.S)


def _chair_spans(text, header_spans):
    out = []
    for m in _SESSION_OPEN_RE.finditer(text):
        out.append((m.start(), m.end(), "session_open"))
    hs = sorted(h[0] for h in header_spans)
    pos = 0
    for m in _CHAIR_RE.finditer(text):
        if m.start() < pos:
            continue                                              # inside the previous chair turn
        end = len(text)
        nxt = [h for h in hs if h > m.start()]
        if nxt:
            end = nxt[0]
        for o in _OTHER_LABEL_RE.finditer(text, m.end(), end):
            lab = _fold(o.group(1)).strip()
            if not lab.startswith("baskan") and not re.match(r"^[ivxl]+\.?$", lab):
                end = o.start(1); break                              # e.g. a minister speaking without a province
        if end > m.start():
            out.append((m.start(), end, "chair_turn")); pos = end
    return out


def find_blocks(text):
    """Sorted list of (start, end, block_type) over the ORIGINAL text. Signature lists win any overlap with a header."""
    folded = _fold(text)
    spans = []
    hdr = _header_spans(text, folded)
    for cand in _chair_spans(text, hdr) + _signature_spans(text, folded) + _untriggered_signature_spans(text) + hdr:
        if cand[1] > cand[0] and not any(_overlaps(cand, s) for s in spans):
            spans.append(cand)
    return sorted(spans)


def strip_procedural_blocks(text):
    """
    Returns a dict (same shape as mexico_preprocess.strip_procedural_blocks):
      cleaned_text    text to send to the LLM (kept segments joined by one space)
      blocks          list of C_3 reference dicts, one per removed block, "location" = word position in the ORIGINAL speech
      kept_segments   [(orig_word_start_0based, n_words), ...] for restoring LLM word positions
    """
    text = str(text)
    spans = find_blocks(text)
    blocks, kept_segments, kept_text, cursor = [], [], [], 0
    for (s, e, kind) in spans:
        if s > cursor:
            seg = text[cursor:s]
            n = len(seg.split())
            if n:
                kept_segments.append((len(text[:cursor].split()), n))
                kept_text.append(seg.strip())
        blocks.append({"extracted_text": " ".join(text[s:e].split()), "location": len(text[:s].split()) + 1,
                       "category": "C_3", "source": "preprocess", "block_type": kind})
        cursor = e
    tail = text[cursor:]
    if tail.split():
        kept_segments.append((len(text[:cursor].split()), len(tail.split())))
        kept_text.append(tail.strip())
    cleaned = " ".join(" ".join(kept_text).split())
    for i, b in enumerate(blocks, 1):
        b["reference_id"] = i
    return {"cleaned_text": cleaned, "blocks": blocks, "kept_segments": kept_segments}
