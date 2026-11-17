"""
common/por_preprocess.py

Simple, deterministic preprocessing for Portuguese plenary turns (same return shape as
mexico_preprocess.strip_procedural_blocks). Nothing is emitted as a reference: everything removed
carries no place / institution, so it is only listed in `removed`.

  1. SALUTATION  A leading "Sr. Presidente, Sr.as e Srs. Deputados," is removed.
                 Checked on the 223,315-speech corpus: the only references inside salutations are
                 institutions (Assembleia da República, Supremo Tribunal de Justiça, Tribunal
                 Constitucional ...), never places. A salutation containing one of KEEP_WORDS is left
                 untouched so those institutions are still extracted.
  2. SHORT TURN  A turn of at most MAX_SHORT_WORDS words that holds no capitalised word (apart from the
                 first word and the courtesy/title words) and no place/demonym stem is dropped entirely
                 ("Muito bem!", "Peço a palavra, Sr. Presidente.", "Queira terminar, Sr. Deputado.").
Everything else (floor-management turns with a name or place, agenda/vote announcements, bill titles,
secretary readings) is passed to the LLM unchanged.
"""

import re
import unicodedata

MAX_SHORT_WORDS = 8

_ABBR = r"(?:\b(?:Sr|Srs|Sra|Sras|Exmo|Exma|Exmos|Exmas|Dr|Dra)\.|\b[A-Z]\.)"
SALUTATION_RE = re.compile(
    r"^\s*(?:(?:Sr\.?(?:as|ª|s)?|Srs?\.?|Exm[ao]s?\.?)(?:" + _ABBR + r"|[^.,:;!?]){0,100}[,:]\s*){1,6}", re.I)

# Institution / place words that make a salutation worth keeping for the LLM.
KEEP_WORDS = re.compile(
    r"Assembleia|Tribunal|Conselho|Comiss[ãa]o|Partido|Europe|Regional|Regi[ãa]o|Portugu|A[çc]ores|"
    r"Madeira|Lisboa|Porto|Brasil|Angola|Espanha|Moçambique|C[âa]mara|Munic[ií]p|Junta|Universidade|Banco|"
    r"Governo Regional|Comunidade", re.I)

# Capitalised words that are NOT a place or institution when they appear in a short turn.
TITLE_WORDS = {
    "sr", "sra", "srs", "sras", "sr.ª", "sr.as", "srª", "exmo", "exma", "presidente", "deputado", "deputada",
    "deputados", "deputadas", "primeiro-ministro", "primeira-ministra", "ministro", "ministra", "ministros",
    "secretário", "secretária", "estado", "mesa", "senhor", "senhora", "dr", "dra", "dr.", "dra.", "membros",
    "governo", "vice-presidente", "líder", "bancada", "bancadas", "parlamentar", "parlamentares",
}
# Lowercase place/demonym stems: a short turn containing one is kept (demonyms are lowercase in Portuguese).
PLACE_STEMS = re.compile(
    r"portugu|espanh|europe|brasil|africa|africa|american|franc[eê]s|alem[ãa]|ingl[eê]s|italian|chin[eê]s|"
    r"lisbo|lisbon|portuens|alentej|algarv|a[çc]or|madeir|minho|douro|beira|trás-os|ribatej|"
    r"regi[ãa]o|regional|distrit|concelh|munic[ií]p|freguesi|cidad|vila\b|aldeia|capital|"
    r"nacion|país|paises|países|estrangeir|comunit|autarqui|autárqui|autonómic|autonomic|ilha|insular|"
    r"moçambic|angol|cabo-verd|cabo verd|timor|guin[eé]|macau|goa\b|brux|bruxelas|nato|onu\b|ue\b|"
    r"ministério|ministerio|tribunal|assembleia|parlamento|banco|universidad|escola|hospital|câmara|camara|junta",
    re.I)


def _words(text):
    return text.split()


def _salutation_span(text):
    m = SALUTATION_RE.match(text)
    if not m:
        return None
    s = m.group(0)
    if KEEP_WORDS.search(s):
        return None
    return (0, m.end())


def _is_droppable_short(text):
    words = _words(text)
    if not words or len(words) > MAX_SHORT_WORDS:
        return False
    if PLACE_STEMS.search(text):
        return False
    for i, w in enumerate(words):
        core = w.strip(".,;:!?()\"'«»—-–…")
        if not core:
            continue
        if i > 0 and core[0].isupper() and core.lower() not in TITLE_WORDS:
            return False
        if re.search(r"\d", core):
            return False
    return True


def strip_procedural_blocks(text, **_):
    text = str(text)
    removed = []
    n_total = len(text.split())
    span = _salutation_span(text)
    start = 0
    if span:
        s, e = span
        removed.append({"text": " ".join(text[s:e].split()), "block_type": "salutation", "location": 1})
        start = e
    rest = text[start:]
    kept_segments = []
    cleaned = " ".join(rest.split())
    if span and cleaned:
        kept_segments = [(len(text[:start].split()), len(cleaned.split()))]
    elif not span and cleaned:
        kept_segments = [(0, len(cleaned.split()))]
    if cleaned and _is_droppable_short(cleaned):
        removed.append({"text": cleaned, "block_type": "short_turn",
                        "location": len(text[:start].split()) + 1})
        cleaned, kept_segments = "", []
    return {"cleaned_text": cleaned, "blocks": [], "kept_segments": kept_segments, "removed": removed}
