"""USA recall pass (Python, deterministic): add C_1 mentions of countries, states, large cities and demonyms that the
LLM never extracted in a speech.  It uses only the generic lists in gazetteer_usa.py (all 50 states, ~190 countries,
~150 large cities, demonym forms built by rule) -- nothing is taken from the validation speeches.

It only ADDS a mention when it is safe:
  * capitalised exactly as in the list, whole word, not inside a reference the LLM already returned
  * not part of a longer name: followed by a capitalised word ("American Legion", "Texas Instruments"), or
    preceded by an institution noun / "<Capitalised> of" ("University of Texas", "Bank of America")
  * a demonym that is also a language is skipped when the words around it show a language use
  * ambiguous names are skipped (Washington = state or federal government; people's names like Lincoln, Jordan)
"""
import re
try:
    from common import gazetteer_usa as gz
except ImportError:
    import gazetteer_usa as gz

AMBIGUOUS = {"Washington", "Lincoln", "Austin", "Charlotte", "Jackson", "Madison", "Jordan", "Chad", "Victoria", "Florence", "Columbia",
             "Orange", "Mobile", "Reading", "Eugene", "Jersey", "Guinea", "Niger", "Turkey", "Georgia", "Mercer", "Marshall", "Hamilton", "Warren"}
INST_NOUNS = {"university", "college", "bank", "department", "council", "committee", "board", "court", "church", "hospital", "association",
              "corporation", "company", "institute", "commission", "senate", "house", "school", "society", "union", "party", "club", "fund"}
_terms = None


def terms():
    global _terms
    if _terms is None:
        t = set()
        for lst in (gz.COUNTRIES, gz.STATES, gz.CITIES):
            for x in lst:
                t.add(x.replace("_", " "))
        t |= set(gz.demonym_forms())
        t |= {"United States", "U.S.", "America", "Americas", "Americans", "American", "Americas'"}
        t = {x for x in t if x not in AMBIGUOUS and len(x) >= 3}
        _terms = sorted(t, key=lambda s: (-len(s), s))
    return _terms


def _re():
    return re.compile(r"(?<![\w.])(" + "|".join(re.escape(x) for x in terms()) + r")(?:['’]s?|s)?(?![\w])")


_RX = None


def gazetteer_fill(cleaned_words, refs):
    """refs: the references already found (LLM + repeat fill), each {"category","extracted_text","location"} (location = 1-based
    word position in cleaned_words).  Returns NEW C_1 references, source="gazetteer_fill"."""
    global _RX
    if not cleaned_words:
        return []
    if _RX is None:
        _RX = _re()
    joined = " ".join(cleaned_words)
    starts, pos = [], 0
    for w in cleaned_words:
        starts.append(pos); pos += len(w) + 1
    covered = []
    for r in refs:
        text, loc = (r.get("surface_text") or r.get("extracted_text") or "").strip(), r.get("location")
        if not text or loc is None or not (1 <= loc <= len(starts)):
            continue
        lo = starts[loc - 1]; window = joined[lo: lo + len(text) + 40]
        i = window.find(text)
        if i < 0: i = window.lower().find(text.lower())
        covered.append((lo + i, lo + i + len(text)) if i >= 0 else (lo, lo + len(cleaned_words[loc - 1])))
    new = []
    lang = {x.lower() for x in gz.LANGUAGE_DEMONYMS}
    for m in _RX.finditer(joined):
        a, b = m.start(), m.end(); core = m.group(1)
        if any(a < e and b > s for s, e in covered):
            continue
        after = joined[b:b + 40]; before = joined[max(0, a - 40):a]
        if re.match(r"\s+[A-Z][a-z]", after):                       # followed by a capitalised word: part of a longer name
            continue
        pw = before.split()
        if pw:
            p1 = pw[-1]
            if p1.lower().strip(".,;:") in INST_NOUNS and p1[:1].isupper():
                continue
            if p1 == "of" and len(pw) >= 2 and pw[-2][:1].isupper():
                continue
        if core.lower() in lang:
            nxt = re.match(r"\s*([A-Za-z]+)", after); pv = pw[-1].lower().strip(".,;:") if pw else ""
            if pv in gz.LANG_BEFORE or (nxt and nxt.group(1).lower() in gz.LANG_AFTER):
                continue
        covered.append((a, b))
        new.append({"category": "C_1", "extracted_text": joined[a:b], "location": joined.count(" ", 0, a) + 1,
                    "source": "gazetteer_fill", "block_type": None})
    return new
