"""General OCR repair applied to a speech BEFORE it goes to the LLM (USA). Only fixes damage that can be recognised without
knowing the speech: (1) a word split by stray spaces ("Ca nada"), (2) two words glued together ("IranLibya"), (3) a period
where a comma belongs before a state code ("Dayton. OH"), (4) a one-letter error in a place name or place word, corrected only
towards a known place list ("Mlssouri", "Citv"). Real words and unknown names are never touched.
ocr_clean_words() keeps a word map so LLM positions can still be mapped back to the ORIGINAL speech."""
import json, re
from pathlib import Path
try:
    from common import gazetteer_usa as gz
except ImportError:                       # run as a script
    import gazetteer_usa as gz

_VOCAB = None
SHORT_WORDS = set("a an as at be by do go he if in is it me my no of on or so to up us we am oh ok i".split())
HEAD_NOUNS = """city county state states street avenue district island islands river lake bay valley park university college school
schools hospital bank council department committee commission association church center".split()""".replace('".split()', "").split()
HEAD_NOUNS = "city county state states street avenue district island islands river lake bay valley park university college school schools hospital bank council department committee commission association church center".split()
CONFUSE = {("l", "i"), ("i", "l"), ("v", "y"), ("y", "v"), ("b", "h"), ("h", "b"), ("n", "u"), ("u", "n"), ("1", "l"), ("l", "1"),
           ("c", "e"), ("e", "c")}      # classic scanner look-alikes; only these single-letter swaps are ever corrected

TYPO_RULES = False     # one-letter typo repair in place names / head nouns: too specific, left as a documented limitation
_FILL = re.compile(r"[.\-_\u2013\u2014]+")

def vocab():
    global _VOCAB
    if _VOCAB is None:
        p = Path(__file__).parent / "data" / "ocr_vocab.json"
        _VOCAB = json.load(open(p)) if p.exists() else {}
    return _VOCAB

_PLACES = None
def places():
    global _PLACES
    if _PLACES is None:
        _PLACES = {w.lower(): w for w in gz.place_words()}
    return _PLACES

_PUNCT = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")
def _split_tok(t):
    m = _PUNCT.match(t)
    return m.groups() if m else None

def _freq(w):
    return vocab().get(w.lower(), 0)

def _is_word(w, min_freq=3):
    w = w.lower()
    return w in SHORT_WORDS or _freq(w) >= min_freq or w in places()

def _is_known_whole(w):
    wl = w.lower()
    return _freq(wl) >= 3 or wl in places()

def _edit1_candidates(tok, targets_by_len):
    """targets at Levenshtein distance 1 from tok (case-insensitive), as list"""
    tl = tok.lower(); n = len(tl); out = []
    for L in (n - 1, n, n + 1):
        for cand in targets_by_len.get(L, ()):
            if L == n:
                diff = [(a, b) for a, b in zip(tl, cand) if a != b]
                if len(diff) == 1:
                    out.append((cand, diff[0] in CONFUSE or True))
            else:
                a, b = (tl, cand) if n > L else (cand, tl)      # a longer, b shorter
                for i in range(len(a)):
                    if a[:i] + a[i + 1:] == b:
                        out.append((cand, False)); break
    return out

_TB = None
def _targets():
    global _TB
    if _TB is None:
        _TB = {}
        for w in places():
            _TB.setdefault(len(w), []).append(w)
    return _TB

def clean_tokens(words):
    """words: list[str]. Returns (new_words, src_idx, changes). src_idx[j] = index in `words` of the first source word of new word j."""
    new, src, changes = [], [], []
    i, n = 0, len(words)
    while i < n:
        w = words[i]
        # (00) table filler: a run of dots/dashes/underscores ("Algeria ------ Argentina ......") becomes one ";" separator
        if _FILL.fullmatch(w):
            j = i
            while j < n and _FILL.fullmatch(words[j]): j += 1
            if sum(len(x) for x in words[i:j]) >= 4:
                new.append(";"); src.append(i); changes.append((i, " ".join(words[i:j])[:30], ";", "leader")); i = j; continue
        mg = re.match(r"^[.\-_\u2013\u2014]{4,}(?=[A-Za-z])(.*)$", w)
        if mg:                                   # filler glued to the next label: "-----Argentina"
            new.append(";"); src.append(i); new.append(mg.group(1)); src.append(i)
            changes.append((i, w[:30], "; " + mg.group(1)[:20], "leader")); i += 1; continue
        # (0) word cut at the end of a line: "cali- fornia" -> "california"
        if i + 1 < n and re.fullmatch(r"[A-Za-z]{2,}-", w):
            m0 = re.fullmatch(r"([a-z]+)([^A-Za-z]*)", words[i + 1])
            if m0:
                a0 = w[:-1]; glue0 = a0 + m0.group(1); gl0 = glue0.lower()
                both_common = _freq(a0) >= 20 and _freq(m0.group(1)) >= 20
                if (_freq(gl0) >= 3 or gl0 in places()) and not both_common and len(glue0) >= 5:
                    rep0 = (places()[gl0] if gl0 in places() and (a0[0].isupper() or gl0 in places()) else glue0) + m0.group(2)
                    new.append(rep0); src.append(i); changes.append((i, w + " " + words[i + 1], rep0, "hyphen_break")); i += 2; continue
        # (1) rejoin 2-3 fragments: "Ca nada", "Sw eden", "Un ited"
        joined = False
        for k in (3, 2):
            if i + k > n: continue
            parts = [_split_tok(x) for x in words[i:i + k]]
            if any(p is None for p in parts): continue
            # no punctuation inside, only before the first / after the last
            if any(p[2] for p in parts[:-1]) or any(p[0] for p in parts[1:]): continue
            alpha = [p[1] for p in parts]
            glue = "".join(alpha)
            gl = glue.lower()
            ok_target = _freq(gl) >= 3 or gl in places()
            # a join needs real evidence of a broken word: a fragment never seen as a word, or a lone stray letter
            common = any(_freq(a) >= 20 and len(a) > 1 for a in alpha)          # a fragment that is a very common word: leave alone
            initial = any(len(p_[1]) == 1 and p_[1].isupper() and p_[2].startswith(".") for p_ in parts)   # "S." initial
            digits = any(re.search(r"\d", x) for x in words[i:i + k])
            frag_nonword = [((len(a) == 1 and a.lower() not in "ai") and not common) or (len(a) == 1 and a == "A" and gl in places())
                            or (_freq(a) == 0 and a.lower() not in SHORT_WORDS and a.lower() not in places()) for a in alpha]
            if ok_target and any(frag_nonword) and not initial and not digits and (len(glue) >= 5 or gl in places()):
                # capital of first piece decides capitalisation of result
                rep = parts[0][0] + (places().get(gl) if gl in places() and glue[0].isupper() else glue) + parts[-1][2]
                new.append(rep); src.append(i); changes.append((i, " ".join(words[i:i + k]), rep, "rejoin")); i += k; joined = True; break
        if joined: continue
        p = _split_tok(w)
        if p:
            pre, core, post = p
            # (2) glued words: IranLibya
            m = re.fullmatch(r"([A-Z][a-z]{2,})([A-Z][a-z]{2,})", core)
            if m and _is_known_whole(m.group(1)) and _is_known_whole(m.group(2)) and \
                    (not _is_known_whole(core) or _freq(core) < 0.2 * min(_freq(m.group(1)), _freq(m.group(2)))):
                a, b = m.group(1), m.group(2)
                new.append(pre + a); src.append(i); new.append(b + post); src.append(i)
                changes.append((i, w, f"{a} {b}", "split_glued")); i += 1; continue
            # (2b) place/demonym + ordinary word glued together: "Vietnamera" -> "Vietnam era"
            for pl in sorted(places(), key=len, reverse=True):
                if core.lower().startswith(pl) and len(core) > len(pl) + 2 and core[0].isupper():
                    rest = core[len(pl):]
                    if rest.islower() and _freq(rest) >= 8 and _freq(core) < 0.2 * _freq(rest) and not _is_known_whole(core) \
                            and rest not in {"man", "men", "woman", "women", "east", "west", "north", "south", "eastern", "western", "northern",
                                             "southern", "side", "wide", "land", "lands", "born", "ward", "ers", "ern", "er"}:
                        new.append(pre + core[:len(pl)]); src.append(i); new.append(rest + post); src.append(i)
                        changes.append((i, w, f"{core[:len(pl)]} {rest}", "split_place_word")); i += 1; break
            else:
                pl = None
            if pl is not None and changes and changes[-1][0] == i - 1 and changes[-1][3] == "split_place_word":
                continue
            # (4) one-letter error in a place name (capitalised, unknown word, unique place within edit distance 1)
            if TYPO_RULES and core[0].isupper() and len(core) >= 5 and _freq(core) < 2 and core.lower() not in places():
                cands = {c for c, ok in _edit1_candidates(core, _targets())
                         if len(c) == len(core) and [(a, b) for a, b in zip(core.lower(), c) if a != b][0] in CONFUSE}
                if len(cands) == 1:
                    c = cands.pop(); rep = pre + places()[c] + post
                    new.append(rep); src.append(i); changes.append((i, w, rep, "place_typo")); i += 1; continue
            # (4b) head nouns after/before places: "Citv"
            if TYPO_RULES and len(core) >= 4 and _freq(core) < 2 and core.lower() not in places():
                hits = [h for h in HEAD_NOUNS if len(h) == len(core) and sum(a != b for a, b in zip(core.lower(), h)) == 1
                        and [(a, b) for a, b in zip(core.lower(), h) if a != b][0] in CONFUSE]
                if len(hits) == 1:
                    h = hits[0]; h = h.capitalize() if core[0].isupper() else h
                    rep = pre + h + post
                    new.append(rep); src.append(i); changes.append((i, w, rep, "head_noun_typo")); i += 1; continue
        new.append(w); src.append(i); i += 1
    # (3) ". XX" -> ", XX" before a state code
    for j in range(len(new) - 1):
        a, b = new[j], new[j + 1]
        mb = re.fullmatch(r"([A-Z]{2})([.,;)]*)", b)
        if mb and mb.group(1) in gz.STATE_CODES and re.fullmatch(r"[A-Z][A-Za-z'-]+\.", a) and not a[:-1].isupper() or \
                (mb and mb.group(1) in gz.STATE_CODES and a in ("D.C.",)):
            nxt = new[j + 2] if j + 2 < len(new) else ""
            if nxt[:1].isupper() and not mb.group(2):      # "... Dayton. OH The" -> looks like a new sentence, leave it
                continue
            if _freq(a[:-1]) >= 3 and a[:-1].lower() in ("mr", "mrs", "ms", "dr", "st"):
                continue
            changes.append((src[j], a + " " + b, a[:-1] + ", " + b, "state_comma"))
            new[j] = a[:-1] + ","
    # (3b) "Works. Inc." -> "Works, Inc."
    for j in range(len(new) - 1):
        if re.fullmatch(r"[A-Z][A-Za-z&'-]+\.", new[j]) and re.fullmatch(r"(Inc|Ltd|LLC|Co|Corp)\.?,?", new[j + 1]) and new[j][:-1].lower() not in ("mr", "mrs", "dr"):
            changes.append((src[j], new[j] + " " + new[j + 1], new[j][:-1] + ", " + new[j + 1], "inc_comma")); new[j] = new[j][:-1] + ","
    # (3c) "Lexington. South Carolina" -> "Lexington, South Carolina": place + full state/country, closed by punctuation, after a preposition
    names = [x.split("_") for x in gz.STATES + gz.COUNTRIES]
    for j in range(len(new) - 1):
        if not re.fullmatch(r"[A-Z][a-z]+\.", new[j]):
            continue
        if _is_word(new[j][:-1], 3) and new[j][:-1].lower() not in places():      # an ordinary word ("Interior.") is not a place
            continue
        for parts in names:
            k = len(parts)
            if new[j + 1: j + 1 + k] and [re.sub(r"[^A-Za-z]", "", x) for x in new[j + 1: j + 1 + k]] == parts \
                    and re.search(r"[.,;)]$", new[j + k]) and any(x.lower() in ("in", "of", "at", "from", "near", "to") for x in new[max(0, j - 3): j]):
                changes.append((src[j], new[j] + " " + new[j + 1], new[j][:-1] + ", " + new[j + 1], "state_name_comma")); new[j] = new[j][:-1] + ","; break
    return new, src, changes


def ocr_clean_words(cleaned_text, kept_segments, segment_starts=None):
    """Returns dict(cleaned_text, kept_segments, segment_starts, changes). kept_segments maps the NEW word positions to the
    ORIGINAL speech (same format as before), segment_starts are remapped to the new word indices."""
    words = cleaned_text.split()
    new, src, changes = clean_tokens(words)
    if not changes:
        return {"cleaned_text": cleaned_text, "kept_segments": kept_segments, "segment_starts": segment_starts, "changes": []}
    # raw index of each old cleaned word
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
    ss = None
    if segment_starts is not None:
        ss = []
        for k in segment_starts:
            nj = next((j for j, s in enumerate(src) if s >= k), len(new))
            if not ss or nj != ss[-1]:
                ss.append(nj)
    return {"cleaned_text": " ".join(new), "kept_segments": segs, "segment_starts": ss, "changes": changes}
