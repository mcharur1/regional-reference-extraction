"""
src/production/geocode/prepare_geocode.py  -- build the Google Geocode input for one country

Reads the country's final references (Dropbox: <code>/batch_output/<code>_final_references.rds), keeps only
C_1 (places) and C_2 (institutions) -- C_3 is dropped -- and turns every reference into ONE clean, de-duplicated
query so that each distinct place is geocoded at most once and can still be traced back to every
(speech_id, reference_id) it came from.

What happens to each unique reference (column `resolution` in the mapping file):
    country_level   "Canada", "Canadians", "U.S.", "Europe", "United Nations", "Bank of Canada" ...
                    -> State stays blank. NOT sent to Google.
    local_state     "Jalisco", "Guadalajara", "Quebecois", "Government of Ontario", "Zapoltitic, Jalisco" ...
                    -> State filled from the gazetteer (geocode_gazetteer.py). NOT sent to Google.
    send_to_google  everything else (towns, ridings, companies, universities ...)
                    -> cleaned query written to <code>_geocode_to_send.csv, one row per unique query.
    not_geographic  ISIS, Taliban, peshmerga ... -> State blank, not sent.
    needs_review    empty after cleaning, no letters, or a whole sentence -> State blank, not sent, listed for a human.

Outputs (src/production/runs/<code>_geocode/, git-ignored; --upload copies them to Dropbox <code>/batch_output/geocode/):
    <code>_geocode_reference_map.csv   one row per (speech_id, reference_id): extracted_text, clean_text, query_id
    <code>_geocode_mapping.csv         one row per unique query: query_id, geocode_query, resolution, rule, State, counts, variants
    <code>_geocode_to_send.csv         what goes to Google: query_id, geocode_query, region
    <code>_geocode_summary.json        counts and savings

query_id = <code>_<sha1(normalised query)[:10]>: it never changes between runs, so when a later batch adds
speeches, queries already answered in --results (the geocode_results.csv you keep) are NOT sent again.

Usage (from the repo root):
    python src/production/geocode/prepare_geocode.py --country can
    python src/production/geocode/prepare_geocode.py --country can --results src/production/runs/can_geocode/can_geocode_results.csv
    python src/production/geocode/prepare_geocode.py --country can --rds path/to/can_final_references.rds   # no Dropbox
    python src/production/geocode/prepare_geocode.py --country can --upload
"""

import argparse
import hashlib
import html
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROD = HERE.parent
SRC = PROD.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SRC))

import geocode_gazetteer as G  # noqa: E402

RUNS = PROD / "runs"
KEEP_CATEGORIES = ("C_1", "C_2")
CTX_COUNTRY = {"can": "Canada", "mex": "Mexico", "usa": "United States"}
REGION = {"can": "ca", "mex": "mx", "usa": "us", "aus": "au", "che": "ch", "esp": "es", "por": "pt", "tur": "tr"}
MAX_QUERY_WORDS = 12          # longer than this is a sentence, not a place name
MAX_QUERY_CHARS = 120


# ------------------------------------------------------------------------------------------------ normalising
def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def tokenize(s):
    """Lower-case, accent-free word tokens; commas are kept as ',' tokens (they matter for 'Town, State')."""
    s = strip_accents(html.unescape(str(s))).lower()
    s = s.replace("’", "'").replace("`", "'").replace(".", "")
    s = re.sub(r"[–—−/\\]", " ", s)
    s = s.replace("&", " and ")
    s = re.sub(r"[^\w\s,'-]", " ", s)
    s = s.replace("-", " ").replace("_", " ")
    toks = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*|,", s)
    out = []
    for t in toks:
        m = re.match(r"^(?:l|d|j|qu)'(.+)$", t)          # l'Ontario -> ontario
        t = m.group(1) if m else t
        out.append({"st": "saint", "ste": "sainte"}.get(t, t))   # St. Boniface == Saint Boniface
    return out


def words_only(toks):
    return [t for t in toks if t != ","]


def strip_lead_articles(toks):
    toks = list(toks)
    while len(words_only(toks)) > 1 and toks and (toks[0] in G.ARTICLES or toks[0] == ","):
        toks.pop(0)
    return toks


def depossess(toks):
    """canada's -> canada ; canadians' already lost its apostrophe in tokenize. Keeps St. John's intact."""
    toks = list(toks)
    for i in range(len(toks) - 1, -1, -1):
        if toks[i] == ",":
            continue
        t = toks[i]
        if t.endswith("'s") and len(t) > 5 and not (i > 0 and toks[i - 1] in ("st", "saint", "ste", "sainte")):
            toks[i] = t[:-2]
        break
    return toks


def key_of(toks):
    return " ".join(words_only(toks))


def nk(text):
    """Normalised lookup key of a string: tokens, no leading article ('El Salvador' == 'Salvador', 'Los Mochis' == 'Mochis')."""
    return key_of(strip_lead_articles(tokenize(text)))


# ------------------------------------------------------------------------------------------------ alias tables
def _build():
    alias = {}          # normalised string -> (kind, value, is_demonym)

    def add(norm_str, kind, value, demonym=False):
        alias.setdefault(norm_str, (kind, value, demonym))

    state_country = {}
    for cc, states in G.STATES.items():
        for canon, aliases in states.items():
            state_country[canon] = cc
            if nk(canon) in {nk(a) for a in aliases if not a.startswith("~")}:
                add(nk(canon), "state", canon)       # 'Washington' is NOT an alias of the state: DC vs state
            for a in aliases:
                if a.startswith("~"):
                    for f in G.expand_demonym(a[1:]):
                        add(nk(f), "state", canon, True)
                else:
                    add(nk(a), "state", canon)

    def add_group(table, kind):
        for canon, aliases in table.items():
            add(nk(canon), kind, canon)
            for a in aliases:
                if a.startswith("~"):
                    for f in G.expand_demonym(a[1:]):
                        add(nk(f), kind, canon, True)
                else:
                    add(nk(a), kind, canon)

    add_group(G.COUNTRIES, "country")
    add_group({"supranational": G.SUPRANATIONAL}, "supra")
    for a in G.NOT_GEOGRAPHIC:
        add(nk(a), "nongeo", a)
    # "supra" canonical key would itself be an alias; harmless but remove the artefact
    alias.pop("supranational", None)

    cities = {}
    for cc, table in G.CITIES.items():
        d = {}
        for state, names in table.items():
            for n in names:
                d[nk(n)] = state
        cities[cc] = d
    return alias, cities, state_country


ALIAS, CITY, STATE_COUNTRY = _build()
GOV = sorted([tuple(tokenize(g)) for g in G.GOV_WORDS], key=len, reverse=True)
HEADS = {t for h in G.INSTITUTION_HEADS for t in tokenize(h)}
ROLES = sorted([tuple(tokenize(r)) for r in G.ROLE_PREFIXES], key=len, reverse=True)
PREPS = {"de", "del", "of", "in", "en", "du", "des", "da", "do", "em", "au", "aux", "a", "for", "pour"}
LEAD_ARTICLES = {"the", "a", "an", "la", "le", "les", "el", "los", "las", "lo", "un", "una", "o", "os"}
PLACE_PREFIX = {("estado", "de"), ("estado", "del"), ("state", "of"), ("province", "of"), ("provincia", "de"),
                ("ciudad", "de"), ("city", "of"), ("municipio", "de"), ("municipality", "of"),
                ("republica", "de"), ("republic", "of"), ("reino", "de"), ("kingdom", "of")}
PLACE_PREFIX_1 = {"republica", "republic", "reino", "kingdom"}
LOCATIVE = {"in", "en", "au", "aux", "em"}                       # "X in Toronto": the place is explicit, trust it
HEAD_LAST = HEADS | {"legislativo", "legislativa", "ejecutiva", "judicial", "judicial", "ejecutivo", "tecnologico", "autonoma", "autonomo", "municipal",
                     "general", "nacional", "estatal", "publica", "publico", "central", "local", "regional", "superior",
                     "provincial", "federal", "national", "royal", "real", "conseil", "universite", "ministere", "societe",
                     "barreau", "surete", "caisse", "office", "ordre", "regie", "assemblee", "gouvernement", "federation",
                     "fondation", "association"}
FACILITY = {"airport", "aeroport", "aeropuerto", "harbour", "harbor", "port", "puerto", "hospital", "university",
            "college", "station", "bridge", "region", "area", "coast", "riding", "county", "district", "city", "ville",
            "airbase", "base"}
INTL_FIRST = {"international", "internacional", "internationale", "world", "mundial", "interamericana", "interamericano",
              "intergovernmental"}
IGO_KEYS = {nk(x.lstrip("~")) for x in G.INTERGOVERNMENTAL}
CORP_RE = re.compile(r"(?:,?\s+(?:s\.?a\.?p?\.?i?\.? de c\.?v\.?|sa de cv|sapi de cv|sa|s\.a\.|sc|ac|inc\.?|ltd\.?|llc|corp\.?|"
                     r"co\.?|company|corporation|limited|plc|gmbh|group|grupo))+$", re.I)


def canonical_state(name):
    """Map any spelling of a state/province (also Google's answers) to the one canonical name; unknown -> as given."""
    if not name:
        return ""
    r = ALIAS.get(nk(name))
    return r[1] if r and r[0] == "state" else str(name).strip()


# ------------------------------------------------------------------------------------------------ resolver
def lookup(key, ctx):
    """State aliases win, then this corpus country's cities, then country / region / group aliases."""
    a = ALIAS.get(key)
    if a and a[0] == "state":
        return a
    c = CITY.get(ctx, {}).get(key)
    if c:
        return ("state", c, False)
    return a


def resolve(toks, ctx, cat, depth=0, raw=None):
    """Return (kind, value, rule) when the phrase is fully explained by the gazetteer, else None.
    kind: state | country | supra | nongeo"""
    if depth > 4:
        return None
    toks = strip_lead_articles(toks)
    while toks and toks[-1] == ",":
        toks = toks[:-1]
    if not toks:
        return None
    for variant, rule in ((toks, "alias"), (depossess(toks), "alias_possessive")):
        r = lookup(key_of(variant), ctx)
        if r:
            return (r[0], r[1], rule)

    w = words_only(toks)
    # leading direction word:  "northern B.C." -> "B.C."
    if len(w) > 1 and w[0] in G.DIRECTION_WORDS:
        r = resolve(w[1:], ctx, cat, depth + 1)
        if r:
            return (r[0], r[1], "direction+" + r[2])
    # "estado de X", "city of X", "republica francesa" -> X
    if len(w) > 2 and tuple(w[:2]) in PLACE_PREFIX:
        r = resolve(w[2:], ctx, cat, depth + 1)
        if r and r[0] in ("state", "country"):
            return (r[0], r[1], "place_prefix+" + r[2])
    if len(w) > 1 and w[0] in PLACE_PREFIX_1:
        r = resolve(w[1:], ctx, cat, depth + 1)
        if r and r[0] in ("state", "country"):
            return (r[0], r[1], "place_prefix+" + r[2])
    # "X and Y" naming the same thing ("mexicanos y las mexicanas")
    for sep in ("and", "y", "et", "e"):
        if sep in w[1:-1]:
            i = w.index(sep, 1)
            a, b = resolve(w[:i], ctx, cat, depth + 1), resolve(w[i + 1:], ctx, cat, depth + 1)
            if a and b and a[:2] == b[:2]:
                return (a[0], a[1], "same_both_sides")
    # government/body of a place:  "Ontario government", "Government of Quebec", "gobierno del estado de Oaxaca"
    for g in GOV:
        n = len(g)
        if len(w) > n and tuple(w[-n:]) == g:
            r = resolve(w[:-n], ctx, cat, depth + 1)
            if r and r[0] in ("state", "country"):
                return (r[0], r[1], "gov_suffix+" + r[2])
        if len(w) > n + 1 and tuple(w[:n]) == g:
            rest = w[n:]
            while rest and rest[0] in G.ARTICLES:
                rest = rest[1:]
            r = resolve(rest, ctx, cat, depth + 1) if rest else None
            if r and r[0] in ("state", "country"):
                return (r[0], r[1], "gov_prefix+" + r[2])
    # "<place> <facility/direction>":  "Halifax airport", "Vancouver East", "British Columbia coast"
    if len(w) > 1 and (w[-1] in FACILITY or w[-1] in G.DIRECTION_WORDS):
        r = resolve(w[:-1], ctx, cat, depth + 1)
        if r and r[0] in ("state", "country", "supra"):
            return (r[0], r[1], "place+facility")
    # explicit "estado de X" anywhere: "Hospital ... del estado de Guanajuato", "Coacalco estado de Mexico"
    for i in range(1, len(toks)):
        if toks[i] in ("estado", "state", "province", "provincia") and tuple(toks[i:i + 2]) in PLACE_PREFIX and len(toks[i:]) >= 3:
            r = resolve(toks[i:], ctx, cat, depth + 1)
            if r and r[0] == "state":
                return ("state", r[1], "state_phrase_suffix")
    # "<something>, <state>"  /  "<institution> of <place>"  /  "<something> in <place>"  (right to left: most specific first)
    for i in range(len(toks) - 1, 0, -1):
        suffix = toks[i:]
        prev = toks[i - 1]
        if prev == ",":
            r = resolve(suffix, ctx, cat, depth + 1)
            if r and r[0] == "state" and not ALIAS.get(key_of(suffix), (0, 0, False))[2]:
                return ("state", r[1], "comma_suffix")
            if r and r[0] == "country" and cat == "C_1":
                segs = " ".join(toks[:i - 1]).split(" , ")             # "..., en Ciudad Nezahualcoyotl, Mexico"
                head = resolve(segs[-1].split(), ctx, cat, depth + 1)
                if head and head[0] == "state" and STATE_COUNTRY.get(head[1]) == ctx and r[1] == CTX_COUNTRY.get(ctx):
                    return ("state", head[1], "comma_country_head")        # only "<town>, <own country>"; not "Sydney, Australia"
        elif prev in PREPS and i >= 2:
            r = resolve(suffix, ctx, cat, depth + 1)
            if not r or ALIAS.get(key_of(suffix), (0, 0, False))[2]:
                continue
            head_w = words_only(toks[:i - 1])
            if r[0] == "country":
                st = _longest_state_suffix(toks, i, ctx)               # "... de la Ciudad de Mexico" beats "... de Mexico"
                if st:
                    return ("state", st, "institution_of_state")
            if prev in LOCATIVE:
                if r[0] == "state":
                    return ("state", r[1], "locative_state")
                if r[0] in ("country", "supra") and cat == "C_2":
                    return (r[0], r[1], "institution_in_" + r[0])
            elif cat == "C_2":
                if r[0] in ("country", "supra"):
                    return (r[0], r[1], "institution_of_" + r[0])
                if r[0] == "state" and head_w and (head_w[-1] in HEAD_LAST or len(words_only(suffix)) >= 2):
                    return ("state", r[1], "institution_of_state")
    # C_2 whose first or last word(s) name a state/country: "Quebec farmers union", "Canadian Press", "Shell Canada"
    if cat == "C_2" and 2 <= len(w) <= 6:
        for n in (3, 2, 1):
            if len(w) > n:
                a = lookup(" ".join(w[:n]), ctx)
                if a and (a[0] in ("state", "country") or (a[0] == "supra" and (a[2] or " ".join(w[:n]) in IGO_KEYS))):
                    return (a[0], a[1], "edge_first")
        if w[0] in INTL_FIRST:
            return ("supra", "international", "edge_first_intl")
        for n in (3, 2, 1):
            if len(w) > n and w[-n - 1] not in PREPS and w[-n - 1] not in G.ARTICLES:
                a = ALIAS.get(" ".join(w[-n:]))
                if a and a[0] in ("state", "country") and not a[2]:
                    return (a[0], a[1], "edge_last")
    # a demonym at the end of a short C_1 phrase:  "Black Canadians", "medallistas paralimpicos mexicanos"
    if cat == "C_1" and 1 < len(w) <= 4 and raw is not None:
        a = ALIAS.get(w[-1]) or ALIAS.get(depossess(w)[-1])
        rw = raw.split()
        # only 'new Canadians', 'medallistas paraolimpicos mexicanos', 'French Canadians': a Capitalised non-demonym word
        # in front ('Canal Todo Americano') may be a real place name, so that goes to Google
        if a and a[2] and all(x[:1].islower() or (ALIAS.get(nk(x)) or (0, 0, 0))[2] for x in rw[:-1]):
            return (a[0], a[1], "demonym_tail")
    return None


def _longest_state_suffix(toks, i, ctx):
    for j in range(max(1, i - 3), i):
        r = lookup(key_of(toks[j:]), ctx)
        if r and r[0] == "state" and not r[2]:
            return r[1]
    return None


# ------------------------------------------------------------------------------------------------ cleaning
def clean_for_query(raw):
    """Case-preserving text that can be handed to Google: no HTML, no leading article/title, no trailing punctuation."""
    s = html.unescape(str(raw))
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"[‘’]", "'", s)
    s = re.sub(r"[“”\"]", "", s)
    s = re.sub(r"[–—]", " ", s)                       # riding names: Cariboo—Chilcotin
    s = re.sub(r"\s*\(([A-Z0-9&.\-]{2,10})\)", "", s)           # acronym in brackets after the full name
    s = re.sub(r"\s+", " ", s).strip(" \t\r\n,;:!?[]{}")
    words = s.split(" ")
    changed = True
    while changed and len(words) > 1:
        changed = False
        nt = tokenize(words[0])
        if len(nt) == 1 and nt[0] in LEAD_ARTICLES:
            words = words[1:]
            changed = True
            continue
        if len(words) > 2:                                      # role / title prefix: "Premier of Ontario" -> "Ontario"
            norm = [nk(x) for x in words]
            for role in ROLES:
                n = len(role)
                if len(norm) > n + 1 and tuple(norm[:n]) == role and norm[n] in ("of", "for", "de", "del", "du", "des", "da", "do"):
                    words = words[n + 1:]
                    changed = True
                    break
    s = " ".join(words)
    s = re.sub(r"^(?:l|d)'", "", s) if len(s) > 3 else s
    s = s.rstrip(" ,;:!?")
    stripped = CORP_RE.sub("", s).strip(" ,")
    if len(stripped.split()) >= 2 or (stripped and len(s.split()) > len(stripped.split()) and len(stripped) > 3):
        s = stripped
    if s.endswith(".") and not re.search(r"(?:^|[\s.])[A-Za-z]\.$", s):
        s = s[:-1]
    return s.strip()


def make_query_id(ctx, key):
    return f"{ctx}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:10]}"


# ------------------------------------------------------------------------------------------------ pipeline
def load_references(path):
    path = Path(path)
    if path.suffix.lower() == ".rds":
        from common.rds_read import read_rds_df
        df = read_rds_df(path)
    else:
        df = pd.read_csv(path)
    df["speech_id"] = df["speech_id"].astype(str)
    df["reference_id"] = df["reference_id"].astype(int)
    return df


def merge_near_duplicates(ctxs, keys, min_len=8, min_ratio=0.95):
    """Typos / OCR variants ('Procuriduria General de Justicia' vs 'Procuraduria ...') share the most frequent spelling's key.
    Only same-country, same-word-count, same first 3 letters, >= 8 characters, ratio >= 0.95: conservative on purpose."""
    from difflib import SequenceMatcher
    counts = Counter(zip(ctxs, keys))
    reps, out = defaultdict(list), {}
    for (ctx, k), _ in sorted(counts.items(), key=lambda kv: (-kv[1], len(kv[0][1]), kv[0][1])):
        target = k
        if len(k) >= min_len:
            bucket = (ctx, len(k.split()), k[:3])
            for r in reps[bucket]:
                if abs(len(r) - len(k)) <= 2 and SequenceMatcher(None, k, r).ratio() >= min_ratio:
                    target = r
                    break
            else:
                reps[bucket].append(k)
        out[(ctx, k)] = target
    return [out[(c, k)] for c, k in zip(ctxs, keys)]


def build(df, country, merges=None):
    refs = df[df["category"].isin(KEEP_CATEGORIES)].copy()
    refs["ctx"] = refs["country"].astype(str).str.lower() if "country" in refs.columns else country
    refs["clean_text"] = refs["extracted_text"].map(clean_for_query)
    if str(country).lower() == "tur":      # Turkish case suffixes ("Ankara'da", "Universitesinin") are cut for the query; extracted_text stays as printed
        from common.tur_post import strip_suffix_tur
        refs["clean_text"] = refs["clean_text"].map(strip_suffix_tur)
    toks = refs["clean_text"].map(tokenize)
    refs["key"] = toks.map(lambda t: key_of(depossess(strip_lead_articles(t))))
    refs["key"] = merge_near_duplicates(list(refs["ctx"]), list(refs["key"]))
    refs["merged"] = False
    if merges:                                  # judge-approved descriptor merges ("City of Chicago" -> "chicago")
        mk = [merges.get((c_, k_)) for c_, k_ in zip(refs["ctx"], refs["key"])]
        refs["merged"] = [m is not None for m in mk]
        refs["key"] = [m if m is not None else k_ for m, k_ in zip(mk, refs["key"])]
    refs["query_id"] = [make_query_id(c, k) for c, k in zip(refs["ctx"], refs["key"])]

    rows = []
    for (ctx, key, qid), g in refs.groupby(["ctx", "key", "query_id"], sort=False):
        cat = "C_2" if (g["category"] == "C_2").all() else ("C_1" if (g["category"] == "C_1").all() else g["category"].mode()[0])
        gu = g[~g["merged"]]
        rep = gu["clean_text"].value_counts().index[0] if len(gu) else key      # a group made only of merged rows is queried by its core name
        t = tokenize(rep)
        n_words = len(words_only(t))
        if not key or not re.search(r"[^\W\d_]", key):
            res, rule, value = "needs_review", "no_letters_or_empty", ""
        else:
            r = resolve(t, ctx, cat, raw=rep)
            if r is None and n_words > MAX_QUERY_WORDS or len(rep) > MAX_QUERY_CHARS and r is None:
                res, rule, value = "needs_review", "too_long_for_a_place_name", ""
            elif r is None:
                res, rule, value = "send_to_google", "unresolved_locally", ""
            elif r[0] == "state":
                res, rule, value = "local_state", r[2], r[1]
            elif r[0] in ("country", "supra"):
                res, rule, value = "country_level", f"{r[0]}:{r[1]}|{r[2]}", ""
            else:
                res, rule, value = "not_geographic", r[2], ""
        rows.append({
            "query_id": qid, "country": ctx, "key": key, "geocode_query": rep, "resolution": res, "rule": rule,
            "State": value, "categories": "|".join(sorted(set(g["category"]))),
            "n_references": len(g), "n_speeches": g["speech_id"].nunique(),
            "n_variants": g["extracted_text"].nunique(),
            "variants": " | ".join(g["extracted_text"].value_counts().index[:8]),
        })
    mapping = pd.DataFrame(rows).sort_values(["resolution", "n_references"], ascending=[True, False]).reset_index(drop=True)
    return refs, mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True, help="three-letter code, e.g. can")
    ap.add_argument("--rds", help="local <code>_final_references.rds (or .csv); default: download from Dropbox")
    ap.add_argument("--results", help="existing <code>_geocode_results.csv; queries already answered there are not sent again")
    ap.add_argument("--clean-dir", default=str(RUNS / "finals" / "_work"), help="folder with the cleaning tables (clean_<c>_final_actions.csv, echo_<c>_drop.csv, descriptor_merges.csv)")
    ap.add_argument("--no-clean", action="store_true", help="skip the cleaning tables (reproduces the old behaviour)")
    ap.add_argument("--upload", action="store_true", help="copy the output files to Dropbox <code>/batch_output/geocode/")
    a = ap.parse_args()
    c = a.country.lower()

    out_dir = RUNS / f"{c}_geocode"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.rds:
        src = Path(a.rds)
    else:
        from common.dropbox_utilities import download_file
        src = out_dir / "input" / f"{c}_final_references.rds"
        download_file(f"/{c}/batch_output/{c}_final_references.rds", src)
    df = load_references(src)
    print(f"Loaded {len(df)} references from {src.name}")

    merges, clog = None, None
    if not a.no_clean:
        from apply_cleaning import apply_cleaning
        n0 = len(df)
        df, merges, clog = apply_cleaning(df, c, a.clean_dir)
        print(f"Cleaning applied: {n0} -> {len(df)} references; {json.dumps(clog)}")
    refs, mapping = build(df, c, merges)

    already = set()
    if a.results and Path(a.results).exists():
        res = pd.read_csv(a.results, dtype=str)
        already = set(res.loc[res["status"].isin(["OK", "ZERO_RESULTS"]), "query_id"])
    send_mask = (mapping["resolution"] == "send_to_google") & ~mapping["query_id"].isin(already)
    to_send = mapping.loc[send_mask, ["query_id", "geocode_query"]].copy()
    to_send["region"] = REGION.get(c, "")

    ref_map = refs[["speech_id", "reference_id", "category", "extracted_text", "clean_text", "query_id"]]
    p_ref, p_map, p_send = (out_dir / f"{c}_geocode_{n}.csv" for n in ("reference_map", "mapping", "to_send"))
    ref_map.to_csv(p_ref, index=False)
    mapping.to_csv(p_map, index=False)
    to_send.to_csv(p_send, index=False)

    n_all = len(df)
    n_kept = len(refs)
    by_res = mapping.groupby("resolution")["n_references"].agg(["count", "sum"]).to_dict("index")
    summary = {
        "country": c, "references_total": n_all, "references_C1_C2": n_kept, "references_C3_dropped": n_all - n_kept,
        "cleaning": clog,
        "unique_queries": len(mapping),
        "by_resolution": {k: {"unique": int(v["count"]), "references": int(v["sum"])} for k, v in by_res.items()},
        "already_answered_in_results": int(len(set(mapping.loc[mapping.resolution == "send_to_google", "query_id"]) & already)),
        "queries_to_send_now": len(to_send),
        "naive_calls_if_every_C1_C2_reference_were_sent": n_kept,
        "reduction_vs_naive_pct": round(100 * (1 - len(to_send) / max(n_kept, 1)), 1),
    }
    (out_dir / f"{c}_geocode_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Files in {out_dir}")

    if a.upload:
        from common.dropbox_utilities import upload_file
        for p in (p_ref, p_map, p_send):
            upload_file(p, f"/{c}/batch_output/geocode/{p.name}", overwrite=True)


if __name__ == "__main__":
    main()
