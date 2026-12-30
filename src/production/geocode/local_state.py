"""src/production/geocode/local_state.py -- resolve a string to its state locally when a state/province/canton/city name is explicit.
exact(c, text): the whole text is one alias.   scan(c, text): an alias occurs inside the text (1-3 words, >=4 letters) and all hits give ONE state.
Tables: geocode_gazetteer_local (aus, che, esp, por, tur) + the older gazetteer (can, mex, usa) via prepare_geocode."""
import functools
from prepare_geocode import nk, ALIAS, CITY, STATE_COUNTRY
from geocode_gazetteer import expand_demonym
import geocode_gazetteer_local as L

@functools.lru_cache(None)
def table(c):
    t = {}
    for st, names in L.STATES_LOCAL.get(c, {}).items():
        for a in [st] + names:
            fs = expand_demonym(a[1:]) if a.startswith("~") else [a]
            for f in fs: t.setdefault(nk(f), st)
    for st, names in L.CITIES_LOCAL.get(c, {}).items():
        for a in names:
            if a.endswith("_"): continue
            fs = expand_demonym(a[1:]) if a.startswith("~") else [a]
            for f in fs: t.setdefault(nk(f), st)
    for k, st in CITY.get(c, {}).items(): t.setdefault(k, st)
    for k, (kind, val, dem) in ALIAS.items():
        if kind == "state" and STATE_COUNTRY.get(val) == c: t.setdefault(k, val)
    t.pop("", None)
    return t

PRE = ("canton de ", "canton du ", "canton d ", "kanton ", "cantone ", "canton ", "cantone di ", "provincia de ", "provincia di ", "region de ", "ciudad de ", "distrito de ")

def exact(c, text):
    k = nk(text.split(",")[0]); t = table(c)
    if k in t: return t[k]
    for p in PRE:
        if k.startswith(p) and k[len(p):] in t: return t[k[len(p):]]
    return None

def scan(c, text):
    w = nk(text).split(); t = table(c); hits = set()
    for n in (3, 2, 1):
        for i in range(len(w) - n + 1):
            k = " ".join(w[i:i + n])
            if len(k) >= 4 and k in t: hits.add(t[k])
    return next(iter(hits)) if len(hits) == 1 else None
