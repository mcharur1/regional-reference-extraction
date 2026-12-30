"""
src/production/geocode/territory_rules.py -- US territories are state-level units of this dataset (decision: they appear as speaker constituencies in the USA corpus).
State names are spelled as in the speaker 'constituency' column. Applied only to SP/SI strings that no other method resolved (status no_state / pending_*).
Foreign look-alikes are excluded (British Virgin Islands, Samoa / Western Samoa = independent country); 'Marianas' alone is ambiguous (Guam vs Northern Mariana Islands) and is left out.
"""
import re
_X = re.compile(r"british|western samoa|\bsamoans?\b(?<!american samoan)|spanish virgin|\bmarianas?\b(?<!northern marianas)(?<!northern mariana)", re.I)
RULES = [
    ("Puerto Rico", re.compile(r"\bpuerto ric(o|os|an|ans)\b|\bvieques\b|\bsan juan, (p\.?r\.?|puerto)", re.I)),
    ("Guam", re.compile(r"\bguam(s|anians?)?\b", re.I)),
    ("U.S. Virgin Islands", re.compile(r"\bvirgin islands?\b|\bvirgin islanders?\b", re.I)),
    ("American Samoa", re.compile(r"\bamerican samoa(ns?)?\b", re.I)),
    ("Northern Mariana Islands", re.compile(r"\bnorthern marianas?\b|\bnorthern mariana islands?\b|\bcnmi\b|\bsaipan\b", re.I)),
]
def territory(q):
    """-> territory name or '' (a string naming two different territories, or a foreign look-alike, gives '')."""
    if _X.search(q) and not re.search(r"american samoa|northern marianas?|northern mariana", q, re.I): return ""
    hit = {s for s, rx in RULES if rx.search(q)}
    return hit.pop() if len(hit) == 1 else ""
