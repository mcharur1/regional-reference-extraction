"""Apply the cleaning tables to a country's final references BEFORE geocode preparation. The finals themselves are never modified.
Inputs (all in src/production/runs/finals/_work/, written by the audit scripts):
  clean_<c>_final_actions.csv   rule-based and judge-based actions: DROP, or recategorise to C_2 / C_3
  echo_<c>_drop.csv             hallucinated references (examples copied from the prompt)           -> dropped
  echo_<c>_rejudge_drop.csv     echo review strings confirmed by the second check (if present)      -> dropped
  descriptor_merges.csv         'City of Chicago' -> 'chicago' style merges approved by the judge (applied to the query key)
Returns the cleaned dataframe, the merge dictionary and a log of what was applied."""
import re
import unicodedata
from pathlib import Path
import pandas as pd

COUNTRIES = set("""afghanistan albania algeria andorra angola argentina armenia australia austria azerbaijan bahamas bahrain bangladesh barbados belarus belgium belize benin bhutan bolivia bosnia botswana brazil brunei bulgaria burundi cambodia cameroon canada chad chile china colombia congo croatia cuba cyprus czechia denmark djibouti dominica ecuador egypt eritrea estonia ethiopia fiji finland france gabon gambia georgia germany ghana greece grenada guatemala guinea guyana haiti honduras hungary iceland india indonesia iran iraq ireland israel italy jamaica japan jordan kazakhstan kenya kosovo kuwait kyrgyzstan laos latvia lebanon lesotho liberia libya liechtenstein lithuania luxembourg madagascar malawi malaysia maldives mali malta mauritania mauritius mexico moldova monaco mongolia montenegro morocco mozambique myanmar namibia nauru nepal netherlands nicaragua niger nigeria norway oman pakistan palau panama paraguay peru philippines poland portugal qatar romania russia rwanda samoa senegal serbia seychelles singapore slovakia slovenia somalia spain sudan suriname sweden switzerland syria taiwan tajikistan tanzania thailand togo tonga tunisia turkey turkiye turkmenistan tuvalu uganda ukraine uruguay uzbekistan vanuatu venezuela vietnam yemen zambia zimbabwe mexique suisse allemagne espagne italie""".split())
PEOPLE = {"tlicho", "navajo", "cree", "inuit", "metis", "dene", "ojibwe", "apache", "cherokee", "sioux", "mohawk", "haida"}
DEMONYM = re.compile(r"(ian|ean|ese|ish)$")      # one-word adjectives such as 'romanian', 'chinese', 'danish'
KEEP = {"christian", "marian", "julian", "ocean"}  # one-word names ending like a demonym that are not peoples (never blocked)


def _blocked(core):
    """True when the merge core is a country, a people or a nationality adjective, not a subnational place."""
    w = core.split()
    return core in COUNTRIES or core in PEOPLE or (len(w) == 1 and bool(DEMONYM.search(w[0])) and w[0] not in KEEP)


def load_merges(work, c):
    p = Path(work) / "descriptor_merges.csv"
    if not p.exists():
        return {}, []
    m = pd.read_csv(p, dtype=str, keep_default_na=False)
    m = m[m.country == c]
    ok, removed = {}, []
    for k, core in zip(m.key, m.core):
        if _blocked(core):
            removed.append((k, core))
        else:
            ok[(c, k)] = core
    return ok, removed


def apply_cleaning(df, c, work):
    work = Path(work)
    log = {"applied": [], "missing": []}
    df = df.copy()
    ids = list(zip(df["speech_id"].astype(str), df["reference_id"].astype(int)))
    cat = dict(zip(ids, df["category"]))
    p = work / f"clean_{c}_final_actions.csv"
    if p.exists():
        a = pd.read_csv(p, dtype=str, keep_default_na=False).drop_duplicates(["speech_id", "reference_id"])
        a["reference_id"] = a["reference_id"].astype(int)
        key = list(zip(a.speech_id, a.reference_id)); inb = [k in cat for k in key]
        a = a[inb]; key = [k for k, f in zip(key, inb) if f]
        mism = sum(cat[k] != o for k, o in zip(key, a.old_category))
        drop = {k for k, x in zip(key, a.action) if x == "DROP"}
        newc = {k: n for k, x, n in zip(key, a.action, a.new_category) if x != "DROP"}
        df["category"] = [newc.get(k, v) for k, v in zip(ids, df["category"])]
        log["applied"].append({"file": p.name, "rows": len(a), "dropped": len(drop), "recategorised": len(newc),
                               "to_C_2": sum(v == "C_2" for v in newc.values()), "to_C_3": sum(v == "C_3" for v in newc.values()),
                               "old_category_mismatch": int(mism)})
    else:
        drop = set(); log["missing"].append(p.name)
    echo = set()
    for n in (f"echo_{c}_drop.csv", f"echo_{c}_rejudge_drop.csv"):
        q = work / n
        if q.exists():
            e = pd.read_csv(q, dtype=str, keep_default_na=False)
            s = set(zip(e.speech_id, e.reference_id.astype(int))); echo |= s
            log["applied"].append({"file": n, "rows": len(s)})
        else:
            log["missing"].append(n)
    alld = drop | echo
    log["dropped_total"] = len([i for i in ids if i in alld])
    df = df[[i not in alld for i in ids]].reset_index(drop=True)
    merges, removed = load_merges(work, c)
    log["descriptor_merges"] = len(merges); log["descriptor_merges_blocked"] = len(removed)
    if removed:
        pd.DataFrame(removed, columns=["key", "core"]).to_csv(work / f"descriptor_merges_blocked_{c}.csv", index=False)
    return df, merges, log
