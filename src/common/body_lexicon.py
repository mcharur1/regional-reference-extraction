"""USA lookup pass (Python, deterministic), runs AFTER the LLM, the repeat fill and the C_1 gazetteer pass.
It only uses a reviewed list of UNAMBIGUOUS federal (C_3) and non-federal (C_2) bodies and acronyms:
  1. RE-CATEGORISE: if the LLM extracted a text that is exactly a listed name, its category is set to the list's category
     (e.g. NRC labelled C_2 -> C_3).  Never creates or deletes a reference.
  2. RECALL: a listed name found in the speech that overlaps no reference the LLM returned is added.
Anything not on the list is left to the LLM.  The list is in LEXICON below (one place to review/edit).
Generic labels (Congress, House, Senate, federal government ...) are deliberately NOT on the list."""
import re

# ---- acronyms (case-sensitive, whole word) -----------------------------------------------------------------------------
ACR_C3 = """EPA GAO CBO FBI HEW NASA OMB IRS HUD CIA USDA DOD FAA NIH SBA DOE FEMA HHS FHA FDA OSHA FCC ICC FTC INS NOAA NRC NSF GSA
OEO FDIC BLM USIA CAB CCC DEA FEC USAID AEC CFTC DHS CDC EDA ERDA FERC LEAA TVA FSLIC SSA TSA DOJ HCFA USGS EEOC NLRB CAO USAF
NHTSA ATF FPC ITC RTC CRS GPO NSA USPS NIST NTSB DNC RNC GOP""".split()
ACR_C2 = """NATO UNICEF UNESCO IMF WTO OECD OAS ILO IAEA EU EEC OPEC PLO KGB NAACP AFLCIO AFL-CIO YMCA YWCA PTA AARP AMA ABA NFIB UAW NCAA
NFL CBS NBC CNN UCLA MIT IBM UPI ISIS""".split() + ["U.N."]

# ---- full names (case-sensitive; an optional "U.S." / "United States" prefix is allowed) -----------------------------------
FULL_C3 = """Department of Defense|Department of Justice|Department of Agriculture|Department of Energy|Department of Commerce|Department of Labor
Department of Transportation|Department of Education|Department of Homeland Security|Department of Health and Human Services
Department of Health, Education, and Welfare|Department of Housing and Urban Development|Department of the Interior|Department of Interior
Department of Veterans Affairs|Department of State|Department of the Treasury|Department of Treasury|Treasury Department|State Department
Defense Department|Justice Department|Office of Management and Budget|General Accounting Office|Government Printing Office|Veterans Administration
National Park Service|National Institutes of Health|Environmental Protection Agency|Small Business Administration|Federal Reserve Board
Federal Reserve System|Library of Congress|National Science Foundation|Internal Revenue Service|Bureau of Reclamation|Social Security Administration
Postal Service|Federal Trade Commission|Export-Import Bank|ExportImport Bank|Export Import Bank|Army Corps of Engineers|Food and Drug Administration
Securities and Exchange Commission|Federal Communications Commission|Bureau of Land Management|National Security Council|Federal Bureau of Investigation
National Aeronautics and Space Administration|Federal Power Commission|Federal Aviation Administration|Office of Economic Opportunity
Bureau of Labor Statistics|National Bureau of Standards|Nuclear Regulatory Commission|National Labor Relations Board|Federal Housing Administration
Forest Service|Naval Academy|Military Academy|Air Force Academy|National Capital Planning Commission|Bureau of Mines|Federal Emergency Management Agency
Information Agency|Office of Technology Assessment|Public Health Service|National Marine Fisheries Service|Geological Survey|Census Bureau
Customs Service|Federal Highway Administration|National Oceanic and Atmospheric Administration|National Security Agency
Federal Energy Regulatory Commission|Federal Deposit Insurance Corporation|Office of Personnel Management|National Highway Traffic Safety Administration
Secret Service|National Weather Service|Fish and Wildlife Service|Civil Service Commission|Federal Election Commission|National Institute of Mental Health
National Cancer Institute|National Transportation Safety Board|National Institute of Standards and Technology|Office of National Drug Control Policy
Federal Maritime Commission|Bureau of Prisons|Tariff Commission|Civil Rights Commission|Environmental Protection Agency|Federal Aviation Agency
Congressional Budget Office|Congressional Research Service|Office of Science and Technology Policy|Arms Control and Disarmament Agency
Supreme Court|Coast Guard|Marine Corps|Air Force|Army|Navy|Armed Forces|Pentagon|White House
Federal Reserve|Federal Reserve Bank""".replace("\n", "|").split("|")
FULL_C2 = """North Atlantic Treaty Organization|United Nations|International Monetary Fund|World Bank|World Trade Organization|European Union|European Community
National Rifle Association|National Association of Manufacturers|Chamber of Commerce|National Governors Association|National League of Cities
National Association of Counties|National Council of Churches|National Press Club|National Football League|National Basketball Association
National Education Association|American Medical Association|American Bar Association|National Association for the Advancement of Colored People
National Federation of Independent Business|National Federation of Independent Businesses""".replace("\n", "|").split("|")

# names that are a single common head word: skipped when followed by another capitalised word ("Army Reserve", "Navy Cross",
# "White House Conference", "Supreme Court Justice"), or preceded by a capitalised word ("Salvation Army", "Ohio Supreme Court")
SHORT = {"Army", "Navy", "Air Force", "Marine Corps", "Coast Guard", "Armed Forces", "Pentagon", "White House", "Supreme Court", "District Court",
         "Court of Appeals", "Postal Service", "Forest Service", "Federal Reserve", "Secret Service", "Treasury Department", "State Department",
         "Defense Department", "Justice Department", "Chamber of Commerce"}
NOT_AFTER = {"Act", "Appropriations", "Authorization", "Reauthorization", "Committee", "Subcommittee", "Bill", "Resolution", "Report", "Amendments", "Medal"}
PREFIX = r"(?:(?:U\.?\s?S\.?|United\s+States)\s+)?"
_ENTRIES = None   # list of (compiled regex, category, is_short)


def _entries():
    global _ENTRIES
    if _ENTRIES is None:
        E = []
        for cat, names in (("C_3", FULL_C3), ("C_2", FULL_C2)):
            for n in sorted(set(x.strip() for x in names if x.strip()), key=lambda s: (-len(s), s)):
                E.append((re.compile(r"(?<![\w.])" + PREFIX + re.escape(n).replace(r"\ ", r"\s+") + r"(?![\w])"), cat, n in SHORT, n))
        for cat, names in (("C_3", ACR_C3), ("C_2", ACR_C2)):
            for n in names:
                E.append((re.compile(r"(?<![\w.-])" + re.escape(n) + r"(?![\w-])"), cat, False, n))
        _ENTRIES = E
    return _ENTRIES


def lookup(text):
    """Exact lookup of a whole extracted text -> category or None (optional leading 'the' / U.S. prefix)."""
    t = re.sub(r"^(?:the\s+)", "", (text or "").strip(), flags=re.I).strip(" ,.;:")
    for rx, cat, short, n in _entries():
        if rx.fullmatch(t):
            return cat
    return None


def body_lexicon_pass(cleaned_words, refs):
    """refs: references already found (LLM + repeat fill + gazetteer).  Re-categorises matching refs IN PLACE and returns NEW refs."""
    if not cleaned_words:
        return []
    joined = " ".join(cleaned_words)
    starts, pos = [], 0
    for w in cleaned_words:
        starts.append(pos); pos += len(w) + 1
    covered = []
    for r in refs:
        text, loc = (r.get("surface_text") or r.get("extracted_text") or "").strip(), r.get("location")
        cat = lookup(r.get("extracted_text"))
        if cat and r.get("category") != cat:
            r["category"] = cat; r["recategorised"] = "lexicon"
        if not text or loc is None or not (1 <= loc <= len(starts)):
            continue
        lo = starts[loc - 1]; window = joined[lo: lo + len(text) + 40]
        i = window.find(text)
        if i < 0: i = window.lower().find(text.lower())
        covered.append((lo + i, lo + i + len(text)) if i >= 0 else (lo, lo + len(cleaned_words[loc - 1])))
    new = []
    hits = []
    for rx, cat, short, n in _entries():
        for m in rx.finditer(joined):
            hits.append((m.start(), m.end(), cat, short, n))
    hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
    for a, b, cat, short, n in hits:
        if any(a < e and b > s for s, e in covered):
            continue
        after = joined[b:b + 40]; before = joined[max(0, a - 40):a]
        nxt = re.match(r"\s+([A-Z][A-Za-z]*)", after)
        if nxt and (short or nxt.group(1) in NOT_AFTER):
            continue
        if n.isupper() or n == "U.N.":
            pw = before.split()[-1:] ; nw = after.split()[:1]
            allcaps = lambda w: bool(w) and re.fullmatch(r"[A-Z]{3,}[.,;:]?", w[0] if isinstance(w, list) else w)
            if (pw and re.fullmatch(r"[A-Z]{3,}", pw[0].strip(".,;:")) ) or (nw and re.fullmatch(r"[A-Z]{3,}", nw[0].strip(".,;:"))):
                continue                                           # inside an ALL-CAPS passage (names/headings): not safe
        if short and not re.match(r"(?:U\.?\s?S\.?|United)", joined[a:b]):
            pw = before.split()
            if pw and pw[-1][:1].isupper() and pw[-1].strip(".,;:").lower() not in {"the"} and not re.fullmatch(r"[A-Z][a-z]*[.!?]", pw[-1]) \
                    and not before.rstrip().endswith((".", "!", "?", ":", ";")):
                continue
        covered.append((a, b))
        new.append({"category": cat, "extracted_text": joined[a:b], "location": joined.count(" ", 0, a) + 1,
                    "source": "body_lexicon", "block_type": None})
    return new
