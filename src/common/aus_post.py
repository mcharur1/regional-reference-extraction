"""Australia post-processing (Python, deterministic, ms per speech). Order: drop_aus -> recategorize_aus -> aus_lexicon_pass.
Rules were mined from 20K speeches' text (frequent entities/boilerplate) and the prompt's decisions, not fitted to the gold."""
import re
try: from common import body_lexicon as bl
except ImportError: import body_lexicon as bl
_N = lambda s: re.sub(r"\s+", " ", re.sub(r"[’']s?\b", "", str(s))).strip(" .,;:").lower()
_N2 = lambda s: re.sub(r"\s+", " ", str(s).replace("’", "'")).strip(" .,;:")

STATES = ("Queensland|Victoria|Victorian|New South Wales|Tasmania|Tasmanian|South Australia|South Australian|Western Australia|Western Australian|"
          "Northern Territory|Australian Capital Territory|Queenslander|Queenslanders|Tasmanians|Victorians|West Australian|West Australians")
PERSONS = ("Morrison|Turnbull|Abbott|Rudd|Gillard|Howard|Hawke|Keating|Fraser|Whitlam|Menzies|Albanese|Hockey|Costello|Beazley|Latham|Hewson|Kennett|"
           "Bracks|Beattie|Bligh|Carr|Rann|Weatherill|Baird|Berejiklian|Andrews|Palaszczuk|Newman|Barnett|Gallop|Court|Brumby|Napthine|Hodgman|Lennon|Rees|Iemma|Keneally|O'Farrell|Perrottet|Minns|Dutton|Shorten|Bowen|Swan|Marles|Frydenberg|Cormann")
PARTY = r"(?:Labor|Liberal|Liberal-National|Coalition|National|Nationals|Greens|Country|Hawke Labor|Howard Liberal)"
DROP_RX = [
  re.compile(r"^(?:the )?Crown$"),                                                                   # bare "the Crown"
  re.compile(r"^(?:the )?government'?s?$", re.I),                                                    # bare "government's"
  re.compile(r"^[A-Za-z' -]+ (?:Liberal )?candidate(?: for [A-Z][\w ]+)?$|^Liberal candidate for [A-Z][\w ]+$"),   # "Narre Warren North candidate"
  re.compile(r"^(?!joint standing|standing)(?:[a-z][\w-]* )+(?:commission|committee|council|panel)$"),                           # all-lowercase generic body: "social security commission"
  re.compile(r"^(?:un-)?(?:Australian|American)(?:ised|isation|ised?)$|^un-Australian$|^Americani[sz](?:ed|ation)$|^Aussie$", re.I),
  re.compile(r"^(?:Western Australia|Victoria|Queensland|New South Wales|South Australia|Tasmania)['’]s (?:Minister|Premier|Treasurer|Attorney)[\w ]*$"),
  re.compile(r"(?:^|\b)(?:joint venture |venture )?partners$", re.I),                               # "Gorgon partners"
  re.compile(r"\b(?:Cup|Championships?|Challenge|Open|Olympics|Olympic Games)$"),                    # sporting competitions are not institutions
  re.compile(r"^(?:the )?ANZACs?$", re.I),
  re.compile(r"^(?:the )?(?!(?:Australian|Commonwealth|Federal|State|Territory|Local|National|Labor|Liberal|Coalition|Federation|Western|Eastern|Northern|Southern|New|South|North|Queensland|Victorian|Tasmanian|Canadian|British|American|US|UK)\b)[A-Z][a-z]+ [Gg]overnment$"),   # "Goss government", "Blair government"
  re.compile(r"^(?:the )?government in [A-Z][\w ]+$", re.I),
  re.compile(r"^(?:the )?(?:Main Committee|Federation Chamber)$", re.I),
  re.compile(r"^(?:the )?(?:Deputy )?(?:Prime Minister|Treasurer|Premier) of [A-Z][\w ]+$"),
  re.compile(r"^(?:[A-Z][\w.]+ )+[A-Z][\w.]*['’]s electorate$"),                                   # "Bob Hawke's electorate"
  re.compile(r"^(?:the )?(?:those |these )?(?:eastern|western|northern|southern|inner|outer) suburbs$", re.I),
  re.compile(r"^(?:a |the )?(?:national |state )?[a-z ]+ (?:advisory )?council$"),                   # lowercase generic council
  re.compile(r"^(?:the )?Defence(?:['’]s)?$"),                                       # bare generic "Defence" (prompt: not extracted)
  re.compile(r"^(?:the )?\d+(?:st|nd|rd|th) Parliament$", re.I),                    # "the 46th Parliament"
  re.compile(r"^(?:the )?(?:Young )?(?:Labor|Liberals?|Nationals|Greens)$", re.I),   # party wing with no place
  re.compile(r"^(?:the )?[A-Z][\w'’-]+ (?:administration|ministry)$"),               # "Bush administration"
  re.compile(r"^(?:the )?NDIS$"),                                                    # scheme acronym
  # faith groups / believers are not institutions (named churches, colleges, associations are kept)
  re.compile(r"^(?:the |a |an |our |their )?(?:(?:entire|whole|local|wider|broader|global|persecuted) )?(?:[A-Z][\w'’-]+ ){0,2}(?:Baha['’]?[ií]s?|Bahá['’]í|Muslims?|Islam|Jews|Jewish|Hindus?|Sikhs?|Buddhists?|Christians?|Catholics?|Anglicans?|Mormons?)(?:['’]s?)?(?: (?:faith|community|communities|families|people|religion|congregation|believers|population))?(?: (?:in|of) [A-Z][\w ]*)?$", re.I),
  # procedural labels for papers and processes, not bodies ("Senate amendments Nos 1, 3", "Senate inquiry", "Birdsville amendment")
  re.compile(r"^(?:the |a |an |this |that |these |those )?(?:(?:Senate|House|Council|Estimates|Joint|Parliamentary|[A-Z][\w'’-]+) )?(?:amendments?|inquir(?:y|ies)|motions?|submissions?)(?: Nos?\.? [\d, and]+)?$", re.I),
  # an ethnic / language word with no place of its own
  re.compile(r"^(?:the )?Tamils?$", re.I),
  re.compile(r"^(?:the )?(?:Bidjigal|Gadigal|Curiwal|Cadigal|Eora|Wangal|Cammeraygal|Darug|Dharug)(?: (?:people|nation|clan|elders?))?$", re.I),
  re.compile(r"^(?:the |a |this |that |these |those )?(?:%s)(?:['’]s)?(?: %s)?(?: federal| state)? (?:government|ministry|opposition|administration|cabinet|years)$" % (PERSONS, PARTY), re.I),
  re.compile(r"^(?:the |a )?(?:federal |state |previous |former |current |last |present |incoming |new )*(?:%s|labor|liberal|coalition|national|nationals|greens|conservative|opposition|howard|rudd|gillard|abbott|turnbull|morrison)(?: and (?:national|liberal|labor))?(?:-national)?(?: federal| state)* (?:government|governments|opposition|ministry|party government)$" % PARTY, re.I),
  re.compile(r"^(?:the |a )?(?:federal |state )?(?:government|governments|opposition|ministry|cabinet|executive|coalition|department|departments|minister|ministers|parliament|parliaments|committee|committees|commission|agency|authority|tribunal|court|courts|regulator|council|board|inquiry|treasurer|attorney-general)$", re.I),
  re.compile(r"^(?:the |a |an )?(?:honourable |hon\.? |right honourable |learned |opposite )*(?:members?|senators?|gentlemen|gentleman|ladies|colleagues?)(?: opposite| on (?:the|this|that) (?:other )?side)?$", re.I),
  re.compile(r"^(?:the |a |our |their )?(?:members? opposite|opposition members|government members|honourable members?|opposition benches|government benches|crossbench(?:ers)?)$", re.I),
  re.compile(r"^(?:the |a |an |some |many |other |those )?(?:union|unions|trade unions?|employer groups?|industry groups?|business groups?|banks|the banks|big banks|churches|community groups|local councils?|councils|schools|hospitals|universities|police|the media|media|press)$", re.I),
  re.compile(r"^(?:the |a )?(?:royal commission|ministerial council|security council|tafe|the pc|public service|aboriginal|indigenous|commonwealth|great hall|non-aligned movement|gene technology regulator|national rural health commissioner|pssap)$", re.I),
  re.compile(r"^(?:the )?(?:bills? digest|rfa|hansard|notice paper|votes and proceedings|explanatory memorandum|budget papers?|appropriation bills?)$", re.I),
  re.compile(r"(?:^| )(?:register of [\w ]+|register|registers|scheme|schemes|fund|funds|program|programs|programme|programmes|review|reviews|strategy|framework|plan|policy)(?:['’]s)?$", re.I),
  re.compile(r"^(?:senator|mr|mrs|ms|miss|dr|honourable|hon\.?|the honourable|the hon\.?|madam|mr deputy|madam deputy)\b(?:(?!\bfor\b)(?!\().)*$", re.I),
  re.compile(r"^(?:the )?(?:member|members|senator|senators) for$", re.I),
]
KEEP_RX = re.compile(r"\b(?:australian|national|state|tasmanian|queensland|victorian|western|south|new south wales|northern|capital)\b.*\b(?:fund|program|scheme|review|plan)\b|"
                     r"\b(?:future fund|building australia fund|medical research future fund|clean energy finance|national disability insurance scheme|ndis)\b", re.I)
# title of a state/territory leader -> the place only (C_1)
TITLE_PLACE = re.compile(r"^(?:the |a )?(?:honourable |hon\.? )?(?:governor|lord mayor|mayor|governor-general)(?: of| in| for)(?: the)? (%s|[A-Z][\w' -]+)$" % STATES, re.I)
STATE_GOV = re.compile(r"^(?:the |a )?(%s)(?:['’]s)?(?: (?:labor|liberal|liberal-national|coalition|national|greens|country))* ?(?:state )?(?:government|ministry|parliament|opposition|cabinet)$" % STATES, re.I)
def is_never(text, cat=None):
    if re.fullmatch(r"(?:the )?NDIS", _N2(text)): return True
    t = _N2(text)
    if not t: return True
    if KEEP_RX.search(t): return False
    if any(rx.search(t) for rx in DROP_RX): return True
    t2 = re.sub(r"['’]s$", "", t)                                   # "Morrison government's" -> test the bare form too
    return t2 != t and any(rx.search(t2) for rx in DROP_RX)
def drop_aus(refs):
    out = []
    for r in refs:
        t = r["extracted_text"]
        m = TITLE_PLACE.match(_N2(t)) or STATE_GOV.match(_N2(t))
        if m:
            place = m.group(1)
            if re.fullmatch(STATES, place, re.I) or re.fullmatch(r"[A-Z][\w' -]+", place):
                r = dict(r); r["extracted_text"] = place.strip(); r["category"] = "C_1"; r["recategorised"] = "title_place"
                out.append(r); continue
        if r.get("source", "llm") == "llm" and r.get("location", 0) is None: continue   # not found verbatim in the speech: model leakage / hallucination
        if is_never(t, r.get("category")): continue
        out.append(r)
    return out

# ---- recategorisation ----
ELECT = re.compile(r"^(?:the )?(?:(?:deputy )?(?:premier|chief minister|treasurer|attorney-general|minister|leader of the opposition) (?:of|for) (?:the )?[A-Z][\w' -]*)|(?:(?:federal )?(?:division|electorate|seat|district)s? of [A-Z][\w' -]*|(?:[A-Z][\w'-]*(?: [A-Z][\w'-]*)* (?:federal )?(?:electorate|division|seat))|(?:(?:honourable |hon\.? )?members? for [A-Z][\w' ,.-]*)|(?:senators? for [A-Z][\w' -]*))$", re.I)
ALWAYS_C1 = re.compile(r"^(?:australia|australians?|australia['’]s|australians['’]|united states|u\.?s\.?a?\.?|us|united kingdom|uk|u\.?k\.?|america|americans?|britain|british|"
                       r"new zealand|nsw|wa|vic|qld|sa|tas|nt|act|new south wales|queensland|victoria|tasmania|south australia|western australia|northern territory|"
                       r"australian capital territory)$", re.I)
# a named road / bridge / tunnel is a place (C_1)
ROAD = re.compile(r"^(?:the )?(?!Main Roads)(?:[A-Z][\w'’.&-]*\s+){1,4}(?:Motorway|Highway|Freeway|Expressway|Bridge|Tunnel|Road|Interchange|Parkway|Causeway|Link)$")
# members of parliament named by a state / demonym ("Western Australian members") are C_3
MEMBER_DEMONYM = re.compile(r"^(?:the )?(?:federal |state )?(?:(?:New South Wales|Victorian|Queensland|Western Australian|South Australian|Tasmanian|Territorian|ACT|NSW|WA|Northern Territory)\s+)(?:Labor |Liberal |National |Coalition |Greens )?(?:federal )?(?:members?|senators?)(?: (?:from|of|for) [\w ]+)?$", re.I)
# a named building / structure / venue / site is C_2 whoever owns or runs it (national parks stay C_1)
BUILDING = re.compile(r"^(?:the )?(?:(?:[A-Z][\w'’.&-]*\s+){0,5}(?:Arcare|Airport|Stadium|Oval|Mall|Barracks|Memorial|Cathedral|Opera House|Town Hall|Civic Centre|Cultural Precinct|Cultural Centre|Shopping Centre|Parliament House|National Park|Prison)|(?:[A-Za-z][\w'’.&-]*\s+){0,5}(?:shopping centre|prison|jail|airport|stadium|cathedral|cultural precinct|cultural centre)|Westfield\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?|(?:RAAF |Army |Navy )?Base\s+[A-Z][a-z]+|Australian War Memorial|War Memorial|Parliament House|Australian Parliament House)(?:\s+(?:in|at)\s+[A-Z][\w -]*)?$")
_FED = None
def _fed():
    global _FED
    if _FED is None: _FED = {n.lower() for n in (C3 if isinstance(C3, (list, tuple, set)) else C3.split("|")) if len(n) >= 3}
    return _FED
PARTY_RX = re.compile(r"\b(?:Liberal|Labor|National|Nationals|Greens|Country|Democrats|One Nation) Party\b|\bALP\b|\bLNP\b|\bBranch of the (?:Liberal|Labor)", re.I)
POSS_PHRASE = re.compile(r"^(Australia|United States|America|Britain|Queensland|Victoria|Tasmania|New South Wales|South Australia|Western Australia|Canada|China|Indonesia)['’]s\s+[a-z].*$")
PREMIER = re.compile(r"^(?:the )?(%s)(?:['’]s)? (?:Premier|Treasurer|Governor|Opposition Leader)$" % STATES, re.I)
REGIONAL = re.compile(r"^(?:the )?(?:regional|rural|outback|remote)(?: and (?:regional|rural|remote))? (Australia|Queensland|Victoria|New South Wales|Tasmania|Western Australia|South Australia)$", re.I)
TAILPOSS = re.compile(r"^([A-Z][\w&.-]*(?: [A-Z][\w&.-]*)*)['’]s [a-z][\w-]* (?:\S+ ){1,}\S+$")
def recategorize_aus(refs):
    for r in refs:
        t0 = r["extracted_text"]
        m = PREMIER.match(t0)
        if m: r["extracted_text"], r["category"], r["recategorised"] = m.group(1), "C_1", "premier_to_place"
        m = REGIONAL.match(t0)
        if m: r["extracted_text"], r["category"], r["recategorised"] = m.group(1), "C_1", "regional_prefix"
        m = TAILPOSS.match(r["extracted_text"])
        if m and r.get("category") in ("C_2", "C_3"): r["extracted_text"], r["recategorised"] = m.group(1), "possessive_tail"
        elif r.get("category") == "C_3" and re.fullmatch(r"[A-Z][\w &.-]+['’]s", r["extracted_text"]): r["extracted_text"] = re.sub(r"['’]s$", "", r["extracted_text"])
        if r.get("category") == "C_1":
            m = POSS_PHRASE.match(r["extracted_text"])
            if m: r["extracted_text"] = m.group(1); r["recategorised"] = "possessive_phrase"
        elif PARTY_RX.search(r["extracted_text"]) and r.get("category") == "C_2" and not re.search(r"Church|College|School|Club|Association", r["extracted_text"]):
            r["category"] = "C_3"; r["recategorised"] = "party"
        t = _N2(r["extracted_text"])
        if r.get("category") == "C_1" and re.search(r"['’]s?$", r["extracted_text"]) and len(r["extracted_text"]) > 3:
            r["extracted_text"] = re.sub(r"['’]s?$", "", r["extracted_text"]); r["recategorised"] = "possessive"
        t = _N2(r["extracted_text"])
        if ROAD.match(t) and r["category"] != "C_1":
            r["category"] = "C_1"; r["recategorised"] = "road"
        elif MEMBER_DEMONYM.match(t) and r["category"] != "C_3":
            r["category"] = "C_3"; r["recategorised"] = "member_demonym"
        elif r["category"] == "C_2" and t.lower() in _fed():
            r["category"] = "C_3"; r["recategorised"] = "federal_body"
        elif BUILDING.match(t) and not re.search(r"National Park$", t) and r["category"] != "C_2":
            r["category"] = "C_2"; r["recategorised"] = "building"
        elif re.search(r"National Park$", t) and r["category"] != "C_1":
            r["category"] = "C_1"; r["recategorised"] = "park"
        elif ALWAYS_C1.match(t) and r["category"] != "C_1":
            r["category"] = "C_1"; r["recategorised"] = "aus_c1"
        elif ELECT.match(t) and r["category"] != "C_3":
            r["category"] = "C_3"; r["recategorised"] = "electorate"
    return refs

# ---- lexicon (unambiguous federal bodies C_3; always-places C_1; non-federal known bodies C_2) ----
C1 = "Australia|Australians|Australian|Australia's|Australia’s|Australians'|Australians’|Northern Australia|Queensland|New South Wales|South Australia|Western Australia|Tasmania|Northern Territory|Australian Capital Territory|Canberra|Sydney|Melbourne|Brisbane|Perth|Adelaide|Hobart|Darwin|United States|United Kingdom|New Zealand|NSW|WA|NT|ACT|Qld|Tas|Britain|China|Japan|Indonesia|Papua New Guinea|Pacific".split("|")
C3 = ("Australian Strategic Policy Institute|ASPI|Defence Materiel Organisation|DMO|defence forces|Defence forces|COAG|Council of Australian Governments|Murray-Darling Basin Commission|Murray-Darling Basin Authority|Worksafe Australia|Australian Hearing|Department of Employment, Education and Training|Department of Employment and Workplace Relations|Department of Employment|defence department|Defence Department|armed forces|Australian parliament|Australian government|Treasury|Reserve Bank|Reserve Bank of Australia|Defence Force|Australian Defence Force|ADF|Army|Navy|Air Force|Royal Australian Navy|Australian Public Service|"
      "Centrelink|Productivity Commission|High Court|High Court of Australia|Federal Court|Federal Magistrates Court|Family Court|Australian Federal Police|Federal Police|AFP|"
      "Australian Taxation Office|Taxation Office|ATO|ASIC|ABS|ACCC|APRA|ASIO|CSIRO|ABC|SBS|NBN|National Broadband Network|ALP|Australian Bureau of Statistics|Australian Securities and Investments Commission|"
      "Australian Competition and Consumer Commission|Australian Electoral Commission|Australian National Audit Office|Fair Work Commission|Fair Work Australia|Fair Work Ombudsman|Administrative Appeals Tribunal|"
      "Australia Post|Infrastructure Australia|Parliamentary Budget Office|Services Australia|Tourism Australia|Commonwealth Ombudsman|Australian Research Council|"
      "Australian Crime Commission|National Crime Authority|Child Support Agency|Parliamentary Library|Department of Defence|Department of Foreign Affairs and Trade|Department of Health|Department of Education|"
      "Department of Human Services|Department of Social Services|Department of Veterans' Affairs|Department of Veterans’ Affairs|Attorney-General's Department|Australian Labor Party|Labor Party|Liberal Party|National Party|"
      "Australian Greens|Australian Democrats|Liberal-National Party|Australian Industrial Relations Commission|Industrial Relations Commission|Australian Building and Construction Commission|"
      "Human Rights Commission|Human Rights and Equal Opportunity Commission|Australian Institute of Health and Welfare|National Health and Medical Research Council|Great Barrier Reef Marine Park Authority|Defence Housing Authority").split("|")
# parties are C_3 only when the name holds a place/demonym -> handled by prompt; keep party names OUT of lexicon fill
PARTIES = {"Labor Party", "Liberal Party", "National Party", "Australian Labor Party", "ALP", "Australian Greens", "Australian Democrats", "Liberal-National Party"}
C3 = [x for x in C3 if x not in PARTIES - {"Australian Labor Party", "ALP", "Australian Greens", "Australian Democrats", "Liberal-National Party"}] 
C3 = [x for x in C3 if x not in ("Labor Party","Liberal Party","National Party")]
SHORT_C3 = {"Army", "Navy", "Air Force", "Treasury", "ABC", "SBS", "WA", "NT", "ACT", "AFP", "ADF"}
C2 = "Commonwealth Bank|Australian Parliament House|Parliament House|Australian War Memorial|War Memorial|Norris Barracks|RAAF Base Amberley|The Australian|Australian Financial Review|Courier-Mail|Sydney Morning Herald|The Age|Woolworths|Coles|Qantas|BHP|Telstra|Bunnings|Westfield|Optus|Fairfax|News Limited|News Corporation|Business Council of Australia|Australian Chamber of Commerce and Industry|National Farmers Federation|Australian Industry Group|Australian Workers Union|Health Services Union|World Bank|European Union|OECD|NATO|IMF|World Health Organisation|National Press Club|University of Queensland|Monash University|Australian National University|University of Sydney|Deakin University|James Cook University|Brisbane City Council|Soviet Union".split("|")
_E = None
def _entries():
    global _E
    if _E is None:
        E = []
        for cat, names in (("C_2", C2), ("C_3", C3), ("C_1", C1)):
            for n in sorted(set(names), key=lambda s: (-len(s), s)):
                rx = re.compile(r"(?<![\w.'’-])" + re.escape(n).replace(r"\ ", r"\s+") + (r"(?![\w-])" if n.endswith(("'s", "’s", "'", "’")) else r"(?:['’]s?)?(?![\w-])" if cat == "C_1" else r"(?![\w-])"))
                E.append((rx, cat, n in SHORT_C3, n))
        _E = E
    return _E
def aus_lexicon_pass(cleaned_words, refs):
    saved = bl._ENTRIES; bl._ENTRIES = _entries()
    try:
        new = bl.body_lexicon_pass(cleaned_words, refs)
    finally:
        bl._ENTRIES = saved
    for r in new: r["source"] = "aus_lexicon"
    for r in new:
        if r.get("category") == "C_1" and len(r["extracted_text"]) > 3: r["extracted_text"] = re.sub(r"['’]s?$", "", r["extracted_text"])
    return new
def apply_aus_post(cleaned_words, refs):
    refs = recategorize_aus(drop_aus(refs))
    return refs + aus_lexicon_pass(cleaned_words, refs)


# ---- pre-filter: skip speeches that cannot contain a reference (no LLM call) ----
_STOP = set("""Mr Mrs Ms Miss Dr Hon Honourable Madam Speaker Deputy President Chair Chairman House Question Bill Order Parliament Government Opposition Prime Minister Treasurer Leader Senate Labor Liberal Liberals Coalition Greens National Party Nationals Federation Chamber Notice Paper Debate Motion Amendment Amendments Act Schedule Clause Section Committee Commission Report Standing Time Yes No I I'm I'll I've It's The This That These Those There They We You He She But And If When What Why How Is Are Do Does Did Will Would Can Could Should Shall May Might Not Hear Please Thank Thanks Rubbish Withdraw Leave Seconded Agreed Negatived Resolved Adjourned Documents Presented Tabled Petitions Ministerial Statements Matters Public Importance Members Statements Constituency Question Answer Ruling Point Personal Explanation Misrepresentation Sir Right Hon Lady Gentleman Member Members Senator Senators Attorney-General Shadow Parliamentary Secretary Assistant Special Industrial Relations Workplace Small Business Employment Health Education Finance Defence Foreign Affairs Trade Tourism Transport Infrastructure Environment Energy Resources Agriculture Fisheries Forestry Immigration Citizenship Indigenous Communications Arts Sport Veterans' Ageing Families Housing Community Services Regional Development Local Territories Justice Customs Home Aboriginal Torres Strait Islander""".split())
_SENT = re.compile(r'(?:^|[.!?:;\u2014\u2013\-]\s+|\s\u2014\s|[\u201c"(]\s*)$')
_TRIG = re.compile(r"\b(?:member|members|senator|senators)\s+for\b|\belectorate\b|\bseat of\b|\barmed forces\b|\bdefence department\b|\bnavy\b|\barmy\b|\bair force\b", re.I)
def has_candidate(text):
    """False only when the speech has no capitalised word inside a sentence (apart from common
    parliamentary words) and none of the member/electorate/force phrases: nothing to extract."""
    t = text if isinstance(text, str) else ""
    if _TRIG.search(t): return True
    for m in re.finditer(r"\b[A-Z][A-Za-z'\u2019\-]*\b", t):
        if m.group(0) in _STOP: continue
        pre = t[:m.start()]
        if not pre.strip() or _SENT.search(pre): continue
        return True
    return False


def context_filter(cleaned_words, refs):
    """Text-aware drops (need the speech): acronyms that collide with a body name, and places that only occur inside an agreement's name."""
    text = " ".join(cleaned_words) if not isinstance(cleaned_words, str) else cleaned_words
    keep = []
    for r in refs:
        t = r["extracted_text"].strip()
        if re.fullmatch(r"(?:ASICs?|MSICs?)", t) and not re.search(r"Securities and Investments", text):
            continue                                    # aviation / maritime security identification card, not the regulator
        if r.get("category") == "C_1" and re.fullmatch(r"Paris|Kyoto|Geneva|Vienna|Rome|Montreal|Kigali|Doha", t):
            occ = [m for m in re.finditer(r"\b%s\b" % re.escape(t), text)]
            nested = [m for m in occ if re.match(r"\W*(?:Protocol|Agreement|accord|Accord|Treaty|Convention|Declaration|Climate|target|commitments?)\b", text[m.end():m.end() + 25]) or re.search(r"(?:Treaty|Convention|Declaration|Protocol|Agreement) of $", text[max(0, m.start() - 25):m.start()])]
            if occ and len(nested) == len(occ):
                continue
        keep.append(r)
    return keep
