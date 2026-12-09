"""Switzerland post-processing (deterministic).  Applied to the LLM output before the repeat fill.

drop_che: removes extractions the prompt says are NEVER references but the model still returns: the bare federal institutions and
chambers with no further detail ("der Bundesrat", "le Conseil fédéral", "il Consiglio federale", "Conseil des États", "Ständerat",
"Bundesversammlung", "la Confédération", "der Bund" ...).  Exact whole-string match after removing a leading article or
preposition-article ("le", "du", "des", "der", "des", "dem", ...) and case; never a substring, so "Schweizerische Eidgenossenschaft",
"Bundesrat Keller (ZH)" or "Rat der Stadt Bern" are untouched.
"""
import re

_ART = re.compile(r"^(?:l['’]\s?|le |la |les |du |des |de la |de l['’]\s?|au |aux |der |die |das |des |dem |den |vom |im |il |lo |i |gli |del |dell['’]\s?|della |al |alla |dal )+")
_N = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", _ART.sub("", re.sub(r"\s+", " ", str(s).strip().lower())))).strip()

BARE = {
    # government
    "bundesrat", "bundesrats", "bundesrates", "bundesräte", "bundesrätin", "conseil fédéral", "conseil federal", "consiglio federale", "alto consiglio federale",
    "conseil fédéral suisse", "bundesregierung", "gouvernement fédéral", "governo federale", "regierung", "gouvernement", "governo",
    # chambers / parliament
    "nationalrat", "nationalrates", "nationalrats", "ständerat", "ständerates", "ständerats", "conseil national", "conseil des etats", "conseil des états",
    "consiglio nazionale", "consiglio degli stati", "consiglio de gli stati", "bundesversammlung", "vereinigte bundesversammlung",
    "assemblée fédérale", "assemblee federale", "assemblea federale", "parlament", "parlement", "parlamento",
    "grosser rat", "grand conseil", "gran consiglio",
    # the state itself, bare
    "bund", "confédération", "confederation", "confederazione",
    # generic labels for the federal administration / both chambers / a bare committee of a chamber / the whole Federal Council
    "bundesverwaltung", "administration fédérale", "amministrazione federale", "chambres fédérales", "chambre fédérale", "camere federali", "eidgenössische räte",
    "gesamtbundesrat", "eidgenossenschaft", "commission du conseil des etats", "commission du conseil national", "commissione del consiglio degli stati", "nationalrätliche kommission", "ständerätliche kommission", "commission de rédaction", "kommission des nationalrates", "kommission des ständerates", "kommission des nationalrats", "kommission des ständerats",
    "commission du conseil national", "commission du conseil des états", "commissione del consiglio nazionale", "commissione del consiglio degli stati",
    # an unnamed bureau / inquiry committee is a generic label, not a named body
    "bureau", "bureau de chaque conseil", "iv", "ahv", "avs", "alv", "nachrichtendienst", "commission d enquête", "commissions d enquête", "commissione d inchiesta", "commissioni d inchiesta", "untersuchungskommission", "untersuchungskommissionen",
}

# the parliamentary group of a party is only the party under another name (the prompt: POLITICAL PARTIES); kept only if the name has a place/demonym
_GROUP = re.compile(r"^(?:(?:[\w\-]+[\- ])?fraktion(?: [\w\-/ ]+)?|groupe [\w\-éèêô' ]+|gruppo [\w\-éèê' ]+)$")
_GROUP_PARTY = re.compile(r"socialiste|démocrate|radical|libéral|vert|écologiste|udc|pdc|plr|\bps\b|socialista|liberale|radicale|democristian|verde|verdi|ppd|"
                          r"svp|sp|fdp|cvp|gps|glp|bdp|evp|cvp|mitte|grünliberal|grün|sozialdemokrat|freisinnig|liberal|christlichdemokrat|volkspartei|\bpdc\b|\bppd\b")
_PLACE_IN_GROUP = re.compile(r"schweiz|suisse|svizzer|kanton|canton|cantone|\bbern|zürich|genève|vaud|ticin|fribourg|basel|bâle|luzern|lucern")


# a service named only by its common noun (no place, no name) is never a reference; the armed forces are the exception and are not listed
GENERIC = {"polizei", "police", "polizia", "feuerwehr", "pompiers", "pompieri", "vigili del fuoco", "zivilschutz", "protection civile", "protezione civile", "rettungsdienste", "services de secours", "servizi di soccorso",
           "spital", "spitäler", "hôpital", "hôpitaux", "ospedale", "ospedali", "schule", "schulen", "école", "écoles", "scuola", "scuole"}


_TITLE_PERSON = re.compile(r"^(?:Herr(?:en)? )?(?:Bundesr(?:at|ät|ätin|äte)|conseill(?:er|ère) fédéra(?:l|le)|consigliere federale)\s+[A-ZÄÖÜÉ][\w\-. ]*$")


_MOTION = re.compile(r"^(?:ordnungsantrag|initiative parlementaire|parlamentarische initiative)\b", re.I)   # a motion or parliamentary initiative is a document, not a body


def is_bare_che(text):
    if _MOTION.match(str(text).strip()):
        return True
    if _TITLE_PERSON.match(str(text).strip()) and "(" not in str(text):   # a federal councillor's title + name, no place: a person, not a reference
        return True
    n = _N(text)
    if n in BARE or n in GENERIC:
        return True
    if _GROUP.match(n) and _GROUP_PARTY.search(n) and not _PLACE_IN_GROUP.search(n):
        return True
    return False


_ELIDED = re.compile(r"^[lL]['’](?=[\w])")


def drop_che(refs):
    """Drops the bare institutions / generic services and removes a leading elided article ("l'OTAN" -> "OTAN"): the article is not part of the name."""
    out = []
    for r in refs:
        if is_bare_che(r["extracted_text"]):
            continue
        t = r["extracted_text"]
        if _EU_COMPOUND.match(t):                       # "EU-Raum", "EU-Bürger": only the organization inside the compound is the reference
            r["extracted_text"] = "EU"; r["category"] = "C_2"
            if r.get("surface_text"):
                r["surface_text"] = "EU"
            out.append(r); continue
        if t in _FED_ACR_SET and r.get("category") != "C_3":   # a federal state body named by its acronym is always C_3
            r["category"] = "C_3"
        if r.get("category") == "C_3" and _ENTITY_RX.match(t):  # own legal entity (company, foundation, university, broadcaster, bank): C_2
            r["category"] = "C_2"
        if r.get("category") == "C_2" and t in _COUNTRY:        # a country name is a place
            r["category"] = "C_1"
        t = r["extracted_text"]
        if _ELIDED.match(t) and len(t) > 3:
            r["extracted_text"] = t[2:]
            if r.get("surface_text") and _ELIDED.match(r["surface_text"]):
                r["surface_text"] = r["surface_text"][2:]
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# Deterministic recall pass (after the repeat fill): mentions the prompt says are ALWAYS extracted but the model drops in long speeches.
#   C_1  Schweiz / Suisse / Svizzera and the Swiss demonym forms
#   C_3  the Swiss armed forces ("Armee", "armée", "esercito"), the standing committees and delegations of the federal Parliament
#        (official list, three languages) and their acronyms
# A hit is added only when it does not overlap a reference that is already there, so "Schweizerische Nationalbank" or "Armée suisse"
# extracted whole by the model are never split.
# ---------------------------------------------------------------------------
_LB = r"(?<![\w\-])"                       # an elision apostrophe is fine: l'armée, d'Italie
_LA = r"(?![\w\-])"
_COMMITTEES = [
    # DE
    "Finanzkommission", "Geschäftsprüfungskommission", "Kommission für Rechtsfragen", "Kommission für Wirtschaft und Abgaben",
    "Kommission für soziale Sicherheit und Gesundheit", "Kommission für Umwelt, Raumplanung und Energie", "Kommission für Verkehr und Fernmeldewesen",
    "Kommission für Wissenschaft, Bildung und Kultur", "Sicherheitspolitische Kommission", "Aussenpolitische Kommission", "Staatspolitische Kommission",
    "Begnadigungskommission", "Immunitätskommission", "Redaktionskommission", "Gerichtskommission", "Finanzdelegation", "Geschäftsprüfungsdelegation",
    # FR
    "commission des finances", "commission de gestion", "commission des affaires juridiques", "commission de l'économie et des redevances",
    "commission de la sécurité sociale et de la santé publique", "commission de l'environnement, de l'aménagement du territoire et de l'énergie",
    "commission des transports et des télécommunications", "commission de la science, de l'éducation et de la culture", "commission de la politique de sécurité",
    "commission de politique extérieure", "commission des institutions politiques", "commission des grâces", "commission de rédaction",
    "commission judiciaire", "délégation des finances", "délégation des commissions de gestion",
    # IT
    "commissione delle finanze", "commissione della gestione", "commissione degli affari giuridici", "commissione dell'economia e dei tributi",
    "commissione della sicurezza sociale e della sanità pubblica", "commissione dell'ambiente, della pianificazione del territorio e dell'energia",
    "commissione dei trasporti e delle telecomunicazioni", "commissione della scienza, dell'educazione e della cultura", "commissione della politica di sicurezza",
    "commissione della politica estera", "commissione delle istituzioni politiche", "commissione di redazione", "delegazione delle finanze",
]
_COMMITTEE_ACR = ["WAK", "SGK", "UREK", "KVF", "WBK", "SiK", "APK", "SPK", "GPK", "GPDel", "FinDel", "CEATE", "CSSS", "CSEC", "CAPTE", "CIP"]
_FOREIGN = re.compile(r"^(?:französ|deutsch|russ|amerikan|italien|british|chines|israel|türk|syr|ukrain|spanisch|österreich|franç|allemand|américain|britanniq|chinois|"
                      r"israélien|turc|ukrainien|espagnol|autrichien|francese|tedesc|russ|americ|britann|cines|israelian|turc|spagnol|austriac|europä|europ|nato|otan)", re.I)
# federal bodies named by their acronym (C_3); a following hyphen is allowed ("SBB-Waggons" gives "SBB")
_FED_ACR = ["VBS", "DDPS", "EDA", "DFAE", "EDI", "EFD", "DFF", "EJPD", "DFJP", "UVEK", "DETEC", "WBF", "DEFR",
            "BASPO", "Baspo", "GRD", "K\\+W", "SECO"]
# federally owned or funded bodies with their own legal personality are C_2 (part of the state = C_3, own legal entity = C_2)
_ENTITY_ACR = ["SBB", "CFF", "FFS", "ETH", "EPFL", "SNB", "BNS", "SRG", "SRF", "RTS", "RSI", "RUAG", "BLS", "PTT", "EWR", "EWG", "ITU", "Gatt", "GATT"]
_ENTITY_SHORT = ["Nationalbank", "Banque nationale suisse", "Banca nazionale svizzera", "Schweizerische Nationalbank", "Nationalfonds", "Pro Helvetia", "Stiftung Pro Helvetia",
                 "Schweiz Tourismus", "Radio Schweiz International", "Landesmuseums?", "Swisscom", "PostAuto", "Postauto", "Postauto AG", "BLS AG", "Fipoi"]
_ENTITY_RX = re.compile(r"^(?:SBB|CFF|FFS|ETH|EPFL|SNB|BNS|SRG(?: SSR)?|SRF|RTS|RSI|RUAG|BLS(?: AG)?|PTT|Swisscom|Post[Aa]uto(?: AG)?|(?:Die |La )?(?:Schweizerische )?Post|La Poste(?: [Ss]uisse)?|La Posta|Poste|Posta|Post|ferro ?vie federali(?: svizzere)?|[ÉE]coles? polytechniques? f[ée]d[ée]rales?|EPF|Politecnici federali|Hochschulen? der ETH|"
                        r"(?:Schweizerische )?Nationalbank|Schweizerische Nationalbank|Banque nationale(?: suisse)?|Banca nazionale(?: svizzera)?|(?:Stiftung )?Pro Helvetia|Schweiz(?:erischer)? (?:Tourismus|Nationalfonds)|"
                        r"Nationalfonds|Radio Schweiz International|Schweizerische Bundesbahnen|Chemins de fer fédéraux(?: suisses)?|Ferrovie federali svizzere|ETH Zürich|ETH Lausanne|"
                        r"Eidgenössische Technische Hochschule|École polytechnique fédérale|Politecnico federale|Schweizer(?:isches)? Landesmuseum|Fipoi)$", re.I)
_COUNTRY = {"USA", "US", "Japan", "Sowjetunion", "UdSSR", "Vereinigte Staaten", "États-Unis", "Etats-Unis", "Stati Uniti", "Russland", "Russie", "China", "Chine", "Israel"}
# a place or institution inside a compound: "Schengen-Abkommen", "Schengener Abkommen", "EU-Bürger"
_COMPOUND = [(r"N\d{1,2}", "C_1", "road"), (r"Schengen(?:er)?", "C_1", "compound"), (r"EU(?=-[A-Za-zÄÖÜäöü])", "C_2", "compound")]
_FED_ACR_SET = set(_FED_ACR) | {"K+W"}
_EU_COMPOUND = re.compile(r"^EU-[A-Za-zÄÖÜäöüß]")
# short forms of federal bodies the model drops (C_3), three languages
_FED_SHORT = ["Bundesgericht(?:s|es)?", "Bundesstrafgericht", "Bundesverwaltungsgericht",
              "Bundesanwaltschaft", "Bundeskanzlei", "(?:Eidgenössische )?Finanzkontrolle", "Finanzdepartement", "Militärdepartement", "Volkswirtschaftsdepartement",
              "Justizdepartement", "Wettbewerbskommission", "EMD", "EVD", "EJPD", "EFD", "EDI", "UVEK", "WBF"]
# a member of parliament named through the canton: "Herrn Leuenberger-Solothurn", "Fischer-Bern" (surname-canton, hyphenated)
_CANTONS = r"(?:Zürich|Bern|Luzern|Uri|Schwyz|Obwalden|Nidwalden|Glarus|Zug|Freiburg|Solothurn|Basel|Schaffhausen|Appenzell|St\.Gallen|Graubünden|Aargau|Thurgau|Tessin|Waadt|Wallis|Neuenburg|Genf|Jura|Sursee|Thun|Winterthur|Seengen)"
_MP = r"(?:Herrn?|Frau|Kollege|Kollegen|Kollegin) [A-ZÄÖÜ][a-zäöüß]+(?:-[A-ZÄÖÜ][a-zäöüß]+)?-" + _CANTONS
# a member named in the record as "Surname Firstname (Party, CANTON)" or, in older records, "Herr Surname-Place"
_MP_LABEL = r"[A-ZÄÖÜ][\wäöüß\-]+ [A-ZÄÖÜ][\wäöüß]+ \((?:[A-Z]{1,4}), (?:[A-Z]{2})\)"
_MP_HERR = r"Herrn? [A-ZÄÖÜ][a-zäöüß]+-[A-ZÄÖÜ][a-zäöüß]{3,}"
_ENTRIES = None


def _entries():
    global _ENTRIES
    if _ENTRIES is None:
        E = []
        E.append((re.compile(_LB + r"(?:Schweiz|Suisse|Svizzera)" + _LA), "C_1", "country"))
        E.append((re.compile(_LB + r"(?:[Ss]chweizer(?:in(?:nen)?|n|s)?|[Ss]chweizerisch\w{0,4}|[Ss]uisses?|[Ss]vizzer[aeio]|[Ss]vizzer[ie])" + _LA), "C_1", "demonym"))
        E.append((re.compile(_LB + r"(?:Armee|armée|Armée|esercito|Esercito)" + _LA), "C_3", "army"))
        for n in sorted(_COMMITTEES, key=len, reverse=True):
            first = re.escape(n[0]) if not n[0].isalpha() else "[" + n[0].upper() + n[0].lower() + "]"
            E.append((re.compile(_LB + first + re.escape(n[1:]).replace(r"\ ", r"\s+").replace("'", "['’]") + r"(?:-[NS])?" + _LA), "C_3", "committee"))
        for a in _COMMITTEE_ACR:
            E.append((re.compile(_LB + re.escape(a) + r"(?:-[NS])?" + _LA), "C_3", "committee_acr"))
        for a in _FED_ACR:
            E.append((re.compile(_LB + a + r"(?![\w])(?!\.\w)"), "C_3", "fed_acr"))
        for a in _ENTITY_ACR:
            E.append((re.compile(_LB + a + r"(?![\w])(?!\.\w)"), "C_2", "entity_acr"))
        for s_ in _ENTITY_SHORT:
            E.append((re.compile(_LB + s_ + r"(?![\w])"), "C_2", "entity_short"))
        E.append((re.compile(_LB + r"EG(?=-[A-Za-zÄÖÜäöü])"), "C_2", "compound"))
        E.append((re.compile(_LB + r"Bundesamt(?:es)? für [A-ZÄÖÜ][\wäöüß]+(?: und [A-ZÄÖÜ][\wäöüß]+)?(?![\w])"), "C_3", "fed_short"))
        for pat, cat, kind in _COMPOUND:
            E.append((re.compile(_LB + pat + r"(?![\w])"), cat, kind))
        for s in _FED_SHORT:
            E.append((re.compile(_LB + s + r"(?![\w])"), "C_3", "fed_short"))
        E.append((re.compile(_LB + _MP + r"(?![\w])"), "C_3", "mp_canton"))
        E.append((re.compile(_LB + _MP_LABEL), "C_3", "mp_canton"))
        E.append((re.compile(_LB + _MP_HERR + r"(?![\w\-])"), "C_3", "mp_canton"))
        E.append((re.compile(_LB + r"(?:Biga|BIGA)" + _LA), "C_3", "fed_acr"))
        E.append((re.compile(_LB + r"SGB" + _LA), "C_2", "entity_acr"))
        E.append((re.compile(_LB + r"Militär" + _LA), "C_3", "army"))
        E.append((re.compile(_LB + r"[Ss]chweizer(?:franken|volk|bürger|pass|bevölkerung|markt|landwirtschaft|armee|wirtschaft|industrie)\w*(?![\w])"), "C_1", "demonym_comp"))
        # regional/Swiss-wide adjectives built with a prefix ("gesamtschweizerisch", "deutschschweizerisch", "Westeuropa", "westeuropäisch")
        E.append((re.compile(_LB + r"(?:[Gg]esamt|[Dd]eutsch|[Ww]elsch|[Ii]nner|[Nn]ord|[Oo]st|[Ww]est|[Ss]üd)schweizerisch\w{0,4}(?![\w])"), "C_1", "demonym_prefix"))
        E.append((re.compile(_LB + r"(?:[Ww]est|[Oo]st|[Ss]üd|[Nn]ord|[Mm]ittel)(?:europa|europäisch\w{0,4})(?![\w])"), "C_1", "region_prefix"))
        from common.che_demonyms import DEMONYM_RX
        E.append((DEMONYM_RX, "C_1", "demonym2"))
        _ENTRIES = E
    return _ENTRIES


def che_lexicon_pass(cleaned_words, refs):
    """refs: the references found so far (LLM + repeat fill); returns NEW refs for the missed lexicon mentions."""
    if not cleaned_words:
        return []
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
        if i < 0:
            i = window.lower().find(text.lower())
        covered.append((lo + i, lo + i + len(text)) if i >= 0 else (lo, lo + len(cleaned_words[loc - 1])))
    hits = []
    for rx, cat, kind in _entries():
        for m in rx.finditer(joined):
            hits.append((m.start(), m.end(), cat, kind))
    hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
    new = []
    for a, b, cat, kind in hits:
        if any(a < e and b > s for s, e in covered):
            continue
        if kind == "army":                                   # a foreign army is C_2, not this rule
            nxt = joined[b:b + 30].split()[:1]; prv = joined[max(0, a - 30):a].split()[-1:]
            if (nxt and _FOREIGN.match(nxt[0])) or (prv and _FOREIGN.match(prv[0])):
                continue
        covered.append((a, b))
        new.append({"category": cat, "extracted_text": joined[a:b], "location": joined.count(" ", 0, a) + 1,
                    "source": "che_lexicon", "block_type": None})
    return new
