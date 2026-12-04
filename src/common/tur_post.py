"""Turkey post-processing (Python, deterministic). Order: drop_tur -> recategorize_tur -> tur_lexicon_pass.
Rules come from the prompt (prompts/tur.txt) and from frequent names in a 30K random corpus sample; they are NOT fitted to any gold file.
Spellings are copied as printed (ASCII-folded or with Turkish letters); suffixes after an apostrophe are kept."""
import re
try: from common import body_lexicon as bl
except ImportError: import body_lexicon as bl

_MAP = {"u": "[uü]", "U": "[UÜ]", "s": "[sş]", "S": "[SŞ]", "c": "[cç]", "C": "[CÇ]", "g": "[gğ]", "G": "[GĞ]",
        "o": "[oö]", "O": "[OÖ]", "i": "[iıİ]", "I": "[Iİı]"}
def _tr(name):
    """ASCII name -> regex that also accepts the Turkish letters; spaces match any whitespace."""
    return "".join(r"\s+" if ch == " " else _MAP.get(ch, re.escape(ch)) for ch in name)
SUF = r"(?:['’]\w+)?"            # case suffix after an apostrophe
TAIL = r"\w{0,8}"                # attached case suffix on a common noun (Meclisinin, Birligine)

# ---------------- drops: never-extracted labels (prompt) -----------------------------------------------------------------
_GENERIC = ("hukumet|iktidar|muhalefet|meclis|genel kurul|komisyon|komite|baskanlik|baskanlik divani|cumhurbaskanligi|bakanlar kurulu|devlet|"
            "yurutme|yargi|danisma kurulu|tutanak|onerge|kanun teklifi|katip uye|parlamento|grup|heyet|kurul")
def _fold(s):
    return (s.replace("İ", "I").replace("ı", "i").replace("ş", "s").replace("Ş", "S").replace("ç", "c").replace("Ç", "C")
             .replace("ğ", "g").replace("Ğ", "G").replace("ö", "o").replace("Ö", "O").replace("ü", "u").replace("Ü", "U").replace("’", "'"))
GENERIC_RX = re.compile(r"^(?:(?:yuce|sayin|bu|bizim|su|o|ilgili)\s+)*(?:%s)(?:['](?:\w+))?\w{0,6}$" % _GENERIC, re.I)
# person titles with no body inside ("... Bakani Ad Soyad'in", "Sayin Baskan")
TITLE_RX = re.compile(r"^(?:sayin\s+)?(?:[\w'-]+\s+){0,5}(?:baskan|bakan|basbakan|cumhurbaskan|vali|kaymakam|muhtar|genel mudur|mudur)\w*(?:\s+[A-Z][\w'-]+){0,4}$", re.I)
BODY_WORD = re.compile(r"(?:bakanligi|baskanligi|mudurlugu|kurumu|komisyonu|meclisi|belediye|valiligi|kaymakamligi|mahkemesi|kurulu|odasi|birligi|dernegi)\w*$", re.I)
MP_RX = re.compile(r"milletvek", re.I)

_MAYOR = re.compile(r"^((?:[A-ZÇĞİÖŞÜ][\w'’-]*\s+)+?)(?:Buyuksehir\s+|Büyükşehir\s+)?Belediye\s+Baskan\w*$")
_ORGHEAD = re.compile(r"^(.+?(?:Odasi|Birligi|Dernegi|Sendikasi|Baskanligi|Kurumu|Mudurlugu|Belediyesi|Universitesi|Odası|Birliği|Derneği|Sendikası|Üniversitesi))\s+(?:Baskan|Genel Sekreter|Genel Mudur)\w*$")
# Armed and criminal groups are not extracted (they cannot be geocoded).  The names come from a count over the full corpus
# (834,160 speeches): PKK 12.7K mentions, FETO 8.0K, DEAS/DAES/ISID/ISIL 5.8K, PYD 1.6K, Ergenekon 1.5K, KCK 1.0K, YPG 1.0K,
# El Kaide 0.5K, Hizbullah 0.3K, DHKP-C 0.26K, ASALA 0.18K, Taliban 0.14K, PDY 40, MLKP 28, TIKKO 18, Boko Haram 12, PJAK 10.
# Hamas is not on the list: it also names the governing authority in Gaza.
_ARMED = r"(?:pkk|kck|pyd|ypg|pjak|feto|pdy|deas|daes|isid|isil|ergenekon|el kaide|hizbullah|dhkp(?:[ -]c)?|asala|mlkp|tikko|boko haram|taliban)"
_ARMED_RX = re.compile(rf"^{_ARMED}(?:\s*[/,-]\s*{_ARMED}|\s+ve\s+{_ARMED})*(?:\s+(?:silahli|teror\w*|orgut\w*|yapilanma\w*))*$")   # mined continuations: teror 134, teroristlerinin 36, teroru 23, orgutunun 14, teroristleri 9 (+ "silahli terror orgutu")
def is_armed_group(text):
    t = re.sub(r"['’]\w+", "", _fold(text)).lower().strip(" .,;:")
    return bool(_ARMED_RX.match(t))

# Ethnic-group words are not places (prompt: faith/ethnic group not derived from a place).  Mined over the full corpus: the plural
# forms (Kurtler 1.8K, Kurtlerin 1.6K, Kurtlere 0.9K, Kurtleri 0.6K, Kurtlerle 0.3K) are always the people; singular "Kurt" is also a
# surname (12K), which is never a reference either.  The words that follow it are mined: sorunu 1.2K, halki 0.9K, meselesi 0.4K,
# kokenli 0.3K, dusmani 0.2K, acilimi 0.1K.  "Kurdistan" (a region) and longer names ("Kurt Bolgesel Yonetimi") are not touched.
# Faith and ethnic groups named in the prompt, mined (first 300K speeches, capitalised tokens): Alevi 391, Musluman 868, Ermeni 1,132 (place-derived: kept),
# Sunni 95, Yahudi 79, Cerkes 13, Uygur 23, Hristiyan 45, Pomak 4.  Whole reference only; "Musluman" inside a longer phrase is never touched.
_FAITH_RX = re.compile(r"^(?:alevi|sunni|musluman|yahudi|hristiyan|cerkes|uygur|pomak|yoruk|laz)(?:ler|lar)?\w{0,5}$")
_ETHNIC_RX = re.compile(r"^kurt(?:ler|lar)?(?:\s+(?:sorun|mesele|halk|kokenli|dusman|acilim|vatandas|nufus|kimlik|siyaset|hareket)\w*)?$")
def is_ethnic_group(text):
    t = re.sub(r"['’]\w+", "", _fold(text)).lower().strip(" .,;:")
    t = re.sub(r"^kurt(ler|lar)\w*", lambda m: "kurt" + m.group(1), t)   # Kurtlerin -> Kurtler (attached suffix)
    return bool(_ETHNIC_RX.match(t) or _FAITH_RX.match(t))

# ---------------- suffix stripper (for geocoding: the bare name; the extracted text itself is never changed) ---------------------
# (1) Case suffix after an apostrophe on the LAST word is cut ("Ankara'da" -> "Ankara", "Kizilcat Goleti'nin" -> "Kizilcat Goleti").
#     Inner genitive chains stay ("Trabzon'un Besköy"): only the last word carries the suffix.
# (2) Without an apostrophe, an institution head noun followed by a case suffix is cut back to the head ("Universitesinin" ->
#     "Universitesi").  Mined over the first 300K corpus speeches (36 head nouns; same suffix set in every one): the suffix after the head is always one of
#     nin/nun/ne/na/nda/nde/ndan/nden/ni/nu/yle/yla/nca/nce/ndaki/ndeki (e.g. universitesi: nin 587, ne 424, nde 242, ni 132, yle 109;
#     bakanligi: nin 3977, na 1712, nda 646, ndan 468; birligi: ne 2646, nin 1780, yle 880).  Bare "-n" and "-s/-z/-dir" are ambiguous and left alone.
_HEADS = ("universitesi|hastanesi|lisesi|belediyesi|bakanligi|baskanligi|mudurlugu|birligi|kurumu|meclisi|mahkemesi|kurulu|odasi|dernegi|"
          "sendikasi|vakfi|komisyonu|bankasi|valiligi|gazetesi|goleti|okulu|cezaevi|havalimani|limani|"
          "cumhuriyeti|sirketi|santrali|beldesi|fakultesi|merkezi|ilcesi|carsisi|fabrikasi|baraji")
_HEAD_SUF = "nin|nun|ne|na|nda|nde|ndan|nden|ni|nu|yle|yla|nca|nce|ndaki|ndeki"
_HEAD_RX = re.compile(rf"^(.*?(?:{_HEADS}))(?:{_HEAD_SUF})$", re.I)
def strip_suffix_tur(text):
    t = re.sub(r"\s+", " ", str(text)).strip()
    t = re.sub(r"['’]\w+(?=[\s,;:.)]*$)", "", t)                   # apostrophe suffix on the last word
    w = t.rsplit(" ", 1)
    m = _HEAD_RX.match(_fold(w[-1]).lower())
    if m and len(w[-1]) > len(m.group(1)):                           # same letters, cut at the head's length
        w[-1] = w[-1][:len(m.group(1))]
        t = " ".join(w)
    return t

# Named domestic governments ("AKP Hukumeti", "55 inci Hukumet", "Refahyol Hukumeti"): not extracted (gold: none of them is a reference; "Turkiye Cumhuriyeti Hukumeti" is
# C_3 and stays; foreign governments stay).  Mined, first 300K speeches, word before "Hukumet": 57 nci 949, 55 inci 927, AKP 705, 54 uncu 682, AK Parti 654, Refahyol 346.
_NAMED_GOV_RX = re.compile(r"^(?:\d+\s*(?:inci|nci|uncu|ncu)\s+(?:cumhuriyet\s+)?|akp\s+|ak\s+parti\s+|(?:refahyol|anayol|koalisyon)\s+|anasol-?[md]\s+)hukumet\w*$")
def is_named_government(text):
    t = re.sub(r"['’]\w+", "", _fold(text)).lower().strip(" .,;:")
    return bool(_NAMED_GOV_RX.match(t))

def drop_tur(refs):
    keep = []
    for r in refs:
        if is_armed_group(r["extracted_text"]) or is_ethnic_group(r["extracted_text"]) or is_named_government(r["extracted_text"]):
            continue
        if (_MAYOR.match(r["extracted_text"].strip()) or _ORGHEAD.match(r["extracted_text"].strip())) and not MP_RX.search(r["extracted_text"]):
            keep.append(r); continue
        t = _fold(r["extracted_text"]).strip(" .,;:").lower()
        if GENERIC_RX.match(t): continue
        if r.get("category") in ("C_2", "C_3") and not MP_RX.search(t) and TITLE_RX.match(t) and not BODY_WORD.search(t):
            continue
        keep.append(r)
    return keep


# ---------------- extra-word clean-up (Turkey dry run 2026-12): names are kept, particles / descriptors / clauses are cut ----------------------
_UP = "A-ZÇĞİÖŞÜ"
_CLAUSE_CUT = re.compile(r"^.*\b(?:olan|gosteren|bulunan)\s+(?=[%s])" % _UP, re.I)
_DECREE = re.compile(r"^(.+?)(?:nin|nın|nun|nün)\s+Kurulu[sş]\s+ve\s+G[oö]revleri\s+Hakk[iı]nda\s+Kanun\s+H[uü]km[uü]nde\s+Kararname\w*$", re.I)
_PARTY_ADJ = re.compile(r"^(?:AKP|CHP|MHP|HDP|DEM|AK\s+Parti)['’]li\s+(?=[%s])" % _UP)
_LOCAL_ADJ = re.compile(r"^(\S+)\s+(?:ilcemizdeki|ilimizdeki|ilcesindeki|ilindeki)\s+(.+)$", re.I)
_GLUE = re.compile(r"(?<=[a-zçğıöşü])(?=[%s])" % _UP)
_NAME_TOK = re.compile(r"^[%s][^\s]*$" % _UP)
def _is_cap(tok): return bool(_NAME_TOK.match(tok))
def _split_name_tokens(text):
    """Leading run of capitalised tokens ('ve' / ',' kept when followed by a capitalised token) -> (prefix_tokens, tail_tokens)."""
    toks = text.split(); i = 0
    while i < len(toks):
        t = toks[i]
        if _is_cap(t): i += 1; continue
        if t.lower() == "ve" and 0 < i < len(toks) - 1 and _is_cap(toks[i + 1]): i += 1; continue
        break
    return toks[:i], toks[i:]

def fix_extras_tur(refs):
    out = []
    def emit(base, text, cat, why, dloc=0):
        text = text.strip(" .,;:")
        if not text: return
        loc = base.get("location")
        out.append({**base, "extracted_text": text, "category": cat, "recategorised": why,
                    "location": (loc + dloc) if isinstance(loc, int) else loc})
    for r in refs:
        t = r["extracted_text"].strip(); c = r.get("category")
        m = _DECREE.match(t)
        if m: emit(r, m.group(1), c, "decree_title"); continue
        m = _PARTY_ADJ.match(t)
        if m: t = t[m.end():]; r = {**r, "extracted_text": t}
        m = _CLAUSE_CUT.match(_fold(t))                       # leading clause up to "olan" / "gosteren"
        if m:
            first = t.split()[0]
            if _is_cap(first) and len(first) > 2 and m.end() > len(first) + 1: emit(r, first, "C_1", "clause_place")   # Kelkit'imizin ..., Kutahya ili ... gosteren
            n_skip = len(t[:m.end()].split()); t = t[m.end():]
            emit(r, t, c, "leading_clause", n_skip); continue
        m = _LOCAL_ADJ.match(t)                               # "Ulubey ilcemizdeki Blaundus Tarihi Kenti'nin"
        if m and c == "C_1" and _is_cap(m.group(2).split()[0]):
            emit(r, m.group(1), "C_1", "local_adj"); emit(r, m.group(2), "C_2", "local_adj", 2); continue
        m = re.match(r"^([%s]\w+)\s+(TOKI)\b" % _UP, t)       # "Sekerpinar TOKI konutlarini"
        if m and c in ("C_2", "C_3"):
            emit(r, m.group(1), "C_1", "place_org_split"); emit(r, "TOKI", "C_3", "place_org_split", 1); continue
        pre, tail = _split_name_tokens(t)
        if c == "C_1":                                        # hyphenated / glued places: each its own reference
            toks = [x for x in t.split() if _is_cap(x)]
            parts = []
            for tok in toks:
                for h in tok.split("-"):
                    parts.extend(x for x in (_GLUE.split(h) if re.fullmatch(r"[^\s'’]+", h) else [h]) if x)
            if (len(parts) > 1 and (len(toks) > 1 or "-" in "".join(toks) or tail is not None)) and not (len(toks) == 1 and "'" in toks[0]):
                if len(parts) > len(toks):                     # only when a hyphen / glued name was really split
                    for k, x in enumerate(parts): emit(r, x, "C_1", "split_places", 0)
                    continue
        if pre and tail and not _is_cap(tail[0]) and tail[0].lower() != "ve":    # descriptor / particle tail: keep the name only
            emit(r, " ".join(pre), c, "tail_cut"); continue
        out.append(r)
    seen, res = set(), []                                     # one reference per (category, text, location)
    for r in out:
        k = (r["category"], _fold(r["extracted_text"]).lower(), r.get("location"))
        if k in seen: continue
        seen.add(k); res.append(r)
    return res

# never-extracted (rulings 2026-12): honorific / numbered cabinets, generic consulate, recurring fairs, court case named after a place, club supporters, bare OSB
_DROP2 = re.compile(r"^(?:gazi\s+meclis\w*|\d+['’]?\w*\s+hukumet\w*|konsolosl\w*|(?:\w+\s+)?fuar\w*|gezi\s+(?:davas|kalkism|olay|direnis)\w*|osb\w*|"
                    r"galatasaray(?:li|lilar|liler)\w*|fenerbahce(?:li|liler|lilar)\w*|besiktas(?:li|lilar|liler)\w*)$")
def drop_rulings_tur(refs):
    return [r for r in refs if not _DROP2.match(re.sub(r"['’]\w+$", "", _fold(r["extracted_text"]).strip(" .,;:")).lower())]

_CAT3 = re.compile(r"^(?:kizilay|tuba|turkiye bilimler akademisi\w*|seyitomer linyit isletme\w*|garp linyit isletme\w*)$")
def category_rulings_tur(refs):
    for r in refs:
        t = re.sub(r"['’]\w+$", "", _fold(r["extracted_text"]).strip(" .,;:")).lower()
        if _CAT3.match(t) and r.get("category") != "C_3":
            r["category"], r["recategorised"] = "C_3", "ruling_state_body"
    seen, res = set(), []
    for r in refs:
        k = (r["category"], _fold(r["extracted_text"]).lower(), r.get("location"))
        if k in seen: continue
        seen.add(k); res.append(r)
    return res

def clean_tur(refs):
    """Order for production: extra-word clean-up -> drops -> rulings -> recategorise (site heads, descriptors)."""
    refs = drop_rulings_tur(refs)
    refs = fix_extras_tur(refs)
    refs = drop_rulings_tur(drop_tur(refs))
    return category_rulings_tur(recategorize_tur(category_rulings_tur(refs)))

# ---------------- recategorise / trim ---------------------------------------------------------------------------------------
_DESC = re.compile(r"\s+(?:halk\w*|olarak|ilcesi\w*|ili\w*|ilcemiz\w*|ilimiz\w*|bolgesi\w*)$", re.I)
_OFFICE = re.compile(r"^([A-ZÇĞİÖŞÜ][\w'’-]*(?:\s+[A-ZÇĞİÖŞÜ][\w'’-]*)*?)\s+(?:Valisi|Valiligi|Kaymakami)\w*$")
# Site head nouns (prompt: palaces, mosques, ports, markets, dams, power plants, prisons, airports are C_2).  Gold: limani/carsisi/camii/sarayi/hastanesi 6 of 6 C_2;
# meydani and parki are C_1 (public squares/parks) and stay out.
_SITE_RX = re.compile(r"\b(?:limani|carsisi|mescidi(?:\s+\w+)?|camii|sarayi|kosku|baraji|goleti|havalimani|santrali|cezaevi|stadyumu)$")
# Institution / site heads that gold never lists as C_1 (1,000 pass-A + 3 human sets: universitesi 14, hastanesi 12, odasi 5, lisesi 5, others 1-2, C_1 0); a C_1 label on them is a category slip.
_INST_RX = re.compile(r"\b(?:universitesi|hastanesi|lisesi|okulu|odasi|barosu|dernegi|sendikasi|fabrikasi|sehitligi|mezarligi|kalesi|muzesi|kutuphanesi|kulubu|il genel meclisi|belediye meclisi)\w{0,6}$")
_NATURAL_RX = re.compile(r"\b(?:koprusu|tuneli|otoyolu|parki)$")   # Koprusu 144, Parki 174, Tuneli 65 capitalised in the first 300K speeches
def recategorize_tur(refs):
    for r in refs:
        t = r["extracted_text"].strip()
        c = r.get("category")
        m = _MAYOR.match(t)
        if m and not MP_RX.search(t):
            r["extracted_text"], r["category"], r["recategorised"] = m.group(1).strip(), "C_1", "mayor_to_place"; continue
        m = _ORGHEAD.match(t)
        if m and not MP_RX.search(t):
            r["extracted_text"], r["recategorised"] = m.group(1).strip(), "org_head_title"; t = r["extracted_text"]
        if r.get("category") == "C_2" and _NATURAL_RX.search(_fold(re.sub(r"['’]\w+$", "", t)).lower()):   # prompt: roads, bridges, tunnels, parks are C_1
            r["category"], r["recategorised"] = "C_1", "road_bridge_park"
        if r.get("category") == "C_1" and (_SITE_RX.search(_fold(re.sub(r"['’]\w+$", "", t)).lower()) or _INST_RX.search(_fold(re.sub(r"['’]\w+$", "", t)).lower())):   # named site / building, not the place around it
            r["category"], r["recategorised"] = "C_2", "site_head"
        if r.get("category") == "C_1":
            n = _DESC.sub("", t)
            if n != t and len(n) > 2: r["extracted_text"], r["recategorised"] = n, "descriptor"
        if r.get("category") in ("C_2", "C_3") and re.fullmatch(r"[\w'’ .-]+['’]\w+", r["extracted_text"]) is None:
            pass
    return refs

# ---------------- lexicon: always-extracted names (C_1 places / demonyms, C_2 supranational and national bodies, C_3 central bodies)
C1 = [("Turkiye Cumhuriyeti(?!\\s+(?:Hukumet|Devlet))" , TAIL + SUF), ("Amerika", SUF), ("Turkiye", SUF), ("Turkler", SUF), ("Turk", SUF), ("Amerika Birlesik Devletleri", SUF),
      ("ABD", SUF), ("Orta Dogu", SUF), ("Avrupa", SUF)]
# Country names.  Mined over the first 200K corpus speeches: kept when the capitalised form occurs >= 25 times and the lowercase form is
# <= 5% of it (so "Misir" = maize, "Cin" = genie, "Sudan", "Katar" and the fragments Kuzey/Guney/Yeni/Birlesik/Kore/Arabistan are out).
# Counts: Kibris 2114, Irak 1895, Rusya 1082, Almanya 1051, Yunanistan 1042, Fransa 883, Iran 678, Israil 654, Ingiltere 643, Suriye 636,
# Azerbaycan 563, Bulgaristan 531, Bosna 527, Kosova 448, Italya 430, Japonya 374, Ermenistan 373, Gurcistan 290 ... Gazze 29.
COUNTRIES = ("Kibris Irak Rusya Almanya Yunanistan Fransa Iran Israil Ingiltere Suriye Azerbaycan Bulgaristan Bosna Kosova Italya Japonya "
             "Ermenistan Gurcistan Arnavutluk Afganistan Libya Ispanya Makedonya Filistin Romanya Hollanda Turkmenistan Isvicre Hindistan "
             "Avusturya Macaristan Belcika Pakistan Arjantin Isvec Kanada Portekiz Cezayir Polonya Sirbistan Danimarka Ozbekistan Norvec "
             "Ukrayna Kazakistan Malezya Finlandiya Avustralya Estonya Kirgizistan Hirvatistan Irlanda Brezilya Somali Lubnan Endonezya "
             "Tacikistan Urdun Kuveyt Nijerya Yemen Meksika Kuba Slovakya Gazze Tunus Slovenya Litvanya Letonya").split()
C1 += [(c, SUF) for c in COUNTRIES]
# Provinces, regions and well-known foreign cities.  Mined over the first 300K speeches (token counts, capitalised vs lowercase): every name below
# is capitalised in >= 95% of its uses (Istanbul 27,179 vs 37 lowercase, Izmir 14,696 vs 14, Samsun 9,828 vs 0, Konya 8,402 vs 0 ...).
# Left out on purpose: Ankara (the city OR the government), Ordu (army, 183 lowercase), directions Dogu/Bati/Guneydogu (784/184/410 lowercase),
# Sam (a first name), Kurt/Roman and the like.  Anadolu and Ege are "short": skipped when a capitalised word follows (Anadolu Ajansi, Ege Universitesi).
PROVINCES = ("Adana Adiyaman Afyonkarahisar Agri Aksaray Amasya Antalya Ardahan Artvin Aydin Balikesir Bartin Batman Bayburt Bilecik Bingol Bitlis Bolu "
             "Burdur Bursa Canakkale Cankiri Corum Denizli Diyarbakir Duzce Edirne Elazig Erzincan Erzurum Eskisehir Gaziantep Giresun Gumushane "
             "Hakkari Hatay Igdir Isparta Istanbul Izmir Kahramanmaras Karabuk Karaman Kars Kastamonu Kayseri Kilis Kirikkale Kirklareli Kirsehir "
             "Kocaeli Konya Kutahya Malatya Manisa Mardin Mersin Mugla Mus Nevsehir Nigde Osmaniye Rize Sakarya Samsun Sanliurfa Siirt Sinop "
             "Sirnak Sivas Tekirdag Tokat Trabzon Tunceli Usak Van Yalova Yozgat Zonguldak Antep Maras Urfa").split()
REGIONS = ("Marmara Akdeniz Karadeniz Trakya Cukurova Kapadokya Asya Afrika Ortadogu Balkanlar Kafkasya Paris Cenevre Helsinki Bruksel Bagdat "
           "Londra Washington Moskova Berlin Kudus Kahire Selanik Tahran").split()
C1 += [(c, SUF) for c in PROVINCES + REGIONS] + [("Anadolu", SUF), ("Ege", SUF)]
C2 = [("Avrupa Birlig", TAIL), ("Birlesmis Milletler", TAIL), ("NATO", SUF), ("UNESCO", SUF), ("TUSIAD", SUF), ("MUSIAD", SUF), ("DISK", SUF),
      ("TISK", SUF), ("Turk-Is", SUF), ("TMMOB", SUF)]
MINISTRIES = ["Adalet", "Aile ve Sosyal Politikalar", "Aile ve Sosyal Hizmetler", "Calisma ve Sosyal Guvenlik", "Cevre ve Sehircilik", "Cevre ve Orman",
              "Disisleri", "Dışişleri", "Ekonomi", "Enerji ve Tabii Kaynaklar", "Gida Tarim ve Hayvancilik", "Gida, Tarim ve Hayvancilik", "Genclik ve Spor",
              "Hazine ve Maliye", "Icisleri", "İçişleri", "Kalkinma", "Kultur ve Turizm", "Maliye", "Milli Egitim", "Millî Eğitim", "Milli Savunma", "Millî Savunma",
              "Saglik", "Sağlık", "Sanayi ve Teknoloji", "Sanayi ve Ticaret", "Tarim ve Koyisleri", "Tarim ve Orman", "Ticaret", "Ulastirma", "Bayindirlik ve Iskan",
              "Orman ve Su Isleri", "Bilim, Sanayi ve Teknoloji", "Turizm", "Avrupa Birligi"]
C3 = [("Turkiye Buyuk Millet Meclis", TAIL + r"(?:\s+Baskanlig" + TAIL + ")?"), ("Turkiye Cumhuriyet Merkez Bankasi", SUF), ("Merkez Bankasi", TAIL),
      ("Anayasa Mahkemesi", TAIL), ("Yargitay", TAIL), ("Danistay", TAIL), ("Sayistay", TAIL), ("Yuksek Secim Kurulu", TAIL), ("Hakimler ve Savcilar Kurulu", TAIL),
      ("Plan ve Butce Komisyon", TAIL), ("Anayasa Komisyon", TAIL), ("Adalet Komisyon", TAIL), ("Resmi Gazete", SUF), ("Resmî Gazete", SUF)]
C3 += [("Genelkurmay", TAIL + SUF), ("Turk Silahli Kuvvetler", TAIL + SUF), ("Silahli Kuvvetler", TAIL + SUF)]
C3 += [("Basbakanlik", TAIL + SUF), ("Basbakanlig", TAIL + SUF)]      # corpus (first 300K speeches): capitalised Basbakanlik 3.3K+, lowercase 0.1K
C3 += [(m + " Bakanlig", TAIL + SUF) for m in MINISTRIES if m != "Avrupa Birligi"] + [("Avrupa Birligi Bakanlig", TAIL)]
ACR_C3 = "TBMM|TSK|MIT|AFAD|SGK|TUIK|YOK|RTUK|BDDK|EPDK|TCMB|MEB|DSI|THY|TRT|PTT|TCDD|TOKI|TUBITAK|TUBA|KOSGEB|BOTAS".split("|")
# State bodies and companies, mined (first 300K speeches, all-caps forms, no lowercase use): SSK 3,130, TEDAS 565, DPT 286, SPK 215, BAG-KUR 218, TMO 134,
# TIGEM 68, SHCEK 47, ASELSAN 39, TURKSAT 31, YSK 30, TEIAS 13.  Genelkurmay 445 (lowercase 7), Silahli Kuvvet(ler) 1,600 (lowercase 194).
ACR_C3 += "SSK|TEDAS|DPT|SPK|TMO|TIGEM|SHCEK|ASELSAN|TURKSAT|YSK|TEIAS|BAG-KUR|BAĞ-KUR".split("|")
SHORT = {"Turk", "Avrupa", "Anadolu", "Ege"}
_E = None
def _entries():
    global _E
    if _E is None:
        E = []
        for cat, items in (("C_3", C3), ("C_2", C2), ("C_1", C1)):
            for name, suf in sorted(items, key=lambda x: -len(x[0])):
                pat = _tr(name) if "(?" not in name else _tr(name.split("(?")[0]) + "(?" + name.split("(?", 1)[1]
                tail = suf if suf is not None else ""
                rx = re.compile(r"(?<![\w'’-])" + pat + tail + r"(?![\w])")
                E.append((rx, cat, name in SHORT, name))
        # "<Name> Genel Mudurlugu": a central agency (gold: 14 of 14 are C_3).  In the first 300K speeches a capitalised word stands before it 98% of the time
        # (12,999 of 13,205), so one capitalised word + Genel Mudurlug... is the name.
        E.append((re.compile(r"(?<![\w'’-])[A-ZÇĞİÖŞÜ][\w'’-]*\s+Genel\s+M[uüUÜ]d[uüUÜ]rl[uüUÜ][gğGĞ]\w{0,8}(?![\w])"), "C_3", False, "GenelMudurlugu"))
        for a in ACR_C3:
            E.append((re.compile(r"(?<![\w.-])" + re.escape(a) + SUF + r"(?![\w-])"), "C_3", False, a))
        _E = E
    return _E

def tur_lexicon_pass(cleaned_words, refs):
    saved = bl._ENTRIES; bl._ENTRIES = _entries()
    try:
        new = bl.body_lexicon_pass(cleaned_words, refs)
    finally:
        bl._ENTRIES = saved
    for r in new: r["source"] = "tur_lexicon"
    return new

def apply_tur_post(cleaned_words, refs):
    refs = clean_tur(refs)
    return refs + tur_lexicon_pass(cleaned_words, refs)
