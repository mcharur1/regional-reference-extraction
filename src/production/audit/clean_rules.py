"""Cleaning rules before geocoding. Finals are NEVER modified.
  python src/production/audit/clean_rules.py dry                 # counts + examples, writes nothing
  python src/production/audit/clean_rules.py apply --country che # writes _work/clean_<c>_actions.csv + clean_<c>_judge.csv
Actions: DROP (remove reference) or recategorise (C_2 / C_3). First matching rule wins. Echo drops (item 12) win over everything.
Rules come from the audit: professor's explicit answers + rules mined from the data and approved by the user."""
import argparse, re, sys, unicodedata
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq

COUNTRIES = ['aus', 'can', 'che', 'esp', 'mex', 'por', 'tur', 'usa']

def norm(s):
    s = unicodedata.normalize('NFKD', str(s).casefold().replace('ı', 'i').replace('ß', 'ss'))
    s = ''.join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r'[^a-z0-9]+', ' ', s).strip()

def R(p): return re.compile(p)
W = lambda x: set(x.split())

# ---------- shared regexes ----------
INST_GOV = R(r"\b(council|consejo|conselho|ministry|ministerio|minister|ministre|ministro|department|departamento|secretaria|secretary|commission|comision|comissao|comite|committee|board|bureau|agency|authority|conseil|rat|bundesamt|amt|gesetz|loi|ley|law|act|verordnung|legge|lei)\b|bakanlik|kurul|subcommittee|task ?force|birlig|kurum|\bnetwork\b|national (clinical|health)")
EDU_G = R(r"\b(universit\w*|college|colleges|school|schools|academy|academies|polytechni\w*|colegio\w*|escuela\w*|escola\w*|facultad\w*|faculdade\w*|universidad\w*|universidade\w*|ecole\w*|scuola|hochschule\w*|fachhochschule\w*|gymnasium|lycee\w*|okul\w*|universite\w*|fakulte\w*|unam|ipn|eth|epfl)\b")
EDU_X = R(r"electoral college")
# armed-forces training institutions = part of the military chain of command -> C_3 (her decision, beyond the professor's explicit answers; analogue of central bank)
MIL = R(r"naval academy|military academy|air ?force academy|coast guard academy|merchant marine academy|war college|staff college|command and general staff|national defen[cs]e university|naval post ?graduate|officer candidate school|school of the americas|western hemisphere institute for security|community college of the air force|industrial college of the armed forces|defen[cs]e force academy|military college|naval college|air assault school|school of military engineering|army school|west point|military medical university|military school|militarakademie|ecole militaire|academie militaire|colegio militar|escuela naval|escuela militar|escuela medico militar|academia militar|academia naval|colegio naval|escola naval|escola militar|colegio militar|escola superior de guerra|escuela superior de guerra|harp okul|askeri okul|askeri lise|askeri tip akademisi|kara harp|hava harp|deniz harp")
MIL_X = R(r"citadel|virginia military institute|\bvmi\b|norwich|military institute|valley forge|culver|new york military|staunton|riverside military|fork union|carson long|marine military academy|farragut|oak ridge military|north georgia|georgia military college|texas a m|military history|military museum")
def is_mil(n): return bool(MIL.search(n)) and not MIL_X.search(n)
HOSP_G = R(r"\b(hospital\w*|hopital\w*|ospedal\w*|clinic\w*|clinica\w*|medical cent(er|re)|health cent(er|re)|hastane\w*|krankenhaus\w*|spital\w*|klinik\w*)\b")
MUS_X = R(r"museum services|institute of museum|institute for museum|library services")
MUS_G = R(r"\b(museum\w*|musee\w*|museo\w*|museu\w*|muze\w*|national gallery|art gallery|galeria nacional|smithsonian|national library|biblioteca nacional|bibliotheque nationale|nationalbibliothek)\b")

# ---------- item 9 treaties ----------
TREATY = R(r"\b(treaty|treaties|accord|accords|agreement|agreements|protocol|protocols|tratado|tratados|acuerdo|acuerdos|acordo|acordos|traite|traites|protocole|protocoles|vertrag|vertrage|abkommen|ubereinkommen|trattato|trattati|accordo|antlasma\w*|anlasma\w*|sozlesme\w*|tlcan|t mec|usmca|nafta|cusma|ceta|convenio|convenios|convencao)\b|\bconvention (on|for|against|of|relating|concerning|sur|pour|relative|de|des|du)\b|\bconvencion (sobre|de|para|contra)\b|\b(rotterdam|basel|stockholm|geneva|vienna|ramsar|hague|montreal|kyoto) (convention|protocol)\b|\b(un|u n|united nations) charter\b|\bcharter of the united nations\b|\bpacto internacional\b|\bpacto de toledo\b")
TREATY_X = R(r"north atlantic treaty organi|organizacion del tratado|organisation du traite|organizacao do tratado|warsaw pact|pacto de varsovia|baptist convention|national convention|\b(association|union|sindicato|fundacion|foundation|company|corporation|institute|school|committee|commission)\b")

# ---------- item 10 laws ----------
LAWHEAD = R(r"\b(act|acts|statute|statutes|code|constitution|ley|leyes|lei|leis|decreto|gesetz|verordnung|loi|lois|ordonnance|legge|kanun|kanunu|kanunun|yasa|yasasi|codigo|codice|constitucion|constituicao|verfassung|bill)\b|\blaw\b")
LAW_INST = R(r"\b(council|society|school|schools|centre|center|institute|association|commission|foundation|review|enforcement|firm|reform|faculty|department|ministry|committee|federation|union|conference|library|university|college|academy|board|office|bureau|network|campaign|project|party|group|clinic|hall|memorial|street|avenue|road|boulevard|plaza|calle|avenida|ciudad|colonia|postal|zip|institut|instituto|asociacion|sociedad|escuela|facultad|fakulte|universite|derneg|dernegi|vakfi|platformu|konseyi|baskanligi|barosu|reinsercion|delegacion|alcaldia|journal|news|newspaper|times|post|fund|trust|reports|courts|court|building|standards|fondation|stiftung|dictionary|club|limited|ltd|chair)\b")
FED = {'can': R(r"canada|canadian|federal|dominion|confederation"),
       'usa': R(r"united states|\bu s\b|\bus\b|american|america|federal"),
       'aus': R(r"australia|commonwealth|federal"),
       'mex': R(r"mexico|mexicana|mexicano|federal|nacional|republica|estados unidos mexicanos"),
       'esp': R(r"espana|espanol|espanola|\bestado\b|nacional|reino"),
       'por': R(r"portugal|portugues|portuguesa|nacional|republica"),
       'tur': R(r"turkiye|turkey|\bturk|cumhuriyet|milli"),
       'che': R(r"schweiz|suisse|svizzera|svizra|eidgenoss|\bbund|federal|confederation|confederazione|swiss")}
def is_fed_law(n, t, c):
    if not LAWHEAD.search(n) or LAW_INST.search(n) or re.search(r"\bACT\b", t): return False
    return bool(FED[c].search(n))

# ---------- item 8 ethnic / racial / language labels ----------
CONN = W("and y e et und ve de of the el la los las les die der i gli des du")
ETH = W("hispanic latino latina latinx chicano chicana indigenous indigena indigene aboriginal autochtone amerindien inuit metis maori afrodescendiente afrodescendant black white caucasian anglo anglophone francophone allophone hispanophone romani gypsy gitano cigano cingene jewish jew judio juif jude juden yahudi arab arabe arap kurd kurdish kurt kurden berber tatar cerkez circassian laz zaza mestizo mulatto native romand welsche welsch alemanique deutschschweizer ermeni turkmen")
LANGD = W("mandarin cantonese tagalog punjabi urdu bengali hindi gaelic flemish quechua guarani aymara mapuche yiddish schwyzerdutsch esperanto swahili hebrew farsi ingilizce almanca fransizca arapca kurtce turkce yunanca lazca idioma lengua language langue sprache lingua dil speaking speakers hablantes falantes locuteurs sprecher")
NAT = W("american mexican canadian french german spanish portuguese italian russian chinese japanese korean greek polish ukrainian irish scottish welsh english british swiss australian turkish dutch swedish danish norwegian finnish hungarian czech slovak bulgarian serbian croatian albanian armenian lithuanian latvian estonian romanian brazilian indian pakistani vietnamese filipino cuban haitian dominican colombian venezuelan peruvian chilean argentine iranian iraqi syrian lebanese afghan somali ethiopian nigerian egyptian moroccan algerian israeli palestinian thai mexicano mexicana canadiense americano americana estadounidense frances francesa aleman alemana espanol espanola portugues portuguesa italiano italiana ruso chino japones coreano espanhol alemao francais francaise allemand allemande italien italienne suisse canadien canadienne deutsch deutsche franzosisch italienisch schweizer turkisch tedesco francese svizzero svizzera turk alman frans ingiliz yunan rus")
JUDGE_EXACT = W("catalan vasco basque euskera euskara galician gallego galego valenciano valencian maya mayan nahuatl otomi zapoteco mixteco tarahumara navajo roma rom pueblo romansh romansch")
def hit(t, S): return t in S or (t.endswith('s') and t[:-1] in S) or (t.endswith('es') and t[:-2] in S) or (t.endswith('ler') and t[:-3] in S) or (t.endswith('lar') and t[:-3] in S)
PHRASE_DROP = R(r"^(the )?(first nations?|premieres? nations?|indigenous peoples?|native peoples?|pacific islanders?|pueblos? (indigenas?|originarios?))$")
AMER = {'american', 'americans', 'americano', 'americanos', 'americana', 'americanas'}
def ethnic_action(n):
    toks = [t for t in n.split() if t not in CONN]
    if not toks or len(toks) > 6 or n.startswith('anglo american'): return None
    if all(t in JUDGE_EXACT for t in toks): return 'JUDGE'
    if PHRASE_DROP.search(n): return 'DROP'
    if len(toks) >= 2 and toks[-1] in AMER and all(hit(t, ETH | NAT) or t in AMER for t in toks):
        return None if toks[:-1] == ['latin'] else 'DROP'
    if any(hit(t, ETH) for t in toks) and all(hit(t, ETH) or t in AMER for t in toks): return 'DROP'
    if any(hit(t, LANGD) for t in toks) and all(hit(t, LANGD | NAT | ETH) for t in toks): return 'DROP'
    return None

# ---------- items 4/11 seats of government and federal buildings -> C_3 ----------
SEATS = {'usa': R(r"^(the )?white house$|^white house staff$|^(the )?pentagon$|^oval office$|^(u s|us|united states) capitol( building)?$|^blair house$"),
         'can': R(r"^rideau hall$|^24 sussex( drive)?$|^centre block$|^langevin block$|^(the )?peace tower$"),
         'aus': R(r"^(the )?lodge$|^kirribilli house$|^(the )?australian parliament house$|^parliament house canberra$"),
         'mex': R(r"^palacio nacional$|^los pinos$|^residencia oficial de los pinos$|^palacio legislativo( de san lazaro)?$"),
         'esp': R(r"^(el |la )?(palacio de la )?moncloa$|^palacio de la zarzuela$|^la zarzuela$|^palacio de las cortes$|^palacio del senado$"),
         'por': R(r"^palacio de belem$|^palacio de sao bento$"),
         'tur': R(r"^cankaya kosku\b|^cumhurbaskanligi kulliyesi\b|^kulliye\b"),
         'che': R(r"^bundeshaus\b|^palais federal\b|^palazzo federale\b|^bundespalast$")}
# ---------- judge candidates (place vs government / treaty / building): context decides, no change here ----------
JUDGE_STR = {None: R(r"^(kyoto|schengen|maastricht)$"),
             'usa': R(r"^(washington|constitution|capitol|capitol hill|nation s capital|nations capital|the nation s capital|casa blanca)$"),
             'can': R(r"^(ottawa|parliament hill|parliament buildings?)$"),
             'aus': R(r"^(canberra|parliament house)$"),
             'mex': R(r"^(ciudad de mexico|cdmx|mexico d f|san lazaro|casa blanca)$"),
             'esp': R(r"^(madrid)$"),
             'por': R(r"^(lisboa|sao bento)$"),
             'tur': R(r"^(ankara|cankaya|bestepe)\b"),
             'che': R(r"^(bern|berne|berna|bundesplatz)$")}

# ---------- item 1 central banks -> C_3 (policy institutions) ----------
CB = [(None, R(r"\bfederal reserve\b|^(the )?fed$"), None),
      ('che', R(r"\b(nationalbank|snb|bns)\b|banque nationale|banca nazionale"), R(r"kantonal|cantonal|credit|ubs|raiffeisen|\bbnp\b|de paris")),
      ('aus', R(r"\breserve bank\b|^rba\b"), R(r"new zealand|india|fiji")),
      ('can', R(r"\bbank of canada\b"), R(r"business development|royal bank|national bank|bmo|scotiabank|imperial|toronto dominion|desjardins")),
      ('esp', R(r"\bbanco de espana\b"), None), ('mex', R(r"\bbanco de mexico\b|\bbanxico\b"), None),
      ('por', R(r"\bbanco de portugal\b"), None), ('tur', R(r"\bmerkez banka\w*|^tcmb\b"), None)]
# entities whose occurrences were split: majority category for the entity in that country (user decision)
CONSIST_C3 = [('aus', R(r"\bcsiro\b")), ('can', R(r"business development bank|^bdc\b|\bcrtc\b|canadian radio television and telecommunications")),
              ('mex', R(r"^cfe\b|comision federal de electricidad")),
              ('esp', R(r"consejo escolar del estado|consejo de universidades|^csic\b|consejo superior de investigaciones cientificas")),
              ('por', R(r"^lusa\b|agencia lusa"))]
ECB = R(r"european central bank|banco central europe\w*|banque centrale europeenne|^bce$|^ecb$|europaische zentralbank|avrupa merkez")

# ---------- items 1/2 named entities -> C_2 (professor: communication/transport firms, broadcasters, education, hospitals, museums) ----------
NAMED_C2 = {
 'che': R(r"^(sbb|cff|ffs)\b|bundesbahnen|chemins de fer federaux|ferrovie federali|\bswisscom\b|^bls\b|\bskyguide\b|^(die |la |le |l )?(post|poste)$|\bpostauto\b|^swiss$|^rhb\b|\b(srg|ssr|srf|rts|rsi|rtr)\b|swissinfo|radio schweiz|schweizer fernsehen|radio suisse|schweizer radio|radio drs|television suisse|televisione svizzera|radio svizzera|^eth rat\b|^eth bereich\b|landesmuseum|musee national|nationalmuseum"),
 'aus': R(r"^(abc|sbs)\b|australian broadcasting corporation|special broadcasting service|^nbn\b|national broadband network|australia post|^qantas|^telstra"),
 'can': R(r"\bcbc\b|radio canada|canadian broadcasting corporation|^ctv\b|canada post|^via rail|^air canada|canadian national|canadian airlines|canadian pacific"),
 'esp': R(r"^rtve\b|radiotelevision espanola|television espanola|ente publico radiotelevision|radio nacional de espana|^aena\b|^renfe\b|^correos\b|telefonica|^iberia\b"),
 'por': R(r"^rtp\b|radiotelevisao portuguesa|^tap\b|transportes aereos portugueses|^cp\b|comboios de portugal|^ctt\b|correios de portugal"),
 'tur': R(r"^trt\b|turkiye radyo|^ptt\b|turk hava yollari|^thy\b|turk telekom|turkcell"),
 'usa': R(r"^amtrak|postal service|usps|corporation for public broadcasting|national public radio|^npr\b|^pbs\b|public broadcasting service|smithsonian|walter reed|\bva hospitals?\b|veterans (affairs|administration) hospitals?")}

def build_rules():
    """ordered list of (group, from_cats, to, test(n,t,c)->bool)"""
    r = []
    r.append(('treaty', {'C_1', 'C_2'}, 'DROP', lambda n, t, c: bool(TREATY.search(n)) and not TREATY_X.search(n)))
    r.append(('law_federal', {'C_1', 'C_2'}, 'DROP', lambda n, t, c: is_fed_law(n, t, c)))
    r.append(('ethnic_drop', {'C_1', 'C_2'}, 'DROP', lambda n, t, c: ethnic_action(n) == 'DROP'))
    r.append(('seat_of_government', {'C_1', 'C_2'}, 'C_3', lambda n, t, c: c in SEATS and bool(SEATS[c].search(n))))
    for sc, rx, ex in CB:
        r.append(('central_bank_c3', {'C_2'}, 'C_3', (lambda sc, rx, ex: lambda n, t, c: (sc is None or sc == c) and bool(rx.search(n)) and not (ex and ex.search(n)))(sc, rx, ex)))
    for sc, rx in CONSIST_C3:
        r.append(('consistency_c3', {'C_2'}, 'C_3', (lambda sc, rx: lambda n, t, c: c == sc and bool(rx.search(n)))(sc, rx)))
    r.append(('ecb_c2', {'C_3'}, 'C_2', lambda n, t, c: bool(ECB.search(n))))
    r.append(('named_entity_c2', {'C_3'}, 'C_2', lambda n, t, c: c in NAMED_C2 and bool(NAMED_C2[c].search(n))))
    r.append(('military_c3', {'C_2'}, 'C_3', lambda n, t, c: is_mil(n)))
    r.append(('education_c2', {'C_3'}, 'C_2', lambda n, t, c: bool(EDU_G.search(n)) and not EDU_X.search(n) and not is_mil(n) and not INST_GOV.search(n)))
    r.append(('hospital_c2', {'C_3'}, 'C_2', lambda n, t, c: bool(HOSP_G.search(n)) and not INST_GOV.search(n)))
    r.append(('museum_library_c2', {'C_3'}, 'C_2', lambda n, t, c: bool(MUS_G.search(n)) and not INST_GOV.search(n) and not MUS_X.search(n)))
    return r

def judge_reason(n, c):
    if JUDGE_STR[None].search(n): return 'treaty_or_place'
    if n == 'constitution': return 'which_constitution'
    if c in JUDGE_STR and JUDGE_STR[c].search(n): return 'place_or_government_or_building'
    if ethnic_action(n) == 'JUDGE': return 'language_people_or_place'
    return None

def load_unique(work, c):
    p = work / f'{c}.parquet'
    t = pq.read_table(p, columns=['speech_id', 'reference_id', 'extracted_text', 'category'])
    t = t.set_column(2, 'extracted_text', t['extracted_text'].cast(pa.string())).set_column(3, 'category', t['category'].cast(pa.string()))
    u = t.group_by(['extracted_text', 'category']).aggregate([('reference_id', 'count')]).to_pandas()
    u.columns = ['text', 'cat', 'n']
    return t, u

def classify_unique(u, c, rules):
    u = u.copy(); u['norm'] = u.text.map(norm)
    u['group'] = None; u['to'] = None; u['judge'] = None
    for g, frm, to, fn in rules:
        m = u.group.isna() & u.cat.isin(frm)
        idx = u.index[m]
        sel = [i for i in idx if fn(u.at[i, 'norm'], u.at[i, 'text'], c)]
        u.loc[sel, 'group'] = g; u.loc[sel, 'to'] = to
    jm = u.group.isna() & u.cat.isin(['C_1', 'C_2'])
    u.loc[jm, 'judge'] = [judge_reason(n, c) for n in u.loc[jm, 'norm']]
    return u

def echo_drops(work, c):
    p = work / f'echo_{c}_drop.csv'
    if not p.exists(): return pd.DataFrame(columns=['speech_id', 'reference_id', 'extracted_text', 'category'])
    return pd.read_csv(p, dtype={'speech_id': str, 'reference_id': str})

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['dry', 'apply'])
    ap.add_argument('--country'); ap.add_argument('--work', default='src/production/runs/finals/_work'); ap.add_argument('--out')
    a = ap.parse_args(); work = Path(a.work); rules = build_rules(); out_dir = Path(a.out) if a.out else work; out_dir.mkdir(parents=True, exist_ok=True)
    cs = [a.country] if a.country else COUNTRIES
    summ = []
    for c in cs:
        t, u = load_unique(work, c); u = classify_unique(u, c, rules)
        ech = echo_drops(work, c)
        ch = u[u.group.notna()]
        for g, d in ch.groupby('group'):
            for (cat, to), dd in d.groupby(['cat', 'to']):
                summ.append(dict(country=c, group=g, move=f"{cat}->{to}", strings=len(dd), refs=int(dd.n.sum()),
                                 top='; '.join(f"{r.text[:38]}[{r.n}]" for r in dd.sort_values('n', ascending=False).head(4).itertuples())))
        if len(ech): summ.append(dict(country=c, group='echo_item12', move='->DROP', strings=ech.extracted_text.nunique(), refs=len(ech), top=''))
        jd = u[u.judge.notna()]
        if len(jd): summ.append(dict(country=c, group='JUDGE (no change)', move='-', strings=len(jd), refs=int(jd.n.sum()),
                                     top='; '.join(f"{r.text[:30]}[{r.n}]" for r in jd.sort_values('n', ascending=False).head(5).itertuples())))
        if a.mode == 'apply':
            tbl = t.to_pandas(); tbl.columns = ['speech_id', 'reference_id', 'extracted_text', 'old_category']
            act = ch[['text', 'cat', 'group', 'to']].rename(columns={'text': 'extracted_text', 'cat': 'old_category', 'group': 'rule', 'to': 'action'})
            out = tbl.merge(act, on=['extracted_text', 'old_category'], how='inner')
            key = set(zip(ech.speech_id.astype(str), ech.reference_id.astype(str)))
            out['k'] = list(zip(out.speech_id.astype(str), out.reference_id.astype(str)))
            out = out[~out.k.isin(key)].drop(columns='k')
            e = tbl.assign(k=list(zip(tbl.speech_id.astype(str), tbl.reference_id.astype(str))))
            e = e[e.k.isin(key)].drop(columns='k').assign(rule='echo_item12', action='DROP')
            out = pd.concat([out, e], ignore_index=True)
            out['new_category'] = out.action.where(out.action != 'DROP', '')
            out.to_csv(out_dir / f'clean_{c}_actions.csv', index=False)
            jd.rename(columns={'text': 'extracted_text', 'cat': 'category', 'judge': 'reason'})[['extracted_text', 'category', 'n', 'reason']].sort_values('n', ascending=False).to_csv(out_dir / f'clean_{c}_judge.csv', index=False)
            print(f'{c}: wrote {len(out)} actions, {len(jd)} judge strings', flush=True)
    s = pd.DataFrame(summ)
    s.to_csv(out_dir / 'clean_report.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
    print(s.pivot_table(index=['group', 'move'], columns='country', values='refs', aggfunc='sum', fill_value=0).to_string())
    print('\nTop strings per group (all countries):')
    for (g, mv), d in s.groupby(['group', 'move']):
        d = d.sort_values('refs', ascending=False).head(3)
        print(f"- {g} {mv}: " + ' | '.join(f"{r.country}: {r.top}" for r in d.itertuples() if r.top))
if __name__ == '__main__': main()
