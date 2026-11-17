"""
common/por_drop.py  --  Portugal: extractions that are NEVER references. Applied to LLM output (before repeat fill).

Whole-string rules only, so a real place / institution is never dropped:
  1. BARE LABELS          "Parlamento", "Governo", "Governo da República", "Conselho", "Estado" ... (cannot tell who is meant)
  2. SCHEMES              "SNS", "Serviço Nacional de Saúde", "Segurança Social"
  3. PARTIES WITHOUT PLACE  "PS", "Bloco de Esquerda", "Partido Socialista", "Grupo Parlamentar do PCP", "Governo PSD/CDS-PP"
                          are dropped when EVERY word is party / group / government vocabulary. If the string holds any other
                          word (e.g. "Partido Socialista dos Açores", "PSD/Madeira") it is kept: it may carry a place.
  0. NON-VERBATIM          single-word typo -> the written word; rewritten multi-word names and unfound strings -> dropped
  4. PERSON TITLE + NAME  "o Sr. Deputado Pedro Saraiva", "Sr.ª Ministra X" (an MP title with a place, "deputada por Faro", is kept)
"""
import re, unicodedata

def _n(s):
    s = unicodedata.normalize("NFD", str(s).lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s/]", " ", s)).strip()

BARE = {_n(x) for x in [
    "parlamento", "governo", "governo da república", "governo da republica", "assembleia", "estado", "conselho", "mesa",
    "comissão", "câmara", "tribunal", "executivo", "oposição", "plenário", "o parlamento", "o governo", "o estado",
    "sns", "serviço nacional de saúde", "segurança social", "a segurança social",
    "país", "o país", "este país", "nosso país", "o nosso país", "nação", "a nação", "território nacional",
    "troica", "a troica", "tróica", "a tróica", "continente", "o continente",
    "governo regional", "misericórdia", "misericórdias", "caixa", "a caixa", "zona euro",
]}

PARTY_WORDS = {_n(x) for x in """
ps psd pcp cds cdspp cds-pp be pan chega il livre verdes os pev ppd ppm mrpp pnr cdu bloco esquerda partido socialista social
democrata democratico comunista popular centro iniciativa liberal pessoas animais natureza
grupo parlamentar bancada governo executivo ministerio o a os as um uma do da dos das de e
""".split()}

TITLE_NAME = re.compile(r"^(o |a |os |as )?(sr|sra|srs|sras|sr ª|sr as)\s*(ª|as|s)?\s+(deputad|ministr|president|secretari|primeir|provedor)", re.I)
GOV_OF_PERSON = re.compile(r"^governos? (do|da|de) (dr|dra|eng|engo|prof|doutor|doutora)\b")
PERSON_ONLY = re.compile(r"^(o |a )?provedor(a)? de justica$")

def is_never(text):
    n = _n(text)
    if n in BARE:
        return True
    toks = n.replace("/", " ").split()
    if toks and all(t in PARTY_WORDS for t in toks):
        return True
    if toks and toks[0] in ("governo", "governos") and len(toks) > 1 and all(t in PARTY_WORDS or t in ("do", "da", "de", "dos", "das", "anterior", "atual", "ultimo", "cds-pp", "pp", "cds") for t in re.split(r"[\s/]+", " ".join(toks[1:]))):
        return True
    if toks and toks[0] in ("trabalhadores", "deputados", "funcionarios", "utentes", "professores", "empresas", "governos", "partidos"):
        return True
    if GOV_OF_PERSON.match(n):
        return True
    if PERSON_ONLY.match(n):
        return True
    if TITLE_NAME.match(n) and " por " not in f" {n} ":
        return True
    return False

def fix_non_verbatim(refs):
    """The model must copy the speech word for word. locate_references marks a reference it only found by fuzzy search
    with a surface_text (the words really written). Single word (demonym/place with a typo, "portuguesos"): replace it by the
    written word. Several words (the model rewrote a name, e.g. a person title "Ministro do X" turned into "Ministério do X"):
    drop it. A reference that could not be found at all (location None) is dropped too."""
    out = []
    for r in refs:
        if r.get("location") is None and "location" in r:
            continue
        surf = r.get("surface_text")
        if surf and _n(surf) != _n(r["extracted_text"]):
            if len(surf.split()) == 1:
                r = {**r, "extracted_text": surf}
            else:
                continue
        out.append(r)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Category corrections applied AFTER the model (deterministic, no date or ownership reasoning is asked of the model).
# ---------------------------------------------------------------------------------------------------------------------
# National state bodies that are always C_3 (never mapped to a place).
STATE_C3 = {_n(x) for x in [
    "Provedoria de Justiça", "Tribunal Constitucional", "Supremo Tribunal de Justiça", "Supremo Tribunal Administrativo",
    "Tribunal de Contas", "Conselho de Estado", "Conselho de Ministros", "Conselho Superior da Magistratura",
    "Conselho Superior do Ministério Público", "Conselho das Finanças Públicas", "Conselho Económico e Social",
    "Conselho Nacional de Educação", "Conselho Nacional de Ética para as Ciências da Vida",
    "Banco de Portugal", "Banif", "BANIF", "BPN", "Novo Banco", "Fundo de Resolução", "Caixa Geral de Depósitos", "CGD",
    "Grupo Caixa Geral de Depósitos", "Caixa Geral de Aposentações",
    "TAP", "RTP", "Lusa", "REN", "CP", "Infraestruturas de Portugal", "Estradas de Portugal", "Parpública", "Parque Escolar",
    "Autoridade da Concorrência", "Autoridade Tributária", "Autoridade Nacional de Proteção Civil",
    "Autoridade para as Condições do Trabalho", "ACT", "ERC", "ANACOM", "ASAE", "ERSE", "CMVM",
    "Comissão do Mercado de Valores Mobiliários", "Comissão Nacional de Proteção de Dados",
    "Assembleia da República", "Ministério Público", "Polícia Judiciária", "PSP", "GNR", "Forças Armadas",
    "UTAO", "INE", "Instituto Nacional de Estatística", "INFARMED", "INEM", "SEF", "Serviço de Estrangeiros e Fronteiras",
    "AICEP", "DGS", "Direção-Geral da Saúde", "Direção-Geral de Saúde", "Agência Portuguesa do Ambiente", "APA",
    "FCT", "Fundação para a Ciência e Tecnologia", "IEFP", "Instituto do Emprego e Formação Profissional",
    "Centro de Estudos Judiciários", "Comissão Técnica Independente", "Conferência de Líderes",
    "Comissão Parlamentar de Inquérito", "Ministério da Defesa Nacional",
    "Estado português", "Governo português", "Governo de Portugal", "Estado de Portugal"]}

# European and international bodies are never Portuguese state bodies: C_2 whatever the model said.
FORCE_C2 = {_n(x) for x in [
    "Parlamento Europeu", "Conselho Europeu", "Comissão Europeia", "União Europeia", "UE", "Banco Central Europeu", "BCE",
    "Fundo Monetário Internacional", "FMI", "OCDE", "NATO", "ONU", "Nações Unidas", "Eurogrupo", "Eurostat", "UNESCO",
    "Conselho da Europa", "Organização Mundial da Saúde", "OMS", "Zona Franca da Madeira"]}

# Place-bound public bodies (hospitals, health posts, schools, universities, municipal bodies) are C_2: they are mapped to
# the place where they sit, even though the State runs them.
LOCAL_PUBLIC = re.compile(r"^(hospital|centro hospitalar|centro de saude|extensao de saude|unidade de saude|unidade local de saude|"
                          r"universidade|instituto politecnico|escola|agrupamento de escolas|camara municipal|junta de freguesia|"
                          r"assembleia municipal)\b")

# Companies that changed hands: C_3 while the State still held a stake, C_2 afterwards. cutoff = last day of State ownership.
# (dates to be confirmed; edit here)
TIME_RULES = {_n("CTT"): "2014-09-30", _n("EDP"): "2012-12-31", _n("ANA"): "2013-12-31"}

PREPS = {"a", "à", "ao", "aos", "às", "o", "os", "as", "no", "na", "nos", "nas", "pelo", "pela", "pelos", "pelas", "do", "da",
         "dos", "das", "de", "em", "num", "numa", "um", "uma"}

def strip_leading_prep(r):
    toks = r["extracted_text"].split()
    k = 0
    while k < len(toks) - 1 and toks[k].lower() in PREPS and toks[k][0].islower():
        k += 1
    if k == 0:
        return r
    r = {**r, "extracted_text": " ".join(toks[k:])}
    if r.get("location") is not None:
        r["location"] = r["location"] + k
    if r.get("surface_text"):
        r["surface_text"] = " ".join(r["surface_text"].split()[k:])
    return r

def recategorize_por(refs, date=None):
    out = []
    d10 = str(date)[:10] if date else None
    for r in refs:
        txt = r["extracted_text"]
        m = re.match(r"^(.*?)\s*\((.*)\)\s*$", txt)                 # "UTAO (Unidade Técnica ...)": name + acronym = one reference
        parts = [_n(m.group(1)), _n(m.group(2))] if m else []
        n = parts[0] if m else _n(txt)
        cat = r.get("category")
        in_c3 = n in STATE_C3 or any(x in STATE_C3 for x in parts)
        if n in FORCE_C2 and cat == "C_3":
            cat = "C_2"
        elif in_c3 or n.startswith("ministerio d"):
            cat = "C_3"
        elif LOCAL_PUBLIC.match(n):
            cat = "C_2"
        elif n in TIME_RULES and d10:
            cat = "C_3" if d10 <= TIME_RULES[n] else "C_2"
        out.append({**r, "category": cat} if cat != r.get("category") else r)
    return out

def drop_por(refs, date=None):
    refs = [strip_leading_prep(r) for r in fix_non_verbatim(refs)]
    return recategorize_por([r for r in refs if not is_never(r["extracted_text"])], date)
