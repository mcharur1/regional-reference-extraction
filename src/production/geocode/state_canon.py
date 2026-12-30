"""
src/production/geocode/state_canon.py -- every State in the dataset must be one of the country's canonical first-level units (the names of the speaker 'constituency' side).
canon(c, name): the canonical unit of country c for any spelling (accents/case/'Canton of'/'District'/English-Catalan-Spanish variants), or '' if it is not a unit of c.
foreign(c, name): True if `name` is a unit of ANOTHER country (e.g. 'New York' in an Australian speech): such a reference is a foreign place and gets no State of the speech country.
"""
import re, unicodedata
from sol_hq import states
TERR = ["Puerto Rico", "Guam", "U.S. Virgin Islands", "American Samoa", "Northern Mariana Islands"]
def nk(s):
    s = unicodedata.normalize("NFKD", str(s).casefold()); s = "".join(ch for ch in s if not unicodedata.combining(ch)).replace("ı", "i").replace("ß", "ss")
    return re.sub(r"[^0-9a-z]+", " ", s).strip()
_DROP = re.compile(r"^(canton of|canton de|kanton|distrito de|distrito da|distrito do|ciudad autonoma de|province of|provincia de|region of|autonomous community of|autonomous region of the|autonomous region of|community of|comunidad de|comunidad foral de|principality of|principado de|state of|estado de)\s+|\s+(district|province|canton|prefecture|governorate|county)$")
MAN = {  # normalized variant -> canonical (only what the accent-insensitive match cannot reach)
 "esp": {"catalonia": "Cataluña", "catalunya": "Cataluña", "castile and leon": "Castilla y León", "castile la mancha": "Castilla-La Mancha", "castilla la mancha": "Castilla-La Mancha", "valencian community": "Comunidad Valenciana",
         "comunitat valenciana": "Comunidad Valenciana", "valencia": "Comunidad Valenciana", "andalusia": "Andalucía", "basque country": "País Vasco", "euskadi": "País Vasco", "pais vasco": "País Vasco", "balearic islands": "Islas Baleares", "illes balears": "Islas Baleares",
         "baleares": "Islas Baleares", "canary islands": "Canarias", "islas canarias": "Canarias", "navarre": "Navarra", "nafarroa": "Navarra", "catalogne": "Cataluña", "asturias": "Asturias", "madrid": "Madrid", "murcia": "Murcia", "region de murcia": "Murcia", "aragon": "Aragón", "galicia": "Galicia", "rioja": "La Rioja", "la rioja": "La Rioja"},
 "che": {"zurich": "Zürich", "zuerich": "Zürich", "bern": "Bern", "berne": "Bern", "lucerne": "Luzern", "sankt gallen": "St. Gallen", "st gallen": "St. Gallen", "saint gall": "St. Gallen", "grisons": "Graubünden", "grigioni": "Graubünden", "wallis": "Valais", "geneva": "Genève", "geneve": "Genève", "genf": "Genève",
         "neuenburg": "Neuchâtel", "freiburg": "Fribourg", "tessin": "Ticino", "basel city": "Basel-Stadt", "basel stadt": "Basel-Stadt", "basel landschaft": "Basel-Landschaft", "basel land": "Basel-Landschaft", "vallese": "Valais", "svitto": "Schwyz", "appenzell outer rhodes": "Appenzell Ausserrhoden", "appenzell inner rhodes": "Appenzell Innerrhoden"},
 "por": {"lisbon": "Lisboa", "oporto": "Porto", "azores": "Açores", "autonomous region of the azores": "Açores", "madeira": "Madeira", "autonomous region of madeira": "Madeira", "setubal": "Setúbal", "braganca": "Bragança"},
 "tur": {"afyon": "Afyonkarahisar", "icel": "Mersin", "k maras": "Kahramanmaraş", "maras": "Kahramanmaraş", "urfa": "Şanlıurfa", "sanliurfa": "Şanlıurfa", "istanbul": "İstanbul", "izmir": "İzmir", "canakkale": "Çanakkale", "hakkari": "Hakkâri"},
 "mex": {"mexico city": "Ciudad de México", "distrito federal": "Ciudad de México", "cdmx": "Ciudad de México", "coahuila de zaragoza": "Coahuila", "michoacan de ocampo": "Michoacán", "veracruz de ignacio de la llave": "Veracruz", "mexico": "Estado de México", "state of mexico": "Estado de México"},
}
_idx = {}
def _index(c):
    if c not in _idx:
        names = states(c) + (TERR if c == "usa" else []); d = {nk(n): n for n in names}; d.update({k: v for k, v in MAN.get(c, {}).items()}); _idx[c] = d
    return _idx[c]
def canon(c, name):
    if not name: return ""
    k = nk(name); d = _index(c)
    if k in d: return d[k]
    k2 = _DROP.sub("", k); return d.get(k2, "")
def foreign(c, name):
    return any(canon(o, name) for o in ("aus", "can", "che", "esp", "mex", "por", "tur", "usa") if o != c)
