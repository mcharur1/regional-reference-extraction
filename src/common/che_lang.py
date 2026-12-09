"""Language of a Swiss speech (the corpus has no language column): 'de', 'fr', 'it', or 'unk' (too short / mixed).
Counts common function words in the first 300 words; the winner needs at least 3 hits and 1.5x the runner-up."""
import re

DE = set("der die das und ist nicht ein eine zu den dem mit auf für von wir ich sie es im als auch wird sich werden dass aber bei nach noch hat wenn oder wie nur sind".split())
FR = set("le la les des et est pas un une du de que qui dans pour sur au aux nous je il elle ce se ne plus par avec sont mais ont comme être cette aussi ou si".split())
IT = set("il lo gli che di per non una sono con nel della dei delle questo anche come più ma ha hanno nella degli alla suo loro".split())
_W = re.compile(r"[a-zàâçéèêëîïôûùüöäß']+")


def detect_lang(text):
    w = _W.findall(str(text).lower())[:300]
    s = {"de": sum(x in DE for x in w), "fr": sum(x in FR for x in w), "it": sum(x in IT for x in w)}
    k = max(s, key=s.get)
    return k if s[k] >= 3 and s[k] >= 1.5 * sorted(s.values())[-2] else "unk"
