"""TEMP-USA: general drop list. Removes extractions that are NEVER references in any US speech:
bare chamber/party/government labels, conferees, Public Printer, Congressional Record, bill/resolution numbers,
benefit programs and bare office-holder titles. Exact whole-string match only (never a substring), so a real
place/institution can't be dropped. Applied to LLM output before repeat fill."""
import re
_N = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s.]", "", str(s).lower().replace("'", ""))).strip(" .")
BARE = {
 "senate","house","congress","house of representatives","the senate","the house","the congress","the house of representatives",
 "members of congress","conferees","house conferees","senate conferees","house and senate conferees","committee of conference",
 "conference committee","public printer","record","congressional record","the record","federal government","government",
 "administration","the administration","democrats","republicans","democratic party","republican party","the democrats","the republicans",
 "social security","medicare","medicaid","head start","senate amendment","senate bill","house bill","nation","the nation",
 "president","the president","vice president","the vice president","speaker","the speaker","comptroller general","the comptroller general",
 "attorney general","the attorney general","hmo","hmos","insurers","insurance companies","hospitals","banks","unions","schools","the media","states","district","the states","the district","english","hispanic","hispanics","latino","latinos","african american","african americans","africanamerican","africanamericans","african-american","african-americans","speakers table",
}
NUM = re.compile(r"^(h\s?\.?\s?r\.?|s\.?|h\.?\s?res\.?|s\.?\s?res\.?|h\.?\s?j\.?\s?res\.?|s\.?\s?j\.?\s?res\.?|h\.?\s?con\.?\s?res\.?|"
                 r"(house|senate)( joint| concurrent)? resolution)\s*\d+$")
ADMIN = re.compile(r"^(the )?(washington|adams|jefferson|madison|monroe|jackson|lincoln|grant|hoover|roosevelt|truman|eisenhower|kennedy|johnson|nixon|ford|carter|reagan|bush|clinton|obama|trump|biden) administration$")
DOC = re.compile(r"^(senate|house) (document|report|bill|print|calendar) (no\.? ?)?\d+$|^(\w+ ){0,2}(substitute|amendment)$")
TITLE = re.compile(r"^(the )?(president|vice president) of the united states$|^(the )?(deputy |under |assistant )?secretary of [a-z ]{3,40}$")
BODY = re.compile(r"committee|department|commission|board|agency|council|office|bureau|administration|service|corporation")
def is_generic(text):
    n = _N(text)
    if n in BARE or NUM.match(n) or ADMIN.match(n) or DOC.match(n): return True
    if TITLE.match(n) and not BODY.search(n): return True
    return False
def drop_generic(refs):
    kept = [r for r in refs if not is_generic(r["extracted_text"])]
    return kept


# --- category override for names that are ALWAYS places (a country or "State of X"): the model sometimes calls them C_2/C_3
try:
    from common import gazetteer_usa as _gz
except ImportError:
    import gazetteer_usa as _gz
_AMB = {"georgia", "jordan", "turkey", "chad", "niger", "guinea"}
COUNTRY_NAMES = {_N(x.replace("_", " ")) for x in _gz.COUNTRIES} - _AMB
COUNTRY_NAMES |= {"soviet union", "u.s.s.r", "ussr", "peoples republic of china", "republic of china", "burma", "nazi germany",
                  "united states", "u.s", "united states of america", "america", "usa"}
STATE_OF = re.compile(r"^(the )?(state|commonwealth) of [a-z ]+$")
def recategorize(refs):
    for r in refs:
        if r["category"] in ("C_2", "C_3"):
            n = _N(r["extracted_text"])
            if n in COUNTRY_NAMES or (STATE_OF.match(n) and "department" not in n and "university" not in n):
                r["category"] = "C_1"; r["recategorised"] = True
    return refs
