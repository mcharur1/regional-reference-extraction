"""Safe demonym / place-adjective forms (German, French, Italian) for the deterministic lexicon pass of che_post.
Left OUT on purpose (the model decides, because they are also the name of a language or of a place): deutsch/allemand/tedesco, französisch/français/francese,
italienisch/italien/italiano, englisch/anglais/inglese, spanisch/espagnol, arabisch/arabe, russe, indien (India), and bare canton / country names."""
import re

_N = r"(?:in|innen|n|s)?"
_PATTERNS = [
    # cantons
    r"z(?:ü|ue)rcher" + _N, r"zurichois(?:e|es)?", r"zurighes[ei]", r"berner" + _N, r"bernois(?:e|es)?", r"luzerner" + _N, r"lucernois(?:e|es)?", r"urner" + _N,
    r"uranais(?:e|es)?", r"schwyzer" + _N, r"schwytzois(?:e|es)?", r"obwaldner" + _N, r"nidwaldner" + _N, r"glarner" + _N, r"zuger" + _N, r"zougois(?:e|es)?",
    r"freiburger" + _N, r"fribourgeois(?:e|es)?", r"solothurner" + _N, r"soleurois(?:e|es)?", r"basler" + _N, r"b(?:â|a)lois(?:e|es)?", r"baselbieter" + _N,
    r"schaffhauser" + _N, r"schaffhousois(?:e|es)?", r"appenzeller" + _N, r"appenzellois(?:e|es)?", r"b(?:ü|ue)ndner" + _N, r"aargauer" + _N,
    r"argovien(?:s|ne|nes)?", r"thurgauer" + _N, r"thurgovien(?:s|ne|nes)?", r"tessiner" + _N, r"tessinois(?:e|es)?", r"ticines[ei]", r"waadtl(?:ä|ae)nder" + _N,
    r"vaudois(?:e|es)?", r"vodes[ei]", r"walliser" + _N, r"valaisan(?:s|ne|nes)?", r"vallesan[oaie]", r"neuenburger" + _N, r"neuch[âa]telois(?:e|es)?",
    r"genfer" + _N, r"genevois(?:e|es)?", r"ginevrin[oaie]", r"jurassier" + _N, r"jurassien(?:s|ne|nes)?",
    # regions of Switzerland
    r"(?:deutsch|west|ost|inner|zentral|nord|s(?:ü|ue)d)schweizer" + _N, r"romands?", r"romande?s?", r"alémaniques?", r"welsche[nrms]?",
    # towns
    r"lausannois(?:e|es)?", r"bieler" + _N, r"biennois(?:e|es)?", r"winterthurer" + _N, r"churer" + _N, r"luganes[ei]", r"locarnes[ei]", r"bellinzones[ei]",
    r"thuner" + _N,
    # neighbours and Europe
    r"österreichisch\w*", r"autrichien(?:s|ne|nes)?", r"austriac[oaie]", r"liechtensteinisch\w*", r"liechtensteinois(?:e|es)?",
    r"europ(?:ä|ae)isch\w*", r"europ[ée]en(?:s|ne|nes)?", r"europe[oaie]", r"portugiesisch\w*", r"portugais(?:e|es)?", r"britisch\w*", r"britanniques?",
    r"irisch\w*", r"irlandais(?:e|es)?", r"niederl(?:ä|ae)ndisch\w*", r"holl(?:ä|ae)ndisch\w*", r"n[ée]erlandais(?:e|es)?", r"belgisch\w*", r"belges?",
    r"luxemburgisch\w*", r"luxembourgeois(?:e|es)?", r"polnisch\w*", r"polonais(?:e|es)?", r"ungarisch\w*", r"hongrois(?:e|es)?", r"tschechisch\w*", r"tch[èe]ques?",
    r"slowakisch\w*", r"slovaques?", r"griechisch\w*", r"grecs?", r"grecque?s?", r"schwedisch\w*", r"su[ée]dois(?:e|es)?", r"norwegisch\w*",
    r"norv[ée]gien(?:s|ne|nes)?", r"d(?:ä|ae)nisch\w*", r"danois(?:e|es)?", r"finnisch\w*", r"finlandais(?:e|es)?", r"nordisch\w*", r"nordiques?",
    r"ukrainisch\w*", r"ukrainien(?:s|ne|nes)?", r"serbisch\w*", r"serbes?", r"kroatisch\w*", r"croates?", r"bosnisch\w*", r"bosniaques?",
    r"albanisch\w*", r"albanais(?:e|es)?", r"bulgarisch\w*", r"bulgares?", r"rum(?:ä|ae)nisch\w*", r"roumain(?:s|e|es)?", r"kosovarisch\w*", r"kosovar(?:s|e|es)?",
    r"russisch\w*", r"ru(?:ss)[oaie]",
    # Near East, Africa, Asia, Americas, Oceania
    r"t(?:ü|ue)rkisch\w*", r"turcs?", r"turque?s?", r"israelisch\w*", r"isra[ée]lien(?:s|ne|nes)?", r"pal(?:ä|ae)stinensisch\w*", r"palestinien(?:s|ne|nes)?",
    r"syrisch\w*", r"syrien(?:s|ne|nes)?", r"libanesisch\w*", r"libanais(?:e|es)?", r"irakisch\w*", r"irakien(?:s|ne|nes)?", r"iranisch\w*", r"iranien(?:s|ne|nes)?",
    r"afghanisch\w*", r"(?:ä|ae)gyptisch\w*", r"[ée]gyptien(?:s|ne|nes)?", r"libysch\w*", r"tunesisch\w*", r"tunisien(?:s|ne|nes)?", r"algerisch\w*",
    r"alg[ée]rien(?:s|ne|nes)?", r"marokkanisch\w*", r"marocain(?:s|e|es)?", r"saudisch\w*", r"nahöstlich\w*", r"proche-orientale?s?",
    r"m[ée]diterran[ée]en(?:s|ne|nes)?", r"mediterran\w*", r"afrikanisch\w*", r"africain(?:s|e|es)?", r"african[oaie]", r"eritreisch\w*", r"[ée]rythr[ée]en(?:s|ne|nes)?",
    r"somalisch\w*", r"nigerianisch\w*", r"s(?:ü|ue)dafrikanisch\w*", r"asiatisch\w*", r"asiatiques?", r"chinesisch\w*", r"chinois(?:e|es)?", r"cines[ei]",
    r"japanisch\w*", r"japonais(?:e|es)?", r"indisch\w*", r"pakistanisch\w*", r"koreanisch\w*", r"vietnamien(?:s|ne|nes)?", r"tibetisch\w*", r"tib[ée]tain(?:s|e|es)?",
    r"amerikanisch\w*", r"am[ée]ricain(?:s|e|es)?", r"american[oaie]", r"kanadisch\w*", r"canadien(?:s|ne|nes)?", r"mexikanisch\w*", r"mexicain(?:s|e|es)?",
    r"brasilianisch\w*", r"br[ée]silien(?:s|ne|nes)?", r"argentinisch\w*", r"kubanisch\w*", r"cubain(?:s|e|es)?", r"australisch\w*", r"australien(?:s|ne|nes)?",
]
DEMONYM_RX = re.compile(r"(?<![\w\-])(?:" + "|".join(_PATTERNS) + r")(?![\w\-])", re.I)
