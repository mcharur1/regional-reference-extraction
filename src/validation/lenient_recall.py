"""
src/validation/lenient_recall.py

Reports TWO recall AND TWO precision numbers (strict / lenient) for a finished validation run, without any LLM call:

  STRICT  : the unchanged scoring.py rule (exact lower-cased text AND category).
  LENIENT : the same rule plus judgement. A prediction and a gold entry are the SAME reference when,
            inside the same category, they differ only by articles/prepositions/punctuation or by extra
            words that do not point at another part of the text:
               "la guardia civil" = "guardia civil"      "Comunidad de Madrid" = "Madrid"
               "Grupo Vasco (PNV)" = "Grupo Vasco"
            A contiguous hierarchical mention ("Aeropuerto de Bilbao, País Vasco, España") is ONE reference
            whether the model returned it whole or split it into pieces (all pieces together cover it);
            and when the model returned it whole while the gold lists the pieces separately, those gold
            pieces count as one. A list joined by "y"/"e"/"o" ("Navarra, Aragón y Cataluña") is NOT collapsed.
            Category must still agree, so a C_2/C_3 disagreement is a miss in both numbers.

shared scoring.py is not touched. Every extra lenient match is written to <stem>_lenient_audit.csv so the
judgement can be checked by eye.

Run (project root):
  python src/validation/lenient_recall.py RUN_ID [--gold-xlsx PATH]
    --gold-xlsx : score against a corrected gold file instead of the run's frozen snapshot
"""
import argparse, csv, json, re, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
from common import config, scoring

COL = {"C_1": "Regional References (state, city, minicipality, parishes...)",
       "C_2": "Institutional Refereces (schools, museums, factories...)",
       "C_3": "Parliamentary Procedural or Government Bodies"}
STOP = {"el", "la", "los", "las", "lo", "del", "de", "al", "en", "a", "y", "e", "o", "u", "ni", "por", "para",
        "con", "un", "una", "unos", "unas", "d", "l"}
CONJ = {"y", "e", "o", "u", "ni"}

# English-language countries (usa, can, aus) need English articles/prepositions/conjunctions instead of the Spanish ones.
if config.COUNTRY.lower() in ("usa", "can", "aus"):
    STOP = {"the", "a", "an", "of", "in", "on", "at", "for", "to", "and", "or", "nor", "from", "by", "with", "s"}
    CONJ = {"and", "or", "nor"}


# Spain only: references that are not scored in recall or precision, whichever category the model gave them
# (they map to no autonomous community, so extracting them or not makes no difference).
IGNORE_ESP = [r"psoe", r"pnv", r"bng", r"eaj-? ?pnv",
              r"(vice)?president[ea]s? (primer[oa] |segund[oa] |economic[oa] )?(del gobierno|y ministr[oa] .*)",
              r"ministr[oa]s? (de|del|de la) .*", r"director general de .*", r"delegado del gobierno",
              r"abogado del estado", r"fiscalia", r"fiscal general del estado", r"fiscal especial .*",
              r"secretari[oa] general de (esta casa|el congreso|del congreso)",
              r"seguridad social", r"ministr[oa]s? \w+", r"ex ?secretari[oa] de .*"]   # predictions dropped only when C_3
IGNORE_ESP_ANY = [r"estado espanol"]                                                   # dropped in any category
IGNORE_ESP_EU = [r"grupo .*europe.*", r"grupo .* por europa", r"alianza de socialistas y demócratas",
                 r"alianza de socialistas y democratas"]                               # EU groups: C_2 or C_3 both accepted


def _norm_ignore(text):
    t = unicodedata.normalize("NFKD", text.lower().strip())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"^((senor|senora|el|la|los|las)\s+)+", "", t)


def _match(patterns, t):
    return any(re.fullmatch(p, t) for p in patterns)


def is_ignored(text, cat=None):
    """cat=None (gold): ignored if it matches any list. A prediction is ignored only in the categories the lists allow."""
    t = _norm_ignore(text)
    if cat is None:
        return _match(IGNORE_ESP, t) or _match(IGNORE_ESP_ANY, t) or _match(IGNORE_ESP_EU, t)
    return (_match(IGNORE_ESP_ANY, t) or (cat in ("C_2", "C_3") and _match(IGNORE_ESP_EU, t))
            or (cat == "C_3" and _match(IGNORE_ESP, t)))


def drop_ignored(preds, golds):
    ng = npd = 0
    out = []
    for d in (preds, golds):
        new = {}
        for sid, refs in d.items():
            if d is preds:
                keep = [r for r in refs if not is_ignored(r.get("extracted_text", ""), r.get("category"))]
                npd += len(refs) - len(keep)
            else:
                keep = [r for r in refs if not is_ignored(r.get("extracted_text", ""))]
                ng += len(refs) - len(keep)
            new[sid] = keep
        out.append(new)
    return out[0], out[1], ng, npd


PLACE_STEMS = r"(espan|andalu|catal|galleg|galicia|vasc|euskad|euskal|navarr|aragon|asturi|cantab|riojan|rioja|murci|canari|baler|mallorc|valenci|madrile|madrid|castilla|mancha|extremad|ceuta|melilla|barcelon|sevill|bilbao|vizca|guipuz|alav|zaragoz|malaga|granada|cadiz|huelva|jaen|cordob|almeri|alicant|toled|leon|burgos|valladolid|salamanc|zamora|palenci|segovi|avila|soria|guadalajar|cuenc|albacet|ciudad real|badajoz|caceres|lugo|ourense|pontevedra|coruna|tarragon|lleida|gerona|girona|huesca|teruel|santander|logrono|pamplon|vitoria|oviedo|gijon|europ|iberic|america|africa|asia|franc|aleman|portug|ingl|itali|marruec|catalu)"
def drop_c3_noplace(preds, golds):
    """Spain: C_3 refs that name no place/demonym are never geocoded -> not scored (C_1/C_2 untouched)."""
    def is_c3(c): return str(c).upper().replace("-", "_").endswith("C_3") or str(c).strip() in ("3", "C3")
    def noplace(t): return not re.search(PLACE_STEMS, _norm_ignore(t))
    n = [0, 0]
    out = []
    for k, d in enumerate((preds, golds)):
        new = {}
        for sid, refs in d.items():
            keep = [r for r in refs if not (is_c3(r.get("category")) and noplace(r.get("extracted_text", "")))]
            n[k] += len(refs) - len(keep)
            new[sid] = keep
        out.append(new)
    return out[0], out[1], n[1], n[0]


def toks(text):
    t = unicodedata.normalize("NFKD", text.lower().replace("\u0131", "i"))     # dotless i = i (ASCII-printed speeches write "TUBA'nin", the model may write "TUBA'n\u0131n")
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"\([^)]*\)", " ", t)                       # parenthesised acronym / label = extra words
    t = re.sub(r"['\u2019`]", "", t)                        # America's = Americas (the scans lose most apostrophes)
    return tuple(w for w in re.findall(r"[a-z0-9ñ]+", t) if w not in STOP)


def has_conj(text):
    return any(w in CONJ for w in re.findall(r"[a-záéíóúñ]+", text.lower()))


def sub(a, b):
    """token tuple a occurs contiguously inside b"""
    return bool(a) and len(a) <= len(b) and any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))


def same(a, b):
    return bool(a) and bool(b) and (a == b or sub(a, b) or sub(b, a))


def tur_form_same(a, b):
    """Turkey: the same name written with a different case/possessive suffix ("Israil'i" / "Israil", "Meclisinin" / "Meclisi").
    Same number of words; each word equal or one a prefix (>= 3 letters) of the other with at most 4 letters left over.
    A geocoder maps both forms to the same place, so the pair counts as a match."""
    if not a or not b or len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        s_, l_ = (x, y) if len(x) <= len(y) else (y, x)
        if len(s_) < 3 or not l_.startswith(s_) or len(l_) - len(s_) > 4:
            return False
    return True


GENERIC_C3_RE = re.compile(r"^(the )?(federal government|national government|government|administration|congress|house|senate|house of representatives|"
                           r"(house |senate )?(and senate |and house )?conferees|committee of conference|legislative clerk|parliamentarian|"
                           r"public printer|members of (this )?congress|[a-z]+ administration)$")


RULE_FP_RE = re.compile(r"^(medicare|medicaid)( program| plan| prescription drug plan| part [a-d])?$")


def lenient_speech(preds, golds):
    """-> (n_gold_effective, tp_strict, tp_lenient, audit rows, n_pred_effective). Matching is done per category.
    n_gold_effective / n_pred_effective count a contiguous mention returned or annotated in pieces ONCE, so lenient
    recall = tp_lenient / n_gold_effective and lenient precision = tp_lenient / n_pred_effective."""
    audit, tp_s, tp_l, n_gold, n_pred = [], 0, 0, 0, 0
    for cat in ("C_1", "C_2", "C_3"):
        P = [r["extracted_text"].strip() for r in preds if r.get("category") == cat and r.get("extracted_text")]
        G = [r["extracted_text"].strip() for r in golds if r.get("category") == cat and r.get("extracted_text")]
        n_gold += len(G)
        n_pred += len(P)
        # 1) strict: exact lower-cased text, count by count (identical to scoring.py)
        pc, gc = Counter(x.lower() for x in P), Counter(x.lower() for x in G)
        strict = sum(min(pc[k], gc[k]) for k in gc)
        tp_s += strict
        P_left, G_left = [], []
        pc2 = Counter(); gc2 = Counter()
        for k in gc: gc2[k] = gc[k] - min(pc[k], gc[k])
        for k in pc: pc2[k] = pc[k] - min(pc[k], gc[k])
        G_left = [g for g in G if gc2[g.lower()] > 0 and not gc2.update({g.lower(): -1}) ]  # keep surplus copies
        P_left = [p for p in P if pc2[p.lower()] > 0 and not pc2.update({p.lower(): -1}) ]
        gained = 0
        # 2) one prediction that holds several different gold pieces (hierarchical mention) -> they count as ONE
        for p in sorted(P_left, key=lambda x: -len(toks(x))):
            tp_ = toks(p)
            inside = [g for g in G_left if toks(g) and sub(toks(g), tp_) and toks(g) != tp_]
            # one gold copy per distinct piece, and only pieces that are not nested in another piece
            # ("Cádiz" inside "Bahía de Cádiz" is the same words, not another reference)
            seen, pieces = set(), []
            for g in sorted(inside, key=lambda x: -len(toks(x))):
                gt = toks(g)
                if gt in seen or any(sub(gt, s) for s in seen):
                    continue
                seen.add(gt); pieces.append(g)
            if len(pieces) >= 2 and not has_conj(p):
                for g in pieces: G_left.remove(g)
                P_left.remove(p)
                n_gold -= len(pieces) - 1
                gained += 1
                audit.append((cat, "; ".join(pieces), p, "gold pieces = one contiguous mention"))
        # 3) several predictions that together cover one gold hierarchical mention
        for g in sorted(G_left, key=lambda x: -len(toks(x))):
            gt = toks(g)
            parts = [p for p in P_left if toks(p) and sub(toks(p), gt) and toks(p) != gt]
            cover = set(w for p in parts for w in toks(p))
            if len(parts) >= 2 and cover >= set(gt) and not has_conj(g):
                for p in parts: P_left.remove(p)
                n_pred -= len(parts) - 1                      # the pieces are ONE prediction
                G_left.remove(g); gained += 1
                audit.append((cat, g, "; ".join(parts), "split pieces cover one gold mention"))
        # 4) same reference with extra / missing words (articles, prepositions, acronym in brackets, ...)
        for g in list(G_left):
            gt = toks(g)
            cand = [p for p in P_left if same(gt, toks(p))]
            if cand:
                p = min(cand, key=lambda x: abs(len(toks(x)) - len(gt)))
                P_left.remove(p); G_left.remove(g); gained += 1
                audit.append((cat, g, p, "extra/missing words"))
        # 5) Turkey only: same name, different suffix (geocodes to the same place)
        if config.COUNTRY.lower() == "tur":
            for g in list(G_left):
                gt = toks(g)
                cand = [p for p in P_left if tur_form_same(gt, toks(p))]
                if cand:
                    p = cand[0]
                    P_left.remove(p); G_left.remove(g); gained += 1
                    audit.append((cat, g, p, "same name, different suffix"))
        tp_l += strict + gained
    return n_gold, tp_s, tp_l, audit, n_pred


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id"); ap.add_argument("--gold-xlsx")
    ap.add_argument("--known-fp", help="CSV (idx,category,text) of predictions that are CLEAR false positives caused by a rule "
                    "missing from the prompt; they are dropped to give an 'adjusted' precision next to the real one "
                    "(default for usa: temp_output/usa_gold_fix/known_false_positives.csv if it exists)")
    ap.add_argument("--no-ignore", action="store_true", help="Spain: score the ignored references too")
    ap.add_argument("--strict-c3", action="store_true", help="Spain: also score C_3 refs that name no place/demonym")
    ap.add_argument("--merge-c1c2", action="store_true", help="count a C_1/C_2 category swap as a match (both map to a community)")
    a = ap.parse_args()
    cty = config.COUNTRY
    rd = config.local_run_dir(cty, a.run_id)
    stem = f"{cty.lower()}_sample180_{a.run_id}"
    if cty.lower() == "usa": stem = f"usa_corrected180_{a.run_id}"  # TEMP-USA: own name for the USA gold/runs; delete this line to revert
    preds = json.loads((rd / f"{stem}_predictions.json").read_text(encoding="utf-8"))
    if a.gold_xlsx:
        golds = scoring.convert_excel_to_json(a.gold_xlsx, col_map=COL, id_col="idx", text_col="text")
    else:
        golds = json.loads((rd / f"{stem}_gold.json").read_text(encoding="utf-8"))
    if cty.lower() in ("usa", "mex", "tur"):      # same block adjustment as the strict score (see test_prompt.score_for_country)
        from common import mexico_preprocess as mx
        preds, golds, n_cov = mx.exclude_block_covered_references(preds, golds)
        print(f"{n_cov} gold references lie inside removed pre-processed blocks and are not scored")
    import copy
    raw_p, raw_g = copy.deepcopy(preds), copy.deepcopy(golds)       # everything, nothing excluded: the real strict score
    if cty.lower() == "esp" and not a.no_ignore:
        preds, golds, n_ig_g, n_ig_p = drop_ignored(preds, golds)
        print(f"Ignored (not scored either way): {n_ig_g} gold references, {n_ig_p} predictions "
              f"(person titles, 'Estado español', acronym-only parties; see IGNORE_ESP)")
    if cty.lower() == "esp" and not a.strict_c3:
        preds, golds, n3g, n3p = drop_c3_noplace(preds, golds)
        print(f"C_3 with no place/demonym (never geocoded, not scored): {n3g} gold, {n3p} predictions")
    if a.merge_c1c2:
        for d in (preds, golds):
            for refs in d.values():
                for r in refs:
                    if r.get("category") == "C_2": r["category"] = "C_1"
        print("C_1 and C_2 merged: a swap between them counts as a match; C_2 rows below are empty")
    ids = sorted(set(map(str, preds)) & set(map(str, golds)))

    known = a.known_fp or (str(SRC.parent / "temp_output/usa_gold_fix/known_false_positives.csv") if cty.lower() == "usa" else None)
    adj_preds = None
    if known and Path(known).exists():
        drop = Counter()
        for row in csv.DictReader(open(known, encoding="utf-8")):
            drop[(str(row["idx"]), row["category"], row["text"].strip().lower())] += 1
        adj_preds, n_drop = {}, 0
        for sid, refs in preds.items():
            keep = []
            for r in refs:
                k = (str(sid), r.get("category"), (r.get("extracted_text") or "").strip().lower())
                if RULE_FP_RE.match(k[2]):                 # prompt-rule false positives that are dropped later anyway (benefit programs)
                    n_drop += 1
                elif k[1] == "C_3" and GENERIC_C3_RE.match(re.sub(r"[^a-z ]", "", k[2]).strip()):   # generic labels (federal government, conferees, ...): dropped in post-processing
                    n_drop += 1
                elif drop[k] > 0:
                    drop[k] -= 1; n_drop += 1
                else:
                    keep.append(r)
            adj_preds[sid] = keep
    strict_rep = scoring.score_all(preds, golds)["overall"]
    strict_all = scoring.score_all(raw_p, raw_g)["overall"]
    raw_cat = {}
    for cat in ("C_1", "C_2", "C_3"):
        tp = fn = fp = 0
        for sid in set(map(str, raw_p)) & set(map(str, raw_g)):
            r = scoring.score_all({sid: [x for x in raw_p[sid] if x.get("category") == cat]},
                                  {sid: [x for x in raw_g[sid] if x.get("category") == cat]})["overall"]
            tp += r["tp"]; fn += r["fn"]; fp += r["fp"]
        raw_cat[cat] = (tp, tp + fn, tp + fp)
    tot_g = tot_s = tot_l = tot_p = 0
    rows, per_cat = [], defaultdict(lambda: [0, 0, 0, 0, 0])
    for sid in ids:
        n, s, l, aud, npred = lenient_speech(preds.get(sid, []), golds.get(sid, []))
        tot_g += n; tot_s += s; tot_l += l; tot_p += npred
        rows += [(sid,) + r for r in aud]
    for cat in ("C_1", "C_2", "C_3"):
        for sid in ids:
            pc = [r for r in preds.get(sid, []) if r.get("category") == cat]
            gc = [r for r in golds.get(sid, []) if r.get("category") == cat]
            n, s, l, _, npred = lenient_speech(pc, gc)
            per_cat[cat][0] += n; per_cat[cat][1] += s; per_cat[cat][2] += l; per_cat[cat][3] += len(gc); per_cat[cat][4] += npred

    out = rd / f"{stem}_lenient_audit.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["speech_id", "category", "gold", "prediction", "why counted"]); w.writerows(rows)
    print(f"Run {a.run_id} | gold: {'corrected file' if a.gold_xlsx else 'run snapshot'} | {len(ids)} speeches")
    lp, lr = tot_l / tot_p, tot_l / tot_g
    print(f"STRICT (EVERYTHING scored, no exclusions)  recall: {strict_all['recall']:.3f} ({strict_all['tp']} / {strict_all['tp'] + strict_all['fn']})  "
          f"precision {strict_all['precision']:.3f} ({strict_all['tp']} / {strict_all['tp'] + strict_all['fp']})")
    for cat, (tp, g, pp) in raw_cat.items():
        print(f"   {cat}: strict recall {tp / g:.3f} ({tp}/{g})  strict precision {tp / pp:.3f} ({tp}/{pp})" if g and pp else f"   {cat}: n/a")
    print("--- with exclusions (person titles, Estado español, acronym parties, C_3 with no place) ---")
    print(f"strict  recall: {strict_rep['recall']:.3f}  ({strict_rep['tp']} / {strict_rep['tp'] + strict_rep['fn']})  "
          f"precision {strict_rep['precision']:.3f}  ({strict_rep['tp']} / {strict_rep['tp'] + strict_rep['fp']})")
    print(f"LENIENT recall: {lr:.3f}  ({tot_l} / {tot_g} gold refs after merging contiguous mentions)  "
          f"precision {lp:.3f}  ({tot_l} / {tot_p} predictions after merging contiguous mentions)  F1 {2 * lp * lr / (lp + lr):.3f}")
    for cat, (n, s_, l, raw, npd) in per_cat.items():
        print(f"   {cat}: strict recall {s_ / raw:.3f} ({s_}/{raw})  lenient recall {l / n:.3f} ({l}/{n})  lenient precision {l / npd:.3f} ({l}/{npd})"
              if n and npd else f"   {cat}: no gold or no predictions")
    if adj_preds is not None:
        rep = scoring.score_all(adj_preds, golds)["overall"]
        al = sum(lenient_speech(adj_preds.get(sid, []), golds.get(sid, []))[2] for sid in ids)
        ap_ = sum(lenient_speech(adj_preds.get(sid, []), golds.get(sid, []))[4] for sid in ids)
        print(f"ADJUSTED (dropping {n_drop} known prompt-rule false positives from {Path(known).name}): "
              f"strict precision {rep['precision']:.3f} ({rep['tp']} / {rep['tp'] + rep['fp']}), "
              f"lenient precision {al / ap_:.3f} ({al} / {ap_})")
    base = adj_preds if adj_preds is not None else preds
    ng = {sid: [r for r in refs if not (r.get("category") == "C_3" and GENERIC_C3_RE.match(re.sub(r"[^a-z ]", "", (r.get("extracted_text") or "").lower()).strip()))]
          for sid, refs in base.items()}
    n_gen = sum(len(base[sid]) - len(ng[sid]) for sid in base)
    rg = scoring.score_all(ng, golds)["overall"]
    gl = sum(lenient_speech(ng.get(sid, []), golds.get(sid, []))[2] for sid in ids)
    gp = sum(lenient_speech(ng.get(sid, []), golds.get(sid, []))[4] for sid in ids)
    print(f"WITHOUT GENERIC C_3 (also dropping {n_gen} generic labels such as federal government, conferees; strict counts them above): "
          f"strict precision {rg['precision']:.3f} ({rg['tp']} / {rg['tp'] + rg['fp']}), lenient precision {gl / gp:.3f} ({gl} / {gp})")
    print(f"Extra lenient matches written to {out.name} ({len(rows)} rows) - check them.")


if __name__ == "__main__":
    main()
