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


def toks(text):
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"\([^)]*\)", " ", t)                       # parenthesised acronym / label = extra words
    return tuple(w for w in re.findall(r"[a-z0-9ñ]+", t) if w not in STOP)


def has_conj(text):
    return any(w in CONJ for w in re.findall(r"[a-záéíóúñ]+", text.lower()))


def sub(a, b):
    """token tuple a occurs contiguously inside b"""
    return bool(a) and len(a) <= len(b) and any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))


def same(a, b):
    return bool(a) and bool(b) and (a == b or sub(a, b) or sub(b, a))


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
        tp_l += strict + gained
    return n_gold, tp_s, tp_l, audit, n_pred


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id"); ap.add_argument("--gold-xlsx")
    a = ap.parse_args()
    cty = config.COUNTRY
    rd = config.local_run_dir(cty, a.run_id)
    stem = f"{cty.lower()}_sample180_{a.run_id}"
    preds = json.loads((rd / f"{stem}_predictions.json").read_text(encoding="utf-8"))
    if a.gold_xlsx:
        golds = scoring.convert_excel_to_json(a.gold_xlsx, col_map=COL, id_col="idx", text_col="text")
    else:
        golds = json.loads((rd / f"{stem}_gold.json").read_text(encoding="utf-8"))
    if cty.lower() in ("usa", "mex"):      # same block adjustment as the strict score (see test_prompt.score_for_country)
        from common import mexico_preprocess as mx
        preds, golds, n_cov = mx.exclude_block_covered_references(preds, golds)
        print(f"{n_cov} gold references lie inside removed pre-processed blocks and are not scored")
    ids = sorted(set(map(str, preds)) & set(map(str, golds)))

    strict_rep = scoring.score_all(preds, golds)["overall"]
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
    print(f"STRICT  recall: {strict_rep['recall']:.3f}  ({strict_rep['tp']} / {strict_rep['tp'] + strict_rep['fn']})  "
          f"precision {strict_rep['precision']:.3f}  ({strict_rep['tp']} / {strict_rep['tp'] + strict_rep['fp']})")
    print(f"LENIENT recall: {lr:.3f}  ({tot_l} / {tot_g} gold refs after merging contiguous mentions)  "
          f"precision {lp:.3f}  ({tot_l} / {tot_p} predictions after merging contiguous mentions)  F1 {2 * lp * lr / (lp + lr):.3f}")
    for cat, (n, s_, l, raw, npd) in per_cat.items():
        print(f"   {cat}: strict recall {s_ / raw:.3f} ({s_}/{raw})  lenient recall {l / n:.3f} ({l}/{n})  lenient precision {l / npd:.3f} ({l}/{npd})"
              if n and npd else f"   {cat}: no gold or no predictions")
    print(f"Extra lenient matches written to {out.name} ({len(rows)} rows) - check them.")


if __name__ == "__main__":
    main()
