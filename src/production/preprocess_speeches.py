"""
src/production/preprocess_speeches.py   -- STAGE 1 of 3

Cleans every speech (country-specific preprocessing, if any) and applies the
minimum-word rule BEFORE anything can reach OpenAI. A speech with fewer than
MIN_WORDS_FOR_LLM real words (tokens containing a letter) -- either as given or
after preprocessing -- gets status "not_enough_words" and is never put in a
batch file.

Usage:
    python src/production/preprocess_speeches.py --input speeches.csv [--run-id 20261007_101500]
        [--exclude-ids processed_speech_ids.csv] [--sample 1000 --seed 42]

--exclude-ids  csv with columns speech_id, country: speeches already processed (e.g. the validation gold
               dataset) are removed BEFORE anything else, so they can never be sent again.
--sample N     after exclusion, draw N speeches uniformly at random (reproducible with --seed).
Rows that are exact duplicates (same idx, date and text) are collapsed to one. The same idx with
DIFFERENT text keeps the first row, and the dropped ids are listed in preprocess_summary.json
(the run never stops because of duplicate ids).

Input columns: text, idx, date, country   (csv / xlsx / parquet / rds / json[l])
Output (src/production/runs/<run_id>/):  preprocessed.jsonl, preprocess_summary.json
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

import pipeline_core as pc

tp = pc.tp


def preprocess_row(speech_id, country, date, raw_text):
    raw_text = raw_text if isinstance(raw_text, str) else ""
    pre = pc.preprocess_text(country, raw_text)
    cleaned = pre["cleaned_text"]

    raw_real_words = tp.count_words(raw_text)
    cleaned_real_words = tp.count_words(cleaned)
    if raw_real_words < tp.MIN_WORDS_FOR_LLM:
        status, skip_detail = pc.STATUS_NOT_ENOUGH, "below_minimum_raw"
    elif cleaned_real_words < tp.MIN_WORDS_FOR_LLM:
        status, skip_detail = pc.STATUS_NOT_ENOUGH, "below_minimum_after_preprocessing"
    else:
        status, skip_detail = pc.STATUS_PENDING, None

    if status == pc.STATUS_PENDING and str(country).lower() == "aus":      # Australia: nothing to extract -> no LLM call
        from common import aus_post as _ap
        if not _ap.has_candidate(cleaned):
            status, skip_detail = pc.STATUS_NO_REFS, "no_candidate_reference"

    return {
        "speech_id": speech_id,
        "country": country,
        "status": status,
        "skip_detail": skip_detail,
        "preprocess": {"applied": pre["applied"], "n_blocks": len(pre["blocks"])},
        "n_words_original": len(raw_text.split()),
        "n_words_sent": len(cleaned.split()) if status == pc.STATUS_PENDING else 0,
        "meta": {"date": pc.fmt_date(date)},
        "blocks": pre["blocks"],                       # removed text, already original-speech coordinates
        "segment_starts": pre.get("segment_starts"),   # records glued under one id (USA): chunked separately
        "kept_segments": pre["kept_segments"],         # to map LLM positions back to the original speech
        "cleaned_text": cleaned if status == pc.STATUS_PENDING else None,   # skipped speeches never leave this file
        "text_hash": pc.text_hash(raw_text),           # same text under another idx is extracted only once
        "duplicate_of": None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only process the first N rows (for test runs)")
    ap.add_argument("--country", default=None, help="country code to use if the file has no 'country' column")
    ap.add_argument("--exclude-ids", default=None, help="csv (speech_id, country) of speeches to leave out")
    ap.add_argument("--sample", type=int, default=None, help="random sample of N speeches (after exclusion)")
    ap.add_argument("--seed", type=int, default=42, help="seed for --sample")
    ap.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
    args = ap.parse_args()

    df = pc.load_table(args.input, default_country=args.country)
    n_input = len(df)
    n_exact_dups = int(df.duplicated(subset=["idx", "date", "text"]).sum())
    df = df.drop_duplicates(subset=["idx", "date", "text"], keep="first")
    n_excluded = 0
    processed_hash = {}
    if args.exclude_ids:
        ex = pd.read_csv(args.exclude_ids, dtype={"speech_id": str})
        if "text_hash" in ex.columns:                     # texts already processed (under any idx)
            for h, i in zip(ex["text_hash"], ex["speech_id"]):
                if isinstance(h, str) and h:
                    processed_hash.setdefault(h, str(i))
        excl = {(pc.normalize_country(c), pc.fmt_id(i)) for c, i in zip(ex["country"], ex["speech_id"])}
        keep = [(pc.normalize_country(c), pc.fmt_id(i)) not in excl for c, i in zip(df["country"], df["idx"])]
        n_excluded = len(df) - sum(keep)
        df = df[keep]
    if args.sample:
        df = df.sample(n=min(args.sample, len(df)), random_state=args.seed).sort_values("idx")
    if args.limit:
        df = df.head(args.limit)
    records, seen, conflicting_dups = [], set(), []
    for row in df.itertuples(index=False):
        country = pc.normalize_country(row.country)
        speech_id = pc.fmt_id(row.idx)
        if (country, speech_id) in seen:
            # same idx, DIFFERENT text (exact copies were already collapsed): keep the first, never stop the run
            conflicting_dups.append({"country": country, "speech_id": speech_id})
            continue
        seen.add((country, speech_id))
        records.append(preprocess_row(speech_id, country, row.date, row.text))

    # same text under a different idx: extract it ONCE, mark the others as duplicates of the first
    first_by_hash, dup_processed, dup_in_run = {}, 0, 0
    for r in records:
        h = r["text_hash"]
        if r["status"] != pc.STATUS_PENDING or not h:
            continue
        original = processed_hash.get(h)
        if original and original != r["speech_id"]:
            dup_processed += 1
        elif h in first_by_hash:
            original = first_by_hash[h]
            dup_in_run += 1
        else:
            first_by_hash[h] = r["speech_id"]
            continue
        r.update(status=pc.STATUS_DUPLICATE, skip_detail="same_text_as_" + original, duplicate_of=original,
                 cleaned_text=None, n_words_sent=0)

    out_dir = pc.run_dir(args.run_id)
    pc.write_jsonl(out_dir / "preprocessed.jsonl", records)

    by_country = {}
    for r in records:
        c = by_country.setdefault(r["country"], Counter())
        c["total"] += 1
        c[r["status"] if r["skip_detail"] is None or r["status"] == pc.STATUS_DUPLICATE else r["skip_detail"]] += 1
    summary = {"run_id": args.run_id, "input": str(args.input), "min_words": tp.MIN_WORDS_FOR_LLM,
               "input_rows": n_input, "exact_duplicate_rows_dropped": n_exact_dups,
               "same_idx_different_text_dropped": conflicting_dups,
               "excluded_already_processed": n_excluded, "exclude_file": args.exclude_ids,
               "duplicate_text_of_already_processed": dup_processed, "duplicate_text_within_run": dup_in_run,
               "sample": args.sample, "seed": args.seed if args.sample else None,
               "total_speeches": len(records), "by_country": {k: dict(v) for k, v in by_country.items()}}
    (out_dir / "preprocess_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Run {args.run_id}: {len(records)} speeches")
    for c, counts in summary["by_country"].items():
        print(f"  {c}: {dict(counts)}")
    print(f"Saved: {out_dir / 'preprocessed.jsonl'}")


if __name__ == "__main__":
    main()
