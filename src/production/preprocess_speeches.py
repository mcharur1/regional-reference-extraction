"""
src/production/preprocess_speeches.py   -- STAGE 1 of 3

Cleans every speech (country-specific preprocessing, if any) and applies the
minimum-word rule BEFORE anything can reach OpenAI. A speech with fewer than
MIN_WORDS_FOR_LLM real words (tokens containing a letter) -- either as given or
after preprocessing -- gets status "not_enough_words" and is never put in a
batch file.

Usage:
    python src/production/preprocess_speeches.py --input speeches.csv [--run-id 20261007_101500]

Input columns: text, idx, date, country   (csv / xlsx / parquet / rds / json[l])
Output (src/production/runs/<run_id>/):  preprocessed.jsonl, preprocess_summary.json
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone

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
        "kept_segments": pre["kept_segments"],         # to map LLM positions back to the original speech
        "cleaned_text": cleaned if status == pc.STATUS_PENDING else None,   # skipped speeches never leave this file
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only process the first N rows (for test runs)")
    ap.add_argument("--country", default=None, help="country code to use if the file has no 'country' column")
    ap.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
    args = ap.parse_args()

    df = pc.load_table(args.input, default_country=args.country)
    if args.limit:
        df = df.head(args.limit)
    records, seen = [], set()
    for row in df.itertuples(index=False):
        country = pc.normalize_country(row.country)
        speech_id = pc.fmt_id(row.idx)
        if (country, speech_id) in seen:
            raise ValueError(f"Duplicate idx {speech_id!r} for country {country!r}; idx must be unique per country.")
        seen.add((country, speech_id))
        records.append(preprocess_row(speech_id, country, row.date, row.text))

    out_dir = pc.run_dir(args.run_id)
    pc.write_jsonl(out_dir / "preprocessed.jsonl", records)

    by_country = {}
    for r in records:
        c = by_country.setdefault(r["country"], Counter())
        c["total"] += 1
        c[r["status"] if r["skip_detail"] is None else r["skip_detail"]] += 1
    summary = {"run_id": args.run_id, "input": str(args.input), "min_words": tp.MIN_WORDS_FOR_LLM,
               "total_speeches": len(records), "by_country": {k: dict(v) for k, v in by_country.items()}}
    (out_dir / "preprocess_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Run {args.run_id}: {len(records)} speeches")
    for c, counts in summary["by_country"].items():
        print(f"  {c}: {dict(counts)}")
    print(f"Saved: {out_dir / 'preprocessed.jsonl'}")


if __name__ == "__main__":
    main()
