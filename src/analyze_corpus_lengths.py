"""
src/analyze_corpus_lengths.py

Counts how many speeches in a corpus file exceed the chunking threshold,
and projects the extra API calls chunking will add -- run this BEFORE
processing anything, to know the real cost/call impact per language.

Run: python -m src.analyze_corpus_lengths
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from common import config, api_client

CORPUS_FILE = "canada_full_corpus.xlsx"   # swap per language/country
COL_TEXT = "text"
CHUNK_THRESHOLD = api_client.CHUNK_WORD_THRESHOLD


def analyze(path):
    df = pd.read_excel(config.LOCAL_TEMP_FOLDER / path)
    word_counts = df[COL_TEXT].astype(str).str.split().str.len()

    total_speeches = len(df)
    over_threshold = (word_counts > CHUNK_THRESHOLD).sum()

    # Project calls: 1 per short speech, N chunks per long speech
    def chunks_needed(wc):
        if wc <= CHUNK_THRESHOLD:
            return 1
        return len(api_client.split_speech_into_chunks("x " * wc, max_words=CHUNK_THRESHOLD))

    projected_calls = word_counts.apply(chunks_needed).sum()
    extra_calls = projected_calls - total_speeches

    print(f"File: {path}")
    print(f"  Total speeches: {total_speeches:,}")
    print(f"  Speeches over {CHUNK_THRESHOLD}-word threshold: {over_threshold:,} "
          f"({over_threshold/total_speeches:.1%})")
    print(f"  Word count stats: mean={word_counts.mean():.0f}, "
          f"median={word_counts.median():.0f}, max={word_counts.max():,}")
    print(f"  Calls with NO chunking: {total_speeches:,}")
    print(f"  Calls WITH chunking:    {projected_calls:,} (+{extra_calls:,}, "
          f"{extra_calls/total_speeches:.1%} more calls)")
    return {"total_speeches": total_speeches, "over_threshold": over_threshold,
            "projected_calls": projected_calls, "extra_calls": extra_calls}


if __name__ == "__main__":
    analyze(CORPUS_FILE)