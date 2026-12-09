"""
Builds src/common/data/che_vocab.json: lower-case word counts (words made only of letters) from the Swiss
corpus. che_preprocess.join_split_words uses it to rejoin words the transcript split with a stray space ("Bun desrat").

    python src/common/build_che_vocab.py            # from the repo root; reads data/che_full_corpus.rds
"""
import json, re, sys, collections
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
from common.rds_read import read_rds_df            # noqa: E402

N_SAMPLE = None          # None = every speech
_WORD = re.compile(r"^[^\W\d_]+$")


def main():
    df = read_rds_df(SRC.parent / "data" / "che_full_corpus.rds", usecols=["text"])
    texts = df["text"] if N_SAMPLE is None else df["text"].sample(min(N_SAMPLE, len(df)), random_state=7)
    c = collections.Counter()
    for t in texts:
        for w in str(t).split():
            w = w.strip(".,;:!?()[]\"'«»„“”‹›–—")
            if len(w) >= 2 and _WORD.match(w):
                c[w.lower()] += 1
    vocab = {w: n for w, n in c.items() if n >= 3}
    out = Path(__file__).parent / "data" / "che_vocab.json"
    out.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    print(f"{len(vocab):,} words -> {out}")


if __name__ == "__main__":
    main()
