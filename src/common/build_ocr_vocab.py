"""Builds src/common/data/ocr_vocab.json (lowercase word -> number of speeches containing it) from any speech tables (xlsx/csv with a 'text' column).
Usage: python src/common/build_ocr_vocab.py table1.xlsx table2.xlsx ...   (re-run on a larger sample for production)"""
import sys, re, json, collections
import pandas as pd
cnt = collections.Counter()
for f in sys.argv[1:]:
    df = pd.read_excel(f) if f.endswith("xlsx") else pd.read_csv(f)
    for t in df["text"].astype(str):
        for w in set(re.findall(r"[A-Za-z]+", t)):      # document frequency: a word glued/broken inside ONE speech stays rare
            cnt[w.lower()] += 1
json.dump(dict(cnt), open("src/common/data/ocr_vocab.json", "w"))
print(len(cnt), "words")
