"""TEST-ONLY wrapper: run batch_validate with a different chunk size, without touching main code.

Usage:  python src/validation/chunk_test.py <WORDS> [--merge-tail N] build --local-gold temp_output/mex_chunktest_long.xlsx
        python src/validation/chunk_test.py <WORDS> submit|status|collect <RUN_ID> [--no-upload]
(submit/status/collect do not depend on the threshold; it is only used at build time.)
Delete this file to go back; nothing else was changed.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_validate as bv
from common import api_client

words = int(sys.argv[1])
merge = 0
rest = sys.argv[2:]
if rest and rest[0] == "--merge-tail":            # optional: fold a tail of <= N new words into the previous chunk
    merge = int(rest[1]); rest = rest[2:]
sys.argv = [sys.argv[0]] + rest
api_client.CHUNK_WORD_THRESHOLD = words           # read at call time by batch_validate.cmd_build

if merge:
    _ov = api_client.CHUNK_OVERLAP_WORDS
    def _split_merge(text, max_words=words, overlap_words=_ov):
        w = text.split(); chunks = []; start = 0
        while start < len(w):
            end = min(start + max_words, len(w))
            if 0 < len(w) - end <= merge:          # tail of <= merge new words: absorb it (longest chunk = max_words + merge)
                end = len(w)
            chunks.append((" ".join(w[start:end]), start))
            if end == len(w):
                break
            start = end - overlap_words
        return chunks
    api_client.split_speech_into_chunks = _split_merge

_orig = bv.tp.new_run_id
_box = {}
def _new():
    _box["rid"] = _orig()
    return _box["rid"]
bv.tp.new_run_id = _new

bv.main()
if "rid" in _box:
    (bv.run_dir(_box["rid"]) / f"CHUNK_TEST_{words}_words.txt").write_text(f"chunk threshold = {words} words, merge_tail = {merge} (overlap unchanged)\n")
    print(f"[chunk_test] threshold {words} words recorded in the run folder")
