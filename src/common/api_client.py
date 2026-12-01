import os
"""
api_client.py — Shared LLM calling logic. Used by test_prompt.py, validate_gold.py
and every production script. This script guarantees prompt-calling consistency.
"""

import time
import json
from pathlib import Path
from openai import OpenAI
from . import config

client = OpenAI(api_key=config.OPENAI_API_KEY)

TEMPERATURE = 1               # GPT-5 nano only supports temperatures at or above 1
MAX_RETRIES = 3               # Maximum number of attempts for API calls before failing
RETRY_BACKOFF_SECONDS = 5     # Delay in seconds to pause between failed API attempts

def load_prompt(country_key):
    """Load prompt files from prompts/<country_key>.txt, e.g. 'Canada'."""
    path = Path(__file__).parent.parent.parent/"prompts"/f"{country_key}.txt"
    _override = os.environ.get("PROMPT_FILE")                      # test a prompt variant without touching prompts/<country>.txt
    if _override:
        path = Path(_override).expanduser()
        if not path.is_absolute():
            path = Path(__file__).parent.parent.parent/path
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found at {path}")
    return path.read_text(encoding="utf-8")

def build_batch_text(batch):
    """batch: list of (speech_id, text) tuples."""
    lines = []
    for speech_id, text in batch:
        lines.append(f"Speech ID: {speech_id}\nText: {text}\n")
    return "\n".join(lines)

def call_model(prompt_prefix, batch, max_retries=MAX_RETRIES):
    """Sends one batch to model. Returns (raw_json_text, usage_dict).
    usage_dict includes cached_tokens to confirm cache is working"""
    full_prompt = prompt_prefix + "\n\n" + build_batch_text(batch)

    for attempt in range(1,max_retries+1):
        try:
            response = client.chat.completions.create(
                model=config.OPENAI_MODEL,
                temperature=TEMPERATURE,
                messages=[{"role": "user", "content": full_prompt}],
                seed=42, # Forcing deterministic sampling
                response_format={"type": "json_object"},
            )
            finish_reason = response.choices[0].finish_reason
            print(
                f"  finish_reason: {finish_reason}, raw content length: {len(response.choices[0].message.content or '')}")

            usage = response.usage
            cached = getattr(
                getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
            ) or 0
            return response.choices[0].message.content, {
                "input_tokens": usage.prompt_tokens,
                "cached_tokens": cached,
                "output_tokens": usage.completion_tokens
            }
        except Exception as e:
            print(f"Attempt {attempt} failed: {e}")
            if attempt < max_retries:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
            else:
                raise

def parse_response(raw_text):
    """Returns the list of per-speech results, or [] on a parse failure
    (caller is responsible for deciding what to do with failed batch)."""
    try:
        data = json.loads(raw_text)
        results = data.get("results", [])
        # The model sometimes drops the outer {"results": [...]} wrapper and returns one
        # speech object directly; treat that as a single result instead of "no references".
        if not results and isinstance(data.get("references"), list):
            return [data]
        return results
    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}")
        return []

# ---------------------------------------------------------------------------
# CHUNKING — for speeches that trigger skips due to length
# ---------------------------------------------------------------------------

CHUNK_WORD_THRESHOLD = config.chunk_threshold_for(config.COUNTRY)   # per country, set in config.CHUNK_WORD_THRESHOLDS
CHUNK_OVERLAP_WORDS = 10      # words repeated at the start of the next chunk (same for every country)
CHUNK_MERGE_TAIL_WORDS = 10   # a last chunk that would add <= this many NEW words is folded into the
                              # previous chunk, so no chunk is longer than threshold + 10 words (same for every country)


def needs_chunking(word_count, max_words=None, merge_tail_words=CHUNK_MERGE_TAIL_WORDS):
    """True if a speech of this many words is split into more than one chunk."""
    max_words = CHUNK_WORD_THRESHOLD if max_words is None else max_words
    return word_count > max_words + merge_tail_words


def split_speech_into_chunks(text, max_words=None, overlap_words=CHUNK_OVERLAP_WORDS,
                             merge_tail_words=CHUNK_MERGE_TAIL_WORDS):
    """Splits long speech text into overlapping word-count chunks.
    Returns list of (chunk_text, word_offset) -- word_offset is the word
    count before this chunk in the ORIGINAL speech, used to correct
    Location values back to full-speech coordinates after extraction.

    Tail merge: if the words left after a chunk are <= merge_tail_words, the chunk
    simply runs to the end of the speech. This avoids a final chunk made almost
    entirely of overlap words (an API call that adds 1-10 new words), and caps every
    chunk at max_words + merge_tail_words."""
    max_words = CHUNK_WORD_THRESHOLD if max_words is None else max_words
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        if 0 < len(words) - end <= merge_tail_words:
            end = len(words)
        chunks.append((" ".join(words[start:end]), start))
        if end == len(words):
            break
        start = end - overlap_words
    return chunks


def correct_locations(chunk_refs, word_offset):
    """Shifts every reference's location by the chunk's word_offset, so it
    reflects position in the ORIGINAL full speech, not the chunk alone."""
    for ref in chunk_refs:
        if ref.get("location") and ref["location"] > 0:
            ref["location"] += word_offset
    return chunk_refs


def deduplicate_overlap_refs(all_refs):
    """Collapses exact (category, text, location) duplicates that can
    arise when a reference sits inside the overlap window shared by two
    adjacent chunks and gets extracted by both."""
    seen = set()
    deduped = []
    for ref in all_refs:
        key = (ref.get("category"), ref.get("extracted_text"), ref.get("location"))
        if key not in seen:
            seen.add(key)
            deduped.append(ref)
    return deduped


# ---------------------------------------------------------------------------
# UNIFIED ENTRY POINT — decides chunk-or-not, always returns one merged
# reference list per speech regardless of which path was taken
# ---------------------------------------------------------------------------

def process_speech(prompt_prefix, speech_id, text, chunk_threshold=None, verbose=True):
    """
    Runs extraction for ONE speech, transparently handling chunking for
    long speeches. Returns (refs, call_count, usage_list) -- usage_list has
    one usage dict per underlying API call made (1 for a short speech,
    N for a chunked one), so cost can still be tracked accurately per call.
    """
    chunk_threshold = CHUNK_WORD_THRESHOLD if chunk_threshold is None else chunk_threshold
    word_count = len(text.split())

    if not needs_chunking(word_count, chunk_threshold):
        raw, usage = call_model(prompt_prefix, [(speech_id, text)])
        results = parse_response(raw)
        refs = results[0].get("references", []) if results else []
        return refs, 1, [usage]

    # Long speech: chunk it, call once per chunk, merge
    if verbose:
        print(f"  Speech {speech_id}: {word_count} words > {chunk_threshold} threshold -- chunking")

    chunks = split_speech_into_chunks(text, max_words=chunk_threshold)
    all_refs, usage_list = [], []

    for i, (chunk_text, word_offset) in enumerate(chunks, 1):
        if verbose:
            print(f"    chunk {i}/{len(chunks)} (offset {word_offset} words)")
        raw, usage = call_model(prompt_prefix, [(speech_id, chunk_text)])
        usage_list.append(usage)
        results = parse_response(raw)
        chunk_refs = results[0].get("references", []) if results else []
        chunk_refs = correct_locations(chunk_refs, word_offset)
        all_refs.extend(chunk_refs)

    merged = deduplicate_overlap_refs(all_refs)

    # Renumber reference_id sequentially across the merged, deduplicated list
    for i, ref in enumerate(merged, 1):
        ref["reference_id"] = i

    return merged, len(chunks), usage_list