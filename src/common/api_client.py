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
        return data.get("results", [])
    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}")
        return []