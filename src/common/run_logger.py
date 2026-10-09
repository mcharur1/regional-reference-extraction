"""
run_logger.py — structured per-speech and per-run logging, timestamped and
uploaded to Dropbox.
Fields available:
- calls/chunks/tokens/references per speech
- start/end time at both run and speech level
- speech and chunk word counts
- raw tokens so cost can be recomputed later
"""

import csv
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

from . import config, batch_utils
from .dropbox_utilities import upload_file

LOG_FIELDS = [
    "run_id", "speech_id", "word_count", "num_chunks", "chunk_word_counts",
    "num_api_calls", "input_tokens", "cached_tokens", "output_tokens",
    "num_references_extracted", "start_time_utc", "end_time_utc",
    "duration_seconds", "estimated_cost_usd", "words_stripped", "skipped_reason",
]


class RunLogger:
    def __init__(self, country_key, run_type="test", run_id=None):
        self.country_key = country_key
        self.run_type = run_type
        self.run_start = datetime.now(timezone.utc)
        self.run_id = run_id or self.run_start.strftime("%Y%m%d_%H%M%S")
        self.speech_rows = []
        self.prompt_hash = None

    def set_prompt(self, prompt_text):
        """Records which exact prompt version produced this run's results"""
        self.prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:12]

    def start_speech(self, speech_id, word_count):
        """Call at the start of processing one speech. Returns a token to
        pass into end_speech()."""
        return {
            "speech_id": speech_id,
            "word_count": word_count,
            "start_time": datetime.now(timezone.utc),
        }

    def end_speech(self, speech_token, chunk_word_counts, usage_list, num_references, extra=None):
        """
        chunk_word_counts: list of word counts per chunk (single-element
        list for an unchunked speech).
        usage_list: list of usage dicts, one per API call made for this
        speech (1 for unchunked, N for chunked).
        extra: optional dict of additional LOG_FIELDS values (e.g. {"words_stripped": 42}).
        """
        end_time = datetime.now(timezone.utc)
        start_time = speech_token["start_time"]

        total_input = sum(u.get("input_tokens", 0) for u in usage_list)
        total_cached = sum(u.get("cached_tokens", 0) for u in usage_list)
        total_output = sum(u.get("output_tokens", 0) for u in usage_list)
        cost = batch_utils.compute_cost(total_input, total_cached, total_output)

        row = {
            "run_id": self.run_id,
            "speech_id": speech_token["speech_id"],
            "word_count": speech_token["word_count"],
            "num_chunks": len(chunk_word_counts),
            "chunk_word_counts": json.dumps(chunk_word_counts),
            "num_api_calls": len(usage_list),
            "input_tokens": total_input,
            "cached_tokens": total_cached,
            "output_tokens": total_output,
            "num_references_extracted": num_references,
            "start_time_utc": start_time.isoformat(),
            "end_time_utc": end_time.isoformat(),
            "duration_seconds": round((end_time - start_time).total_seconds(), 2),
            "estimated_cost_usd": round(cost, 6),
        }
        if extra:
            row.update(extra)
        self.speech_rows.append(row)
        self._flush_local_partial()
        return row

    def _flush_local_partial(self):
        """Rewrites the per-speech CSV after every speech so a crash mid-run
        leaves a valid, inspectable partial log instead of nothing at all.
        Does NOT touch Dropbox — that still only happens in finalize()."""
        local_dir = config.local_run_logs_dir(self.country_key, self.run_id)
        csv_path = local_dir / f"{self.run_id}_speech_log.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            writer.writeheader()
            writer.writerows(self.speech_rows)


    def finalize(self, upload=True):
        """Writes the run summary + per-speech CSV locally, uploads both to
        Dropbox under {country}/logs, filenames carrying the run_id so
        nothing is ever overwritten."""
        run_end = datetime.now(timezone.utc)

        summary = {
            "run_id": self.run_id,
            "run_type": self.run_type,
            "country": self.country_key,
            "prompt_hash": self.prompt_hash,
            "run_start_utc": self.run_start.isoformat(),
            "run_end_utc": run_end.isoformat(),
            "run_duration_seconds": round((run_end - self.run_start).total_seconds(), 2),
            "total_speeches": len(self.speech_rows),
            "total_chunked_speeches": sum(1 for r in self.speech_rows if r["num_chunks"] > 1),
            "total_api_calls": sum(r["num_api_calls"] for r in self.speech_rows),
            "total_input_tokens": sum(r["input_tokens"] for r in self.speech_rows),
            "total_cached_tokens": sum(r["cached_tokens"] for r in self.speech_rows),
            "total_output_tokens": sum(r["output_tokens"] for r in self.speech_rows),
            "total_references_extracted": sum(r["num_references_extracted"] for r in self.speech_rows),
            "total_estimated_cost_usd": round(sum(r["estimated_cost_usd"] for r in self.speech_rows), 4),
        }
        if summary["total_speeches"] > 0:
            summary["avg_cost_per_speech_usd"] = round(
                summary["total_estimated_cost_usd"] / summary["total_speeches"], 6)

        local_dir = config.local_run_logs_dir(self.country_key, self.run_id)
        summary_path = local_dir / f"{self.run_id}_run_summary.json"
        csv_path = local_dir / f"{self.run_id}_speech_log.csv"

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        csv_path = local_dir / f"{self.run_id}_speech_log.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            writer.writeheader()
            writer.writerows(self.speech_rows)

        print(f"\nRun log: {summary['total_speeches']} speeches, "
              f"{summary['total_api_calls']} calls, "
              f"${summary['total_estimated_cost_usd']:.4f} total "
              f"(${summary.get('avg_cost_per_speech_usd', 0):.6f}/speech)")
        print(f"Saved: {summary_path.name}, {csv_path.name}")

        if upload:
            dropbox_dir = config.dropbox_run_logs_dir(self.country_key, self.run_id)
            upload_file(summary_path, f"{dropbox_dir}/{summary_path.name}")
            upload_file(csv_path, f"{dropbox_dir}/{csv_path.name}")

        return summary