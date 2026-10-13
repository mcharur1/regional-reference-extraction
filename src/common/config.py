"""
config.py — Import this module instead of calling os.getenv directly elsewhere.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv() # reads the .env file in the project root

### Run ID (for reviewing logs)
RUN_ID_KEY = "20260910_132638" # UPDATE THIS MANUALLY FOR REVIEWING SPECIFIC RUN

### Country
COUNTRY = "can" # OPTIONS: aus | can | che | esp | mex | por | tur | usa

### Chunking: speeches longer than this many words are split into overlapping chunks, one API call per chunk.
# Set per country (tested on that country's long speeches). A country that is not listed uses the default.
# The tail merge and overlap (see api_client.py) are fixed and identical for every country.
DEFAULT_CHUNK_WORD_THRESHOLD = 500
CHUNK_WORD_THRESHOLDS = {
    "aus": 500,
    "can": 500,
    "che": 500,
    "esp": 500,
    "mex": 300,   # Oct 2026 chunk-size test on long speeches: 300 words gave higher recall than 500
    "por": 500,
    "tur": 500,
    "usa": 500,
}

def chunk_threshold_for(country):
    """Chunk size (words) for a country key such as 'mex'; unknown keys fall back to the default."""
    return CHUNK_WORD_THRESHOLDS.get(str(country).lower(), DEFAULT_CHUNK_WORD_THRESHOLD)

### OpenAI
api_key_var = f"{COUNTRY.upper()}_API_KEY"
OPENAI_API_KEY = os.getenv(api_key_var)
OPENAI_MODEL = os.getenv("OPENAI_MODEL")

### Dropbox Config
DROPBOX_APP_KEY = os.getenv("DROPBOX_APP_KEY")
DROPBOX_APP_SECRET = os.getenv("DROPBOX_APP_SECRET")
DROPBOX_REFRESH_TOKEN = os.getenv("DROPBOX_REFRESH_TOKEN")

### Dropbox Paths
DROPBOX_COUNTRY_FOLDER = f"/{COUNTRY}"
DROPBOX_LOGS_FOLDER = f"/{COUNTRY}/logs"
DROPBOX_TEMP_OUTPUT_FOLDER = f"/{COUNTRY}/temp_output"
DROPBOX_BATCH_INPUT_FOLDER = f"/{COUNTRY}/batch_input"
DROPBOX_BATCH_OUTPUT_FOLDER = f"/{COUNTRY}/batch_output"

### Validation Paths
VALIDATION_RESULTS_FOLDER = Path(__file__).resolve().parent.parent / "validation" / "results" / COUNTRY
VALIDATION_RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

### Temporary Paths
LOCAL_TEMP_FOLDER = Path(os.getenv("LOCAL_TEMP_FOLDER", "./temp_output"))
LOCAL_TEMP_FOLDER.mkdir(exist_ok=True)

def check_config():
    """ Call this at the start of script to fail with clear error message
    if any required configuration is missing."""
    missing = []
    for name in ["OPENAI_API_KEY", "DROPBOX_APP_KEY", "DROPBOX_APP_SECRET", "DROPBOX_REFRESH_TOKEN"]:
        if not globals().get(name):
            missing.append(name)
    if missing:
        raise EnvironmentError(
            f"Missing required .env values: {', '.join(missing)}. "
            f"Copy .env.exampole to .env and fill the values in"
        )

def timestamped_dropbox_path(base_folder, country_key, filename):
    """Every non-overwriting upload should go through this, so the
    country-subfolder + never-overwrite rule is enforced in ONE place,
    not re-implemented per script."""
    from datetime import datetime, timezone
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    stem, ext = filename.rsplit(".", 1) if "." in filename else (filename, "")
    ts_filename = f"{run_id}_{filename}"
    return f"{base_folder}/{country_key}/{ts_filename}"

def local_run_dir(country_key, run_id):
    """src/validation/results/{country}/{run_id}/"""
    base = Path(__file__).resolve().parent.parent  # common/ -> src/
    d = base / "validation" / "results" / country_key / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d

def local_run_logs_dir(country_key, run_id):
    d = local_run_dir(country_key, run_id) / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d

def dropbox_run_dir(country_key, run_id):
    return f"/{country_key}/temp_output/{run_id}"

def dropbox_run_logs_dir(country_key, run_id):
    return f"{dropbox_run_dir(country_key, run_id)}/logs"

def dropbox_country_root(country_key):
    """Where the LIVE/master gold Excel lives -- separate from any
    per-run snapshot, which is a frozen copy taken at run start."""
    return f"/{country_key}"