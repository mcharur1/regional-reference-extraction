"""
config.py — Import this module instead of calling os.getenv directly elsewhere.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv() # reads the .env file in the project root

### Country
COUNTRY = "can" # OPTIONS: aus | can | che | esp | mex | por | tur | usa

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