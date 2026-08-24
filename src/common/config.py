"""
config.py — Import this module instead of calling os.getenv directly elsewhere.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv() # reads the .env file in the project root

### General
COUNTRY_KEY = "canada"
SAMPLE_KEY = 1

### OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")

### Dropbox
DROPBOX_APP_KEY = os.getenv("DROPBOX_APP_KEY")
DROPBOX_APP_SECRET = os.getenv("DROPBOX_APP_SECRET")
DROPBOX_REFRESH_TOKEN = os.getenv("DROPBOX_REFRESH_TOKEN")
DROPBOX_VALIDATION_FOLDER = os.getenv("DROPBOX_VALIDATION_FOLDER", "/gold_standard")
DROPBOX_CORPUS_FOLDER = os.getenv("DROPBOX_CORPUS_FOLDER", "/input")
DROPBOX_OUTPUT_FOLDER = os.getenv("DROPBOX_OUTPUT_FOLDER", "/output")

### Validation Paths
VALIDATION_RESULTS_FOLDER = Path(__file__).resolve().parent.parent / "validation" / "results"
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