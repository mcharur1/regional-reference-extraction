"""
dropbox_utils.py — Dropbox access using a long-lived refresh token, so
scripts can run unattended without re-authenticating every few hours.
"""

import dropbox
from pathlib import Path
import config

_client = None


def get_client():
    """Returns a cached, authenticated Dropbox client."""
    global _client
    if _client is None:
        _client = dropbox.Dropbox(
            app_key=config.DROPBOX_APP_KEY,
            app_secret=config.DROPBOX_APP_SECRET,
            oauth2_refresh_token=config.DROPBOX_REFRESH_TOKEN,
        )
    return _client


def download_file(dropbox_path, local_path):
    """Downloads one file from Dropbox to a local path."""
    dbx = get_client()
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with open(local_path, "wb") as f:
        metadata, response = dbx.files_download(dropbox_path)
        f.write(response.content)
    print(f"Downloaded {dropbox_path} -> {local_path}")
    return local_path


def upload_file(local_path, dropbox_path, overwrite=True):
    """Uploads one local file to Dropbox."""
    dbx = get_client()
    mode = dropbox.files.WriteMode.overwrite if overwrite else dropbox.files.WriteMode.add
    with open(local_path, "rb") as f:
        dbx.files_upload(f.read(), dropbox_path, mode=mode)
    print(f"Uploaded {local_path} -> {dropbox_path}")


def list_files(dropbox_folder):
    """Lists files in a Dropbox folder — useful for confirming access
    works before running a real script."""
    dbx = get_client()
    result = dbx.files_list_folder(dropbox_folder)
    names = [entry.name for entry in result.entries]
    print(f"Found {len(names)} items in {dropbox_folder}: {names}")
    return names