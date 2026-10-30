"""
dropbox_utils.py — Dropbox access using refresh token, so
scripts can run unattended without re-authenticating every few hours.
"""

import time
import dropbox
from pathlib import Path
from common import config

_client = None

UPLOAD_CHUNK = 8 * 1024 * 1024      # files are sent in 8 MB pieces, each retried on its own
SINGLE_SHOT_MAX = 8 * 1024 * 1024   # smaller files go in one request
TRIES = 6


def get_client():
    """Returns a cached, authenticated Dropbox client."""
    global _client
    if _client is None:
        _client = dropbox.Dropbox(
            app_key=config.DROPBOX_APP_KEY,
            app_secret=config.DROPBOX_APP_SECRET,
            oauth2_refresh_token=config.DROPBOX_REFRESH_TOKEN,
            timeout=300,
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


def _retry(fn, what):
    """Run fn(); on a network error wait and try again (up to TRIES times)."""
    for attempt in range(1, TRIES + 1):
        try:
            return fn()
        except Exception as e:                              # timeouts, resets, 5xx
            if attempt == TRIES:
                raise
            wait = 5 * attempt
            print(f"  {what} failed ({type(e).__name__}); retry {attempt}/{TRIES - 1} in {wait}s")
            time.sleep(wait)


def upload_file(local_path, dropbox_path, overwrite=True):
    """Uploads one local file to Dropbox. Large files use chunked upload sessions with retries."""
    dbx = get_client()
    mode = dropbox.files.WriteMode.overwrite if overwrite else dropbox.files.WriteMode.add
    local_path = Path(local_path)
    size = local_path.stat().st_size

    if size <= SINGLE_SHOT_MAX:
        data = local_path.read_bytes()
        _retry(lambda: dbx.files_upload(data, dropbox_path, mode=mode), "upload")
    else:
        with open(local_path, "rb") as f:
            first = f.read(UPLOAD_CHUNK)
            sid = _retry(lambda: dbx.files_upload_session_start(first).session_id, "upload start")
            cursor = dropbox.files.UploadSessionCursor(session_id=sid, offset=f.tell())
            commit = dropbox.files.CommitInfo(path=dropbox_path, mode=mode)
            while size - f.tell() > UPLOAD_CHUNK:
                chunk = f.read(UPLOAD_CHUNK)
                _retry(lambda: dbx.files_upload_session_append_v2(chunk, cursor), "upload chunk")
                cursor.offset = f.tell()
            last = f.read(UPLOAD_CHUNK)
            _retry(lambda: dbx.files_upload_session_finish(last, cursor, commit), "upload finish")

    remote = dbx.files_get_metadata(dropbox_path).size
    if remote != size:
        raise RuntimeError(f"Dropbox size {remote} != local size {size} for {dropbox_path}")
    print(f"Uploaded {local_path} -> {dropbox_path} ({size / 1e6:.1f} MB, verified)")


def list_files(dropbox_folder):
    """Lists files in a Dropbox folder — useful for confirming access
    works before running a real script."""
    dbx = get_client()
    result = dbx.files_list_folder(dropbox_folder)
    names = [entry.name for entry in result.entries]
    print(f"Found {len(names)} items in {dropbox_folder}: {names}")
    return names
