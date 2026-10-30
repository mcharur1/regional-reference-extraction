"""
archive_runs.py - zip run folders and store them in Dropbox, so the local copies can be deleted.

    python src/production/archive_runs.py --country can --runs can_w1 can_w2 can_final
    python src/production/archive_runs.py --country can --runs can_w1 --delete-local     # after upload is verified

Each run folder becomes /<code>/run_archive/<run>.zip in Dropbox. The big batch_input_*.jsonl files are NOT
included (they can be rebuilt from preprocessed.jsonl). Chunked upload, so any file size works. A folder is only
deleted (with --delete-local) after Dropbox reports the same byte size as the local zip, and only after you type yes.

WARNING: finalize_country.py needs runs/<code>_final locally to add a new wave. Only archive/delete <code>_final
when ALL waves of that country are finished.
"""
import argparse
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.dropbox_utilities import get_client  # noqa: E402

RUNS = Path(__file__).resolve().parent / "runs"
CHUNK = 100 * 1024 * 1024


def make_zip(folder, zip_path):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and not p.name.startswith("batch_input_"):
                z.write(p, p.relative_to(folder.parent))


def upload_big(local, dropbox_path):
    import dropbox
    dbx = get_client()
    size = local.stat().st_size
    with open(local, "rb") as f:
        sid = dbx.files_upload_session_start(f.read(CHUNK)).session_id
        cursor = dropbox.files.UploadSessionCursor(session_id=sid, offset=f.tell())
        commit = dropbox.files.CommitInfo(path=dropbox_path, mode=dropbox.files.WriteMode.overwrite)
        while size - f.tell() > CHUNK:
            dbx.files_upload_session_append_v2(f.read(CHUNK), cursor)
            cursor.offset = f.tell()
        dbx.files_upload_session_finish(f.read(CHUNK), cursor, commit)
    return dbx.files_get_metadata(dropbox_path).size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--delete-local", action="store_true")
    a = ap.parse_args()

    verified = []
    tmp = RUNS / "_archive_tmp"
    tmp.mkdir(exist_ok=True)
    for run in a.runs:
        folder = RUNS / run
        if not folder.is_dir():
            print(f"{run}: folder not found, skipped")
            continue
        z = tmp / f"{run}.zip"
        make_zip(folder, z)
        dest = f"/{a.country}/run_archive/{run}.zip"
        print(f"{run}: zip {z.stat().st_size / 1e6:.0f} MB -> {dest} ...")
        remote = upload_big(z, dest)
        ok = remote == z.stat().st_size
        print(f"{run}: Dropbox size {remote} vs local {z.stat().st_size} -> {'OK' if ok else 'MISMATCH'}")
        z.unlink()
        if ok:
            verified.append(folder)
    shutil.rmtree(tmp, ignore_errors=True)

    if a.delete_local and verified:
        print("\nVerified in Dropbox, will delete these local folders:")
        for v in verified:
            print("  ", v)
        if input("Type yes to delete: ").strip().lower() == "yes":
            for v in verified:
                shutil.rmtree(v)
                print("deleted", v)
        else:
            print("nothing deleted")


if __name__ == "__main__":
    main()
