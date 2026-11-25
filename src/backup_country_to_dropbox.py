"""
src/backup_country_to_dropbox.py -- back up one country to Dropbox, verify it, optionally free local disk.

    python src/backup_country_to_dropbox.py --country aus --dry-run
    python src/backup_country_to_dropbox.py --country aus --validation-runs RUN1 RUN2 --extra src/common/aus_post.py
    python src/backup_country_to_dropbox.py --country aus --verify-only
    python src/backup_country_to_dropbox.py --country aus --delete-large

Destination: /<code>/backup_<date>/<same relative path as in the repo>
"""
import argparse, csv, datetime, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".DS_Store", "__pycache__"}
LARGE = ("batch_input_", "batch_output_")
LARGE_NAMES = {"final.json", "final_references.csv"}


def files_under(p):
    p = Path(p)
    if p.is_file():
        return [p] if p.name not in SKIP else []
    return sorted(f for f in p.rglob("*") if f.is_file() and not (set(f.parts) & SKIP))


def build_manifest(a):
    c = a.country
    items = []
    runs = ROOT / "src/production/runs"
    for p in sorted(runs.glob(f"{c}_*")):
        items += files_under(p)
    if a.include_pilot:
        for p in sorted(runs.glob("*pilot5k")):
            items += files_under(p)
    for p in sorted((ROOT / "temp_output").glob(f"{c}_*")):
        items += files_under(p)
    for p in sorted((ROOT / "temp_output").glob(f"{c}[0-9]*")):
        items += files_under(p)
    for r in a.validation_runs:
        items += files_under(ROOT / "src/validation/results" / c / r)
    prompt = ROOT / "prompts" / f"{c}.txt"
    if prompt.exists():
        items += files_under(prompt)
    for e in a.extra:
        items += files_under(ROOT / e)
    seen, out = set(), []
    for f in items:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True)
    ap.add_argument("--validation-runs", nargs="*", default=[])
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--include-pilot", action="store_true")
    ap.add_argument("--date", default=datetime.date.today().strftime("%Y%m%d"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--delete-large", action="store_true")
    a = ap.parse_args()

    items = build_manifest(a)
    base = f"/{a.country}/backup_{a.date}"
    dest = {f: f"{base}/{f.relative_to(ROOT).as_posix()}" for f in items}
    total = sum(f.stat().st_size for f in items)
    print(f"{len(items)} files, {total / 1e9:.2f} GB -> Dropbox {base}")
    if a.dry_run:
        by = {}
        for f in items:
            parts = f.relative_to(ROOT).parts
            k = "/".join(parts[:4]) if parts[0] == "src" else "/".join(parts[:1])
            by.setdefault(k, [0, 0])
            by[k][0] += 1
            by[k][1] += f.stat().st_size
        for k, (n, s) in sorted(by.items()):
            print(f"  {k:60s} {n:5d} files {s / 1e6:9.1f} MB")
        return

    sys.path.insert(0, str(ROOT / "src"))
    import dropbox
    from common import dropbox_utilities as du
    dbx = du.get_client()
    status = {}
    for i, f in enumerate(items, 1):
        size, d = f.stat().st_size, dest[f]
        try:
            remote = dbx.files_get_metadata(d).size
        except dropbox.exceptions.ApiError:
            remote = None
        if remote == size:
            status[f] = "ok (already there)"
            continue
        if a.verify_only:
            status[f] = "MISSING" if remote is None else f"SIZE DIFFERS ({remote} vs {size})"
            continue
        print(f"[{i}/{len(items)}] ", end="")
        try:
            du.upload_file(f, d, overwrite=True)
            status[f] = "ok (uploaded)"
        except Exception as e:
            status[f] = f"FAILED: {type(e).__name__}"
    bad = {f: s for f, s in status.items() if not s.startswith("ok")}
    manifest = ROOT / f"backup_manifest_{a.country}_{a.date}.csv"
    with open(manifest, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["local", "dropbox", "bytes", "status"])
        for f in items:
            w.writerow([f.relative_to(ROOT), dest[f], f.stat().st_size, status.get(f)])
    print(f"\nverified ok: {len(items) - len(bad)} / {len(items)}   problems: {len(bad)}   (list: {manifest.name})")
    for f, s in list(bad.items())[:30]:
        print("  ", f.relative_to(ROOT), "->", s)
    if bad:
        print("Do NOT delete anything yet. Run the same command again; it only retries what is missing.")
        sys.exit(1)
    if a.delete_large:
        runs = ROOT / "src/production/runs"
        targets = [f for f in items if f.parent.parent == runs and not f.parent.name.endswith("_final")
                   and (f.name.startswith(LARGE) or f.name in LARGE_NAMES)]
        gb = sum(f.stat().st_size for f in targets) / 1e9
        print(f"\n--delete-large will delete {len(targets)} local files ({gb:.2f} GB) that are verified in Dropbox.")
        if input("Type YES to delete: ").strip() == "YES":
            for f in targets:
                f.unlink()
            print("deleted.")
        else:
            print("nothing deleted.")
    else:
        print("All files verified in Dropbox. Nothing was deleted (use --delete-large to free the big raw files).")


if __name__ == "__main__":
    main()
