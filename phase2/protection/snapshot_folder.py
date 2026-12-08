"""
snapshot_folder.py — supplementary SHA-256 snapshot of one input folder (e.g. video_test after the
user added new test videos). Does NOT touch the original baseline manifest.
  python snapshot_folder.py create <folder> <name>     -> protection/snapshots/<name>.csv (refuses overwrite)
  python snapshot_folder.py verify <folder> <name>     -> exit 2 on any difference
"""
import csv, hashlib, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import paths as P, safe_io


def scan(folder):
    rows = []
    for dp, _, fns in os.walk(folder):
        for fn in sorted(fns):
            p = os.path.join(dp, fn); st = os.stat(p)
            h = hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()
            rows.append({"relpath": os.path.relpath(p, folder), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": h})
    return rows


def main():
    mode, folder, name = sys.argv[1], sys.argv[2], sys.argv[3]
    path = P.PROTECTION / "snapshots" / f"{name}.csv"
    cur = scan(folder)
    if mode == "create":
        if path.exists(): sys.exit("[refuse] snapshot exists")
        with safe_io.open_write(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cur[0])); w.writeheader(); w.writerows(cur)
        print(f"snapshot {name}: {len(cur)} files"); return 0
    with open(path, encoding="utf-8", newline="") as f:
        base = {r["relpath"]: r for r in csv.DictReader(f)}
    now = {r["relpath"]: r for r in cur}
    diff = {"missing": sorted(set(base) - set(now)), "added": sorted(set(now) - set(base)),
            "modified": sorted(k for k in set(base) & set(now) if base[k]["sha256"] != now[k]["sha256"])}
    ok = not any(diff.values())
    print(f"snapshot {name} verify: {'OK' if ok else 'FAIL'} {diff}")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
