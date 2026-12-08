"""
verify_integrity.py — SHA-256 baseline + verification for everything Phase 2 must not touch.

Protected tree : C:\\final_project\\** except venv\\, .claude\\, .vscode\\, project_organized\\phase2\\, __pycache__\\
                 (checkpoints, CSVs, cv_summary JSONs, scripts, images, ZIPs, docs, _archive).
Kaggle dataset : snapshot only (OneDrive, Ben may add images) -> differences are WARN, not FAIL.

Usage (run with the project venv):
    python verify_integrity.py --create-baseline          # once; refuses to overwrite
    python verify_integrity.py --verify --label stage1-start [--quick]
Exit code: 0 = identical, 2 = protected tree deviated (STOP WORK), 1 = usage/other error.
"""
import argparse, csv, datetime as dt, hashlib, io, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import paths as P            # noqa: E402
from common import safe_io               # noqa: E402

LOG        = P.PROTECTION / "integrity_log.txt"
REPORT_DIR = P.PROTECTION / "reports"
BASE_HASH  = P.PROTECTION / "baseline_manifest.sha256"

# 16-hex SHA-256 prefixes recorded in SESSION_HANDOFF.md on 2026-10-27 (independent cross-check)
HANDOFF_PREFIXES = {
    r"project_organized\models\hybrid\best_hybrid_fold0.pth": "AC025DD3F744AC0C",
    r"project_organized\models\hybrid\best_hybrid_fold1.pth": "34509635453F62B1",
    r"project_organized\models\hybrid\best_hybrid_fold2.pth": "2742385F6BBBB168",
    r"project_organized\models\hybrid\best_hybrid_fold3.pth": "FF79E6FDCF95AA20",
    r"project_organized\models\hybrid\best_hybrid_fold4.pth": "CA4D390965110EC1",
    r"project_organized\models\frozen\best_frozen_fold0.pth": "9C4CDF9C365F9887",
    r"project_organized\models\frozen\best_frozen_fold1.pth": "11FEEAD87AC11521",
    r"project_organized\models\frozen\best_frozen_fold2.pth": "CFDCF038C7ABFD07",
    r"project_organized\models\frozen\best_frozen_fold3.pth": "678DE7FB92BB50ED",
    r"project_organized\models\frozen\best_frozen_fold4.pth": "244F66ADC688C262",
    r"project_organized\models\pose_only\best_pose_fold0.pth": "98BC065401C3BA1C",
    r"project_organized\models\pose_only\best_pose_fold1.pth": "8126ABE81787B704",
    r"project_organized\models\pose_only\best_pose_fold2.pth": "19E6ABD8073E899C",
    r"project_organized\models\pose_only\best_pose_fold3.pth": "7BD461A3AD4B9849",
    r"project_organized\models\pose_only\best_pose_fold4.pth": "74BD195C9F32F32C",
    r"project_organized\models\hybrid\cv_summary_hybrid.json": "32E8531120",
    r"project_organized\models\pose_only\cv_summary_pose.json": "E6A1FF0E3C",
    r"project_organized\models\frozen\cv_summary_frozen.json": "69A102DA18",
    r"project_organized\data\dataset_folds.csv": "7916F895A914",
    r"project_organized\data\squat_features.csv": "B0D0DC95BF34",
    r"project_organized\data\bench_features.csv": "F099B7A85BC8",
    r"project_organized\data\matched_images.csv": "0BD92BCE36FC",
}
FIELDS = ["relpath", "size", "mtime_ns", "sha256"]


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest().upper()


def walk_protected():
    excl = {os.path.normcase(e) for e in P.PROTECT_EXCLUDE_DIRS}
    out = []
    for dp, dns, fns in os.walk(P.PROTECT_ROOT):
        dns[:] = [d for d in dns
                  if os.path.normcase(os.path.join(dp, d)) not in excl
                  and d not in P.PROTECT_EXCLUDE_DIRNAMES]
        for fn in fns:
            out.append(os.path.join(dp, fn))
    return out


QUICK_STAT_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".zip", ".mp4", ".avi", ".mov"}


def scan(files, root, quick=False, base=None):
    """quick=True: bulk media (images/zip/video) are compared by size+mtime against `base`
    instead of re-hashed; everything else (checkpoints, CSV, JSON, code, docs) is fully hashed."""
    def one(fp):
        st = os.stat(fp)
        rel = os.path.relpath(fp, root)
        b = base.get(rel) if base else None
        if (quick and b is not None and os.path.splitext(fp)[1].lower() in QUICK_STAT_EXT
                and int(b["size"]) == st.st_size and int(b["mtime_ns"]) == st.st_mtime_ns):
            return {"relpath": rel, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                    "sha256": b["sha256"]}
        try:
            h = sha256_file(fp)
        except OSError as e:
            h = f"ERROR:{e.__class__.__name__}"
        return {"relpath": os.path.relpath(fp, root), "size": st.st_size,
                "mtime_ns": st.st_mtime_ns, "sha256": h}
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(one, files))
    rows.sort(key=lambda r: r["relpath"])
    return rows


def write_manifest(path, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader(); w.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    safe_io.write_bytes(path, data)
    return hashlib.sha256(data).hexdigest().upper()


def read_manifest(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["relpath"]: r for r in csv.DictReader(f)}


def compare(base, cur_rows):
    cur = {r["relpath"]: r for r in cur_rows}
    missing  = sorted(set(base) - set(cur))
    added    = sorted(set(cur) - set(base))
    modified, mtime_only = [], []
    for k in sorted(set(base) & set(cur)):
        b, c = base[k], cur[k]
        if b["sha256"] != c["sha256"] or int(b["size"]) != int(c["size"]):
            modified.append(k)
        elif int(b["mtime_ns"]) != int(c["mtime_ns"]):
            mtime_only.append(k)
    return dict(missing=missing, added=added, modified=modified, mtime_only=mtime_only)


def log_line(text):
    with safe_io.open_write(LOG, "a") as f:
        f.write(text + "\n")
    print(text)


def kaggle_files():
    out = []
    for dp, _, fns in os.walk(P.KAGGLE_DATASET):
        out += [os.path.join(dp, f) for f in fns]
    return out


def create_baseline():
    if P.BASELINE_MANIFEST.exists():
        sys.exit("[refuse] baseline already exists — never overwritten. Use --verify.")
    t0 = time.time()
    rows = scan(walk_protected(), P.PROTECT_ROOT)
    errs = [r for r in rows if r["sha256"].startswith("ERROR")]
    digest = write_manifest(P.BASELINE_MANIFEST, rows)
    safe_io.write_text(BASE_HASH, f"{digest}  baseline_manifest.csv\n")
    # cross-check against the hashes recorded in SESSION_HANDOFF.md (2026-10-27)
    by = {r["relpath"]: r["sha256"] for r in rows}
    xc = {k: ("OK" if by.get(k, "").startswith(v) else f"MISMATCH (now {by.get(k, 'MISSING')[:16]})")
          for k, v in HANDOFF_PREFIXES.items()}
    krows = scan(kaggle_files(), P.KAGGLE_DATASET)
    kdigest = write_manifest(P.KAGGLE_SNAPSHOT, krows)
    meta = {"created": dt.datetime.now().isoformat(timespec="seconds"),
            "protect_root": str(P.PROTECT_ROOT),
            "excluded_dirs": sorted(P.PROTECT_EXCLUDE_DIRS),
            "excluded_dirnames": sorted(P.PROTECT_EXCLUDE_DIRNAMES),
            "n_files": len(rows), "total_bytes": sum(r["size"] for r in rows),
            "hash_errors": [r["relpath"] for r in errs],
            "manifest_sha256": digest, "handoff_crosscheck": xc,
            "kaggle_snapshot": {"root": str(P.KAGGLE_DATASET), "n_files": len(krows),
                                "manifest_sha256": kdigest},
            "elapsed_s": round(time.time() - t0, 1)}
    safe_io.write_json(P.PROTECTION / "baseline_meta.json", meta)
    bad = [k for k, v in xc.items() if v != "OK"]
    status = "OK" if not bad and not errs else "FAIL"
    log_line(f"{meta['created']} | create-baseline | {status} | files={len(rows)} "
             f"bytes={meta['total_bytes']} errors={len(errs)} handoff_mismatch={len(bad)} "
             f"kaggle_files={len(krows)} | {meta['elapsed_s']}s")
    for k in bad:
        log_line(f"    handoff mismatch: {k}: {xc[k]}")
    return 0 if status == "OK" else 2


def verify(label, quick=False):
    if not P.BASELINE_MANIFEST.exists():
        sys.exit("[error] no baseline. Run --create-baseline first.")
    t0 = time.time()
    raw = P.BASELINE_MANIFEST.read_bytes()
    expect = BASE_HASH.read_text(encoding="utf-8").split()[0]
    if hashlib.sha256(raw).hexdigest().upper() != expect:
        log_line(f"{dt.datetime.now().isoformat(timespec='seconds')} | verify:{label} | FAIL | "
                 f"baseline manifest itself was altered")
        return 2
    base = read_manifest(P.BASELINE_MANIFEST)
    kbase = read_manifest(P.KAGGLE_SNAPSHOT)
    diff = compare(base, scan(walk_protected(), P.PROTECT_ROOT, quick, base))
    kdiff = compare(kbase, scan(kaggle_files(), P.KAGGLE_DATASET, quick, kbase))
    label = f"{label}{'-quick' if quick else '-full'}"
    fail = bool(diff["missing"] or diff["added"] or diff["modified"])
    kwarn = bool(kdiff["missing"] or kdiff["added"] or kdiff["modified"])
    now = dt.datetime.now()
    rep = {"time": now.isoformat(timespec="seconds"), "label": label,
           "status": "FAIL" if fail else "OK", "protected": diff,
           "kaggle_status": "CHANGED" if kwarn else "UNCHANGED", "kaggle": kdiff,
           "elapsed_s": round(time.time() - t0, 1)}
    safe_io.write_json(REPORT_DIR / f"{now:%Y%m%d_%H%M%S}_{label}.json", rep)
    log_line(f"{rep['time']} | verify:{label} | {rep['status']} | files={len(base)} "
             f"missing={len(diff['missing'])} added={len(diff['added'])} "
             f"modified={len(diff['modified'])} mtime_only={len(diff['mtime_only'])} | "
             f"kaggle={rep['kaggle_status']} (+{len(kdiff['added'])} -{len(kdiff['missing'])} "
             f"~{len(kdiff['modified'])}) | {rep['elapsed_s']}s")
    for kind in ("missing", "added", "modified"):
        for k in diff[kind][:20]:
            log_line(f"    {kind}: {k}")
    return 2 if fail else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--create-baseline", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--label", default="manual")
    ap.add_argument("--quick", action="store_true",
                    help="size+mtime for images/zip/video, full SHA-256 for everything else")
    a = ap.parse_args()
    sys.exit(create_baseline() if a.create_baseline else verify(a.label, a.quick))
