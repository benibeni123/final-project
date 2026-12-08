"""
a1_structure_labels.py — Stage 1 audit of the ORIGINAL training dataset (read-only).

  * tag_image_final folder structure, which file training actually loaded per filename
    (exact replica of hybrid_cv_training.build_image_map: os.walk + setdefault)
  * label verification: dataset_folds vs matched_images vs tags_resized folder vs
    tag_image_final folder vs filename prefix
  * exact duplicates (SHA-256 from the baseline manifest), incl. cross-video / cross-fold
  * image resolution + EXIF orientation of every used image
  * per-fold / per-video tables, pose coverage
Outputs -> results/audit/a1_*
"""
import csv, os, sys, collections
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from PIL import Image
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "audit"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def build_image_map(root):                     # verbatim logic, hybrid_cv_training.py:99
    mp = {}
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                mp.setdefault(f, os.path.join(dp, f))
    return mp


def folder_info(path, root):
    rel = os.path.relpath(os.path.dirname(path), root)
    leaf = os.path.basename(rel)                 # e.g. bench_wrong
    ex, lab = leaf.split("_") if "_" in leaf else (None, None)
    return rel, ex, {"correct": 1, "wrong": 0}.get(lab)


def prefix_info(fn):
    vid = fn.split("_frame_")[0]
    pre = vid.split("_")[0]
    return vid, {"b": ("bench", 1), "s": ("squat", 1),
                 "wb": ("bench", 0), "ws": ("squat", 0)}.get(pre, (None, None))


def main():
    folds = pd.read_csv(P.FOLDS_CSV)
    mi = pd.read_csv(P.MATCHED_IMAGES_CSV, encoding="utf-8-sig")
    sq = pd.read_csv(P.SQUAT_CSV, encoding="utf-8-sig", usecols=["filename"])
    bn = pd.read_csv(P.BENCH_CSV, encoding="utf-8-sig", usecols=["filename"])
    with open(P.BASELINE_MANIFEST, encoding="utf-8", newline="") as f:
        sha = {r["relpath"]: r["sha256"] for r in csv.DictReader(f)}

    # ---------- all image files in tag_image_final / tags_resized ----------
    tif_all = collections.defaultdict(list)       # filename -> [paths]
    for dp, _, fns in os.walk(P.TAG_IMAGE_FINAL):
        for fn in fns:
            if fn.lower().endswith(IMG_EXT):
                tif_all[fn].append(os.path.join(dp, fn))
    tr_all = collections.defaultdict(list)
    for dp, _, fns in os.walk(P.TAGS_RESIZED):
        for fn in fns:
            if fn.lower().endswith(IMG_EXT):
                tr_all[fn].append(os.path.join(dp, fn))
    image_map = build_image_map(str(P.TAG_IMAGE_FINAL))

    # ---------- per-row label verification ----------
    mi_idx = mi.drop_duplicates("filename").set_index("filename")
    rows = []
    for r in folds.itertuples(index=False):
        used = image_map.get(r.filename)
        u_rel, u_ex, u_lab = folder_info(used, P.TAG_IMAGE_FINAL) if used else (None, None, None)
        other = [folder_info(p, P.TAG_IMAGE_FINAL) for p in tif_all.get(r.filename, []) if p != used]
        tr = tr_all.get(r.filename, [])
        t_rel, t_ex, t_lab = folder_info(tr[0], P.TAGS_RESIZED) if tr else (None, None, None)
        vid, (p_ex, p_lab) = prefix_info(r.filename)
        shas = {sha.get(os.path.relpath(p, P.FINAL)) for p in tif_all.get(r.filename, [])}
        m = mi_idx.loc[r.filename] if r.filename in mi_idx.index else None
        rows.append(dict(
            filename=r.filename, video=r.video, fold=r.fold, exercise=r.exercise, label=r.label,
            camera_angle=r.camera_angle,
            used_path=os.path.relpath(used, P.FINAL) if used else None, used_folder=u_rel,
            used_folder_label=u_lab, used_folder_exercise=u_ex,
            n_copies_tif=len(tif_all.get(r.filename, [])), copies_identical=len(shas) <= 1,
            other_folder_labels=";".join(str(o[2]) for o in other),
            resized_folder=t_rel, resized_folder_label=t_lab, n_copies_resized=len(tr),
            mi_label=None if m is None else int(m["label"]),
            mi_exercise=None if m is None else m["exercise"],
            mi_angle=None if m is None else m["camera_angle"],
            prefix_video=vid, prefix_exercise=p_ex, prefix_label=p_lab,
            video_matches_prefix=(vid == r.video),
            pose_present=(r.filename in set(sq.filename)) if r.exercise == "squat"
                         else (r.filename in set(bn.filename)),
            sha256=next(iter(shas)) if len(shas) == 1 else None))
    df = pd.DataFrame(rows)

    # ---------- image resolution + EXIF orientation of the file training loaded ----------
    wh, exif_or = [], []
    for p in df.used_path:
        if p is None:
            wh.append((None, None)); exif_or.append(None); continue
        with Image.open(P.FINAL / p) as im:
            wh.append(im.size)
            try:
                exif_or.append(im.getexif().get(0x0112))
            except Exception:
                exif_or.append(None)
    df["width"], df["height"] = zip(*wh)
    df["exif_orientation"] = exif_or
    safe_io.write_csv(df, OUT / "a1_frames.csv")

    chk = {
        "folds_rows": len(folds), "folds_unique_filenames": folds.filename.nunique(),
        "duplicate_rows": folds[folds.filename.duplicated(keep=False)].to_dict("records"),
        "missing_image_in_tag_image_final": int(df.used_path.isna().sum()),
        "label_vs_matched_images_mismatch": int((df.label != df.mi_label).sum()),
        "exercise_vs_matched_images_mismatch": int((df.exercise != df.mi_exercise).sum()),
        "angle_vs_matched_images_mismatch": int((df.camera_angle != df.mi_angle).sum()),
        "label_vs_tags_resized_folder_mismatch": int((df.label != df.resized_folder_label).sum()),
        "label_vs_used_tif_folder_mismatch": int((df.label != df.used_folder_label).sum()),
        "exercise_vs_used_tif_folder_mismatch": int((df.exercise != df.used_folder_exercise).sum()),
        "used_from_outliers_folder": int(df.used_folder.fillna("").str.startswith("outliers").sum()),
        "frames_with_multiple_tif_copies": int((df.n_copies_tif > 1).sum()),
        "multiple_copies_not_identical": int((~df.copies_identical).sum()),
        "copies_in_folder_with_other_label": int(df.apply(
            lambda r: any(x not in ("", str(r.label)) for x in r.other_folder_labels.split(";")), axis=1).sum()),
        "label_vs_prefix_mismatch": int((df.label != df.prefix_label).sum()),
        "label_vs_prefix_mismatch_by_prefix": df[df.label != df.prefix_label]
            .groupby(df.prefix_video.str.split("_").str[0]).size().to_dict(),
        "video_col_vs_filename_prefix_mismatch": int((~df.video_matches_prefix).sum()),
        "exif_orientation_values": df.exif_orientation.value_counts(dropna=False).astype(int)
            .rename(index=str).to_dict(),
        "resolutions_top": {f"{w}x{h}": int(n) for (w, h), n in df.groupby(["width", "height"])
                            .size().sort_values(ascending=False).head(15).items()},
    }

    # ---------- exact duplicates across different filenames (content leakage) ----------
    sha_groups = df.dropna(subset=["sha256"]).groupby("sha256")
    dup = []
    for h, g in sha_groups:
        if g.filename.nunique() > 1:
            dup.append(dict(sha256=h[:16], n=len(g), filenames=";".join(g.filename),
                            videos=";".join(sorted(set(g.video))), folds=";".join(map(str, sorted(set(g.fold)))),
                            labels=";".join(map(str, sorted(set(g.label))))))
    dup = pd.DataFrame(dup)
    safe_io.write_csv(dup, OUT / "a1_exact_duplicates_used_frames.csv")
    chk["exact_dup_groups_across_filenames"] = len(dup)
    if len(dup):
        chk["exact_dup_groups_cross_video"] = int((dup.videos.str.contains(";")).sum())
        chk["exact_dup_groups_cross_fold"] = int((dup.folds.str.contains(";")).sum())
        chk["exact_dup_groups_conflicting_label"] = int((dup.labels.str.contains(";")).sum())

    # ---------- images present in tag_image_final but NOT used by training ----------
    used = set(df.filename)
    unused = [(fn, folder_info(ps[0], P.TAG_IMAGE_FINAL)[0], fn in tr_all)
              for fn, ps in tif_all.items() if fn not in used]
    un = pd.DataFrame(unused, columns=["filename", "folder", "in_tags_resized"])
    un["video"] = un.filename.str.split("_frame_").str[0]
    safe_io.write_csv(un, OUT / "a1_tif_unused_frames.csv")
    chk["tif_unique_filenames"] = len(tif_all)
    chk["tif_total_files"] = sum(len(v) for v in tif_all.values())
    chk["tif_unused_unique_filenames"] = len(un)
    chk["tif_unused_by_folder"] = un.folder.value_counts().astype(int).to_dict()
    chk["tif_unused_in_tags_resized"] = int(un.in_tags_resized.sum())
    chk["tif_unused_top_videos"] = un.video.value_counts().head(25).astype(int).to_dict()
    chk["tags_resized_unique_filenames"] = len(tr_all)
    chk["tags_resized_not_in_folds"] = len(set(tr_all) - used)
    chk["tags_resized_multi_folder"] = sum(len(v) > 1 for v in tr_all.values())

    # ---------- per-fold and per-video tables ----------
    pf = df.groupby("fold").agg(frames=("filename", "size"), videos=("video", "nunique"),
                                squat=("exercise", lambda s: (s == "squat").sum()),
                                bench=("exercise", lambda s: (s == "bench").sum()),
                                correct=("label", "sum"), pose_present=("pose_present", "mean"))
    pf["wrong"] = pf.frames - pf.correct
    for ex in ("squat", "bench"):
        for lab, nm in ((0, "wrong"), (1, "correct")):
            pf[f"{ex}_{nm}"] = df[(df.exercise == ex) & (df.label == lab)].groupby("fold").size()
    safe_io.write_csv(pf.reset_index(), OUT / "a1_per_fold.csv")
    pv = df.groupby("video").agg(exercise=("exercise", "first"), fold=("fold", "first"),
                                 n_folds=("fold", "nunique"), frames=("filename", "size"),
                                 frac_correct=("label", "mean"),
                                 angles=("camera_angle", lambda s: ";".join(sorted(set(s)))),
                                 pose_present=("pose_present", "mean"),
                                 res=("width", lambda s: ";".join(sorted({f"{w}x{h}" for w, h in
                                      zip(df.loc[s.index, "width"], df.loc[s.index, "height"])}))))
    safe_io.write_csv(pv.reset_index(), OUT / "a1_per_video.csv")
    chk["videos"] = int(len(pv)); chk["videos_spanning_multiple_folds"] = int((pv.n_folds > 1).sum())
    chk["videos_mixed_label"] = int(((pv.frac_correct > 0) & (pv.frac_correct < 1)).sum())
    chk["pose_coverage"] = {f"{e}_{l}": round(float(v), 4) for (e, l), v in
                            df.groupby(["exercise", "label"]).pose_present.mean().items()}
    safe_io.write_json(OUT / "a1_summary.json", chk)
    for k, v in chk.items():
        if k != "duplicate_rows":
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
