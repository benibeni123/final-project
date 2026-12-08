"""
a10_source_groups.py — consolidate a3 into SOURCE GROUPS of training videos and quantify how
much of each CV test fold shares a source with that fold's train/val pool.

Link two videos if (a) >= 3 byte-identical frames, or (b) >= 30% of the smaller video's frames
have a near-duplicate (256-bit dHash <= 12) in the other video. Visual check: a4_pairs/*.jpg.
Also breaks down the label mismatches found in a1 (tag_image_final folder vs CSV).
Outputs -> data/ours_video_source_groups.csv, results/audit/a10_*
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "audit"


def main():
    fr = pd.read_csv(OUT / "a1_frames.csv", encoding="utf-8-sig").drop_duplicates("filename")
    vp = pd.read_csv(OUT / "a3_ours_video_pairs.csv", encoding="utf-8-sig")
    links = vp[(vp["a_frames_d<=0"] >= 3) | (vp["frac_smaller_d<=12"] >= 0.30)]
    parent = {v: v for v in fr.video.unique()}
    def find(v):
        while parent[v] != v: parent[v] = parent[parent[v]]; v = parent[v]
        return v
    for r in links.itertuples():
        parent[find(r.video_a)] = find(r.video_b)
    fr["source_group"] = fr.video.map(lambda v: find(v))
    sizes = fr.groupby("source_group").video.nunique()
    fr["source_group"] = fr.source_group.where(fr.source_group.map(sizes) > 1, "")
    vg = fr.groupby("video").agg(source_group=("source_group", "first"), fold=("fold", "first"),
                                 exercise=("exercise", "first"), frames=("filename", "size"),
                                 frac_correct=("label", "mean")).reset_index()
    names = {g: f"SG{i+1:02d}" for i, g in enumerate(sorted(x for x in vg.source_group.unique() if x))}
    vg["source_group"] = vg.source_group.map(names).fillna("")
    safe_io.write_csv(vg, P.P2_DATA / "ours_video_source_groups.csv")
    grp = (vg[vg.source_group != ""].groupby("source_group")
           .agg(videos=("video", lambda s: ";".join(s)), folds=("fold", lambda s: ";".join(map(str, sorted(set(s))))),
                exercise=("exercise", "first"), frames=("frames", "sum"),
                frac_correct=("frac_correct", "mean")).reset_index())
    grp["cross_fold"] = grp.folds.str.contains(";")
    safe_io.write_csv(grp, OUT / "a10_source_groups.csv")

    # test frames whose source group also has a video in another fold (= in this fold's train/val)
    fr = fr.merge(vg[["video", "source_group"]].rename(columns={"source_group": "sg"}), on="video")
    sg_folds = fr[fr.sg != ""].groupby("sg").fold.apply(set).to_dict()
    fr["shared_source_other_fold"] = fr.apply(lambda r: r.sg != "" and len(sg_folds[r.sg] - {r.fold}) > 0, axis=1)
    rows = []
    for k, g in fr.groupby("fold"):
        s = g[g.shared_source_other_fold]
        row = dict(fold=k, test_frames=len(g), exposed_frames=len(s), pct=round(100 * len(s) / len(g), 1))
        for ex in ("squat", "bench"):
            for lab, nm in ((0, "wrong"), (1, "correct")):
                tot = ((g.exercise == ex) & (g.label == lab)).sum()
                e = ((s.exercise == ex) & (s.label == lab)).sum()
                row[f"{ex}_{nm}"] = f"{e}/{tot}"
        rows.append(row)
    lk = pd.DataFrame(rows)
    safe_io.write_csv(lk, OUT / "a10_fold_exposure.csv")

    # label mismatch breakdown (a1): CSV label vs tag_image_final folder of the loaded file
    mm = fr[fr.label != fr.used_folder_label]
    mmv = mm.groupby(["video", "used_folder"]).agg(frames=("filename", "size"),
                                                   csv_label=("label", "first")).reset_index()
    safe_io.write_csv(mmv, OUT / "a10_label_vs_tif_folder_by_video.csv")
    rz = fr[fr.label != fr.resized_folder_label][["filename", "video", "label", "resized_folder", "used_folder"]]
    safe_io.write_csv(rz, OUT / "a10_label_vs_tags_resized_folder.csv")

    print(grp.to_string()); print(lk.to_string())
    print("label vs tif folder:", len(mm), "frames in", mm.video.nunique(), "videos")
    print(mmv.sort_values("frames", ascending=False).head(15).to_string())
    print(rz.to_string())


if __name__ == "__main__":
    main()
