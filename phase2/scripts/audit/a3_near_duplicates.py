"""
a3_near_duplicates.py — exact (SHA-256) and near (256-bit dHash) duplicate analysis.

  1. ours: cross-video duplicates -> video-pair table, per-fold train/test leakage
  3. kaggle: cross-ID / cross-class duplicates, g* images, kaggle<->ours overlap
Thresholds are reported at several levels; nothing is excluded here.
Outputs -> results/audit/a3_*
"""
import sys, re
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "audit"
THR = [0, 6, 12, 20]          # Hamming distance on 256 bits


def as_u64(packed):           # (N,32) uint8 -> (N,4) uint64
    return np.ascontiguousarray(packed).view(np.uint64)


def hamming_block(a, b):      # a:(n,4) b:(m,4) -> (n,m)
    return np.bitwise_count(a[:, None, :] ^ b[None, :, :]).sum(-1, dtype=np.int32)


def nn_other_group(H, groups, Hq=None, gq=None, chunk=256):
    """For each query row: min distance to a row of a DIFFERENT group, and that group."""
    Hq = H if Hq is None else Hq
    gq = groups if gq is None else gq
    gcodes, ginv = np.unique(np.concatenate([groups, gq]), return_inverse=True)
    g_ref, g_q = ginv[:len(groups)], ginv[len(groups):]
    best = np.full(len(Hq), 999, np.int32); arg = np.full(len(Hq), -1)
    for s in range(0, len(Hq), chunk):
        d = hamming_block(Hq[s:s + chunk], H)
        d[g_q[s:s + chunk, None] == g_ref[None, :]] = 999
        a = d.argmin(1); best[s:s + chunk] = d[np.arange(len(a)), a]; arg[s:s + chunk] = a
    return best, arg


def pairs_within(H, idx_groups, thr, chunk=256):
    """All (i,j) i<j with distance<=thr whose groups differ."""
    out = []
    for s in range(0, len(H), chunk):
        d = hamming_block(H[s:s + chunk], H)
        ii, jj = np.nonzero(d <= thr)
        ii = ii + s
        m = (jj > ii) & (idx_groups[ii] != idx_groups[jj])
        out.append(np.stack([ii[m], jj[m], d[ii[m] - s, jj[m]]], 1))
    return np.concatenate(out) if out else np.zeros((0, 3), int)


def main():
    meta = pd.read_csv(OUT / "a2_hashes.csv", encoding="utf-8-sig")
    z = np.load(OUT / "a2_hashes.npz")
    H = as_u64(z["d16"])
    folds = pd.read_csv(P.FOLDS_CSV).drop_duplicates("filename")
    summ = {}

    # ================= 1. ours =================
    om = meta.source.eq("ours").values
    o = meta[om].reset_index(drop=True); Ho = H[om]
    o = o.merge(folds[["filename", "video", "fold", "label", "exercise"]],
                left_on="key", right_on="filename", how="left")
    o["used"] = o.fold.notna()
    o["video"] = o.video.fillna(o.group)
    best, arg = nn_other_group(Ho, o.video.values)
    o["nn_other_video_dist"] = best
    o["nn_other_video"] = o.video.values[arg]
    o["nn_other_fold"] = o.fold.values[arg]
    o["nn_other_label"] = o.label.values[arg]
    safe_io.write_csv(o.drop(columns=["path"]), OUT / "a3_ours_nn.csv")
    summ["ours_nn_dist_quantiles_used"] = {f"q{q}": int(np.percentile(o[o.used].nn_other_video_dist, q))
                                           for q in (0, 1, 5, 10, 25, 50)}
    summ["ours_frames_with_cross_video_match"] = {
        f"d<={t}": int((o[o.used].nn_other_video_dist <= t).sum()) for t in THR}

    # video-pair table (used frames, all matches <= 20)
    ou = o[o.used].reset_index(drop=True); Hu = Ho[o.used.values]
    pr = pairs_within(Hu, ou.video.values, max(THR))
    pdf = pd.DataFrame({"a": ou.video.values[pr[:, 0]], "b": ou.video.values[pr[:, 1]], "d": pr[:, 2],
                        "fa": ou.filename.values[pr[:, 0]], "fb": ou.filename.values[pr[:, 1]]})
    pdf[["a", "b", "fa", "fb"]] = pdf.apply(lambda r: pd.Series(
        [r.a, r.b, r.fa, r.fb] if r.a < r.b else [r.b, r.a, r.fb, r.fa]), axis=1)
    vinfo = ou.groupby("video").agg(n=("filename", "size"), fold=("fold", "first"),
                                    exercise=("exercise", "first"), frac_correct=("label", "mean"))
    rows = []
    for (a, b), g in pdf.groupby(["a", "b"]):
        r = dict(video_a=a, video_b=b, n_a=vinfo.n[a], n_b=vinfo.n[b],
                 fold_a=int(vinfo.fold[a]), fold_b=int(vinfo.fold[b]),
                 ex_a=vinfo.exercise[a], ex_b=vinfo.exercise[b],
                 corr_a=round(vinfo.frac_correct[a], 2), corr_b=round(vinfo.frac_correct[b], 2))
        for t in THR:
            gg = g[g.d <= t]
            r[f"a_frames_d<={t}"] = gg.fa.nunique(); r[f"b_frames_d<={t}"] = gg.fb.nunique()
        r["frac_smaller_d<=12"] = round(max(r["a_frames_d<=12"], r["b_frames_d<=12"]) /
                                        min(r["n_a"], r["n_b"]), 3)
        rows.append(r)
    vp = pd.DataFrame(rows).sort_values("a_frames_d<=12", ascending=False)
    safe_io.write_csv(vp, OUT / "a3_ours_video_pairs.csv")
    safe_io.write_csv(pdf, OUT / "a3_ours_frame_pairs.csv")

    # per-fold leakage: test frames whose near-duplicate sits in that fold's train/val pool
    leak = []
    for k in range(P.N_FOLDS):
        te = ou.fold.values == k
        # nearest frame in another fold (other folds == train+val pool of fold k)
        b2, _ = nn_other_group(Hu, ou.fold.values.astype(int), Hq=Hu[te], gq=np.full(te.sum(), k))
        for t in THR:
            n = int((b2 <= t).sum())
            sub = ou[te][b2 <= t]
            leak.append(dict(fold=k, thr=t, test_frames=int(te.sum()), leaked=n,
                             pct=round(100 * n / te.sum(), 2),
                             squat_wrong=int(((sub.exercise == "squat") & (sub.label == 0)).sum()),
                             squat_correct=int(((sub.exercise == "squat") & (sub.label == 1)).sum()),
                             bench_wrong=int(((sub.exercise == "bench") & (sub.label == 0)).sum()),
                             bench_correct=int(((sub.exercise == "bench") & (sub.label == 1)).sum()),
                             videos=";".join(sorted(sub.video.unique()))))
    leak = pd.DataFrame(leak)
    safe_io.write_csv(leak, OUT / "a3_fold_leakage.csv")

    # ================= 3. kaggle =================
    km = meta.source.eq("kaggle").values
    kk = meta[km].reset_index(drop=True); Hk = H[km]
    prefix_mismatch = {}
    def parse(rel):
        cls = rel.split("\\")[0]
        prefix, tail = re.fullmatch(r"(.+)_(g\d+|\d{6,})", Path(rel).stem).groups()
        if prefix != cls:
            prefix_mismatch[f"{cls} <- {prefix}"] = prefix_mismatch.get(f"{cls} <- {prefix}", 0) + 1
        if tail.startswith("g"):
            return cls, "g", int(tail[1:]), True
        return cls, tail[:-5], int(tail[-5:]), False
    kk[["cls", "vid", "frame", "is_g"]] = kk.key.apply(lambda r: pd.Series(parse(r)))
    kk["clip_id"] = kk.cls + "|" + kk.vid
    kp = pairs_within(Hk, kk.clip_id.values, 12)
    kpairs = pd.DataFrame({"i": kp[:, 0], "j": kp[:, 1], "d": kp[:, 2]})
    kpairs["clip_i"] = kk.clip_id.values[kpairs.i]; kpairs["clip_j"] = kk.clip_id.values[kpairs.j]
    kpairs["cross_class"] = kk.cls.values[kpairs.i] != kk.cls.values[kpairs.j]
    kclip = (kpairs.assign(a=np.minimum(kpairs.clip_i, kpairs.clip_j), b=np.maximum(kpairs.clip_i, kpairs.clip_j))
             .groupby(["a", "b"]).agg(n_pairs=("d", "size"), min_d=("d", "min"), cross_class=("cross_class", "first"))
             .reset_index().sort_values("n_pairs", ascending=False))
    safe_io.write_csv(kclip, OUT / "a3_kaggle_clip_pairs.csv")
    kk["exact_dup_count"] = kk.groupby("sha256").key.transform("size")
    safe_io.write_csv(kk.drop(columns=["path"]), OUT / "a3_kaggle_frames.csv")
    bko, ako = nn_other_group(Ho, o.video.values, Hq=Hk, gq=np.array(["__k__"] * len(kk)))
    summ["kaggle"] = {
        "frames": len(kk), "g_images": int(kk.is_g.sum()),
        "filename_prefix_vs_folder_mismatch": prefix_mismatch,
        "clips_per_class": kk[~kk.is_g].groupby("cls").vid.nunique().astype(int).to_dict(),
        "exact_sha_dup_frames": int((kk.exact_dup_count > 1).sum()),
        "clip_pairs_near_dup_d<=12": len(kclip),
        "clip_pairs_cross_class": int(kclip.cross_class.sum()),
        "kaggle_frames_near_ours_d<=12": int((bko <= 12).sum()),
        "kaggle_frames_near_ours_d<=20": int((bko <= 20).sum()),
    }
    summ["fold_leakage"] = leak[leak.thr.isin([0, 12])].drop(columns=["videos"]).to_dict("records")
    safe_io.write_json(OUT / "a3_summary.json", summ)
    import json; print(json.dumps(summ, indent=1, ensure_ascii=False, default=str))
    print(vp.head(40).to_string())


if __name__ == "__main__":
    main()
