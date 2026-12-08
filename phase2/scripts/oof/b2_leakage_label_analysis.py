"""
b2_leakage_label_analysis.py — Stage 2B/2C on the reconstructed OOF predictions (no inference).

Exposure of a test frame in fold k (= overlap with that fold's train+val pool = all other folds):
  E_src   : its video belongs to a source group (data/ours_video_source_groups.csv, audit a10)
            that also has a video in another fold
  E_frame : it has a near-duplicate (256-bit dHash <= 12) among frames of the other folds
Subsets evaluated side by side:
  ALL            original reconstruction
  NO_SRC         drop E_src
  NO_SRC_FRAME   drop E_src or E_frame                    ("no IDENTIFIED overlap" — not proven
                                                            independent)
  NO_CONFLICT    drop the 313 CSV-vs-folder label conflicts
  STRICT         NO_SRC_FRAME and NO_CONFLICT
Also: exposed-vs-unexposed accuracy inside each fold x class cell (controls for composition),
and the 313-conflict record.
Outputs -> results/oof/b2_*
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "oof"
AUD = P.P2_RESULTS / "audit"
NEAR = 12


def min_dist_to_pool(Hq, Hr, chunk=256):
    best = np.full(len(Hq), 999, np.int32)
    for s in range(0, len(Hq), chunk):
        d = np.bitwise_count(Hq[s:s + chunk, None, :] ^ Hr[None, :, :]).sum(-1, dtype=np.int32)
        best[s:s + chunk] = d.min(1)
    return best


def metrics(g):
    y, p = g.label.values, g.pred.values
    out = {"n": len(g), "acc": round(100 * (y == p).mean(), 2) if len(g) else np.nan}
    cm = [[int(((y == a) & (p == b)).sum()) for b in (0, 1)] for a in (0, 1)]
    out["cm"] = cm
    out["wrong_recall"] = round(cm[0][0] / max(1, sum(cm[0])), 4) if sum(cm[0]) else np.nan
    out["correct_recall"] = round(cm[1][1] / max(1, sum(cm[1])), 4) if sum(cm[1]) else np.nan
    for ex in ("squat", "bench"):
        m = g.exercise.values == ex
        out[f"{ex}_n"] = int(m.sum())
        out[f"{ex}_acc"] = round(100 * (y[m] == p[m]).mean(), 2) if m.sum() else np.nan
        for lab, nm in ((0, "wrong"), (1, "correct")):
            mm = m & (y == lab)
            out[f"{ex}_{nm}_n"] = int(mm.sum())
            out[f"{ex}_{nm}_recall"] = round(100 * (p[mm] == lab).mean(), 2) if mm.sum() else np.nan
    return out


def main():
    oof = pd.read_csv(OUT / "oof_predictions_test.csv", encoding="utf-8-sig")
    sg = pd.read_csv(P.P2_DATA / "ours_video_source_groups.csv", encoding="utf-8-sig")
    a1 = pd.read_csv(AUD / "a1_frames.csv", encoding="utf-8-sig").drop_duplicates("filename")
    meta = pd.read_csv(AUD / "a2_hashes.csv", encoding="utf-8-sig")
    H = np.ascontiguousarray(np.load(AUD / "a2_hashes.npz")["d16"]).view(np.uint64)

    # ---------- exposure flags ----------
    sg["source_group"] = sg.source_group.fillna("")
    v2g = dict(zip(sg.video, sg.source_group))
    g2folds = sg[sg.source_group != ""].groupby("source_group").fold.apply(set).to_dict()
    oof["source_group"] = oof.video.map(v2g).fillna("")
    oof["E_src"] = [g != "" and len(g2folds[g] - {f}) > 0 for g, f in zip(oof.source_group, oof.fold)]
    om = meta[meta.source == "ours"].reset_index(drop=True)
    hidx = dict(zip(om.key, om.index)); Ho = H[(meta.source == "ours").values]
    fold_of = a1.set_index("filename").fold
    oof["nn_other_fold_dist"] = 999
    for k in range(P.N_FOLDS):
        q = oof.fold.values == k
        pool = [hidx[f] for f in a1.filename[a1.fold != k]]
        oof.loc[q, "nn_other_fold_dist"] = min_dist_to_pool(Ho[[hidx[f] for f in oof.filename[q]]], Ho[pool])
    oof["E_frame"] = oof.nn_other_fold_dist <= NEAR
    a1i = a1.set_index("filename")
    oof["tif_folder"] = oof.filename.map(a1i.used_folder)
    oof["tif_folder_label"] = oof.filename.map(a1i.used_folder_label)
    oof["conflict"] = oof.label != oof.tif_folder_label
    oof["exposed"] = oof.E_src | oof.E_frame
    safe_io.write_csv(oof, OUT / "b2_oof_with_flags.csv")

    # ---------- the 313 conflicting samples (record only — nothing modified) ----------
    c = oof[oof.conflict].drop_duplicates("filename").copy()
    c["resized_folder"] = c.filename.map(a1i.resized_folder)
    c["model_agrees_with_csv"] = c.pred == c.label
    c["model_agrees_with_folder"] = c.pred == c.tif_folder_label
    safe_io.write_csv(c[["filename", "video", "fold", "exercise", "label", "tif_folder", "tif_folder_label",
                         "resized_folder", "p_correct", "pred", "model_agrees_with_csv",
                         "model_agrees_with_folder", "exposed"]], OUT / "b2_conflicting_labels_313.csv")

    # ---------- side-by-side subsets ----------
    subsets = {"ALL": np.ones(len(oof), bool),
               "NO_SRC": ~oof.E_src.values,
               "NO_SRC_FRAME": ~oof.exposed.values,
               "NO_CONFLICT": ~oof.conflict.values,
               "STRICT": ~oof.exposed.values & ~oof.conflict.values}
    rows = []
    for name, m in subsets.items():
        for k in range(P.N_FOLDS):
            rows.append(dict(subset=name, fold=k, **metrics(oof[m & (oof.fold.values == k)])))
        rows.append(dict(subset=name, fold="pooled", **metrics(oof[m])))
    per = pd.DataFrame(rows)
    safe_io.write_csv(per, OUT / "b2_subset_metrics_per_fold.csv")

    keys = ["acc", "wrong_recall", "squat_acc", "bench_acc", "squat_wrong_recall", "squat_correct_recall",
            "bench_wrong_recall", "bench_correct_recall"]
    summ = []
    for name in subsets:
        f = per[(per.subset == name) & (per.fold != "pooled")]
        pooled = per[(per.subset == name) & (per.fold == "pooled")].iloc[0]
        r = {"subset": name, "n": int(f.n.sum()), "kept_pct": round(100 * f.n.sum() / len(oof), 1)}
        for k in keys:
            v = f[k].dropna().astype(float)
            r[f"{k}_mean"] = round(float(v.mean()), 2); r[f"{k}_std"] = round(float(v.std(ddof=0)), 2)
            r[f"{k}_pooled"] = pooled[k]
        summ.append(r)
    summ = pd.DataFrame(summ)
    safe_io.write_csv(summ, OUT / "b2_subset_summary.csv")

    # ---------- exposed vs unexposed inside each fold x class cell ----------
    cells = []
    for (k, ex, lab), g in oof.groupby(["fold", "exercise", "label"]):
        e, u = g[g.exposed], g[~g.exposed]
        cells.append(dict(fold=k, exercise=ex, label=lab, n_exposed=len(e), n_unexposed=len(u),
                          acc_exposed=round(100 * (e.pred == e.label).mean(), 1) if len(e) else np.nan,
                          acc_unexposed=round(100 * (u.pred == u.label).mean(), 1) if len(u) else np.nan,
                          videos_exposed=e.video.nunique(), videos_unexposed=u.video.nunique()))
    cells = pd.DataFrame(cells)
    safe_io.write_csv(cells, OUT / "b2_exposed_vs_unexposed_cells.csv")

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(summ.to_string())
    print(per[per.subset.isin(["ALL", "NO_SRC_FRAME", "NO_CONFLICT", "STRICT"])][
        ["subset", "fold", "n", "acc", "wrong_recall", "squat_acc", "bench_acc", "squat_wrong_n",
         "squat_wrong_recall", "bench_wrong_n", "bench_wrong_recall"]].to_string())
    print(cells.to_string())
    print("E_src:", int(oof.E_src.sum()), "E_frame:", int(oof.E_frame.sum()), "exposed:", int(oof.exposed.sum()),
          "E_frame only:", int((oof.E_frame & ~oof.E_src).sum()))
    print("conflicts:", len(c), "agree csv:", int(c.model_agrees_with_csv.sum()),
          "agree folder:", int(c.model_agrees_with_folder.sum()), "exposed:", int(c.exposed.sum()))


if __name__ == "__main__":
    main()
