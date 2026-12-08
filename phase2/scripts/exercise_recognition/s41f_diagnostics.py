"""
s41f_diagnostics.py — Stage 4.1 DIAGNOSTICS (not used for any selection; development pool only):
  1. source-shift gap: same head/strategy ('none', upright) evaluated with CLIP-grouped 5-fold CV
     (clips of a source may appear in train and validation) vs the protocol's SOURCE-grouped CV.
     A large gap means the features recognise the source/scene rather than the exercise.
  2. supported-class confusion: where do back_squat / flat_bench clips go under source-grouped CV,
     including squat<->bench cross-routing (a separate hazard: wrong form model).
Outputs -> results/stage4_1/diag_*.csv
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from common import paths as P, safe_io
from exercise_recognition.s41c_evaluate_heads import train_head, BACKBONES, CAP, SEED

ROOT = P.P2_RESULTS / "stage4_1"


def main():
    idx = pd.read_csv(ROOT / "features" / "dev_index.csv", encoding="utf-8-sig")
    classes = sorted(idx.label.unique()); ci = {c: i for i, c in enumerate(classes)}
    idx["y"] = idx.label.map(ci)
    cap_rng = np.random.default_rng(SEED)
    capped = idx.groupby("video_or_clip", group_keys=False).apply(
        lambda g: g.iloc[np.sort(cap_rng.choice(len(g), min(CAP, len(g)), replace=False))], include_groups=False).index
    idx["in_cap"] = idx.index.isin(capped)
    rows = []
    for bb in BACKBONES:
        F = np.load(ROOT / "features" / f"{bb}.npy").astype(np.float32)[:, 0]
        preds = {}
        for tr_i, va_i in GroupKFold(5).split(idx, groups=idx.video_or_clip):
            tr = np.array([i for i in tr_i if idx.in_cap.iat[i]])
            h = train_head(F[tr], idx.y.values[tr], len(classes))
            va = idx.iloc[va_i]
            for clip, g in va.groupby("video_or_clip"):
                preds[clip] = classes[int(h(F[g.index.values]).mean(0).argmax())]
        lab = idx.groupby("video_or_clip").label.first()
        p = pd.Series(preds)
        rows.append(dict(backbone=bb, split="clip-grouped (source may be seen)",
                         macro_f1=f1_score(lab[p.index], p, average="macro"), clip_acc=(lab[p.index] == p).mean(),
                         squat_recall=(p[lab[p.index] == "back_squat"] == "back_squat").mean()))
    O = pd.read_csv(ROOT / "oof_clips.csv", encoding="utf-8-sig")
    s = O[(O.strategy == "none") & (O.condition == "upright")]
    for bb, d in s.groupby("backbone"):
        rows.append(dict(backbone=bb, split="source-grouped (protocol)", macro_f1=f1_score(d.label, d.pred, average="macro"),
                         clip_acc=(d.label == d.pred).mean(), squat_recall=(d[d.label == "back_squat"].pred == "back_squat").mean()))
    G = pd.DataFrame(rows).sort_values(["backbone", "split"])
    safe_io.write_csv(G, ROOT / "diag_source_gap.csv")
    r = O[(O.strategy == "orient_head") & (O.condition == "rotated") & O.label.isin(["back_squat", "flat_bench"])]
    conf = r.groupby(["backbone", "label"]).pred.value_counts(normalize=True).rename("share").reset_index()
    safe_io.write_csv(conf, ROOT / "diag_supported_confusion.csv")
    x = r.assign(cross=lambda d: ((d.label == "back_squat") & (d.pred == "flat_bench")) |
                                 ((d.label == "flat_bench") & (d.pred == "back_squat")))
    cross = x.groupby(["backbone", "label"]).cross.mean().unstack().round(3)
    safe_io.write_csv(cross.reset_index(), ROOT / "diag_squat_bench_cross.csv")
    pd.set_option("display.width", 200)
    print(G.round(3).to_string()); print(cross)


if __name__ == "__main__":
    main()
