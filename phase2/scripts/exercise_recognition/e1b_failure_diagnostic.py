"""
e1b_failure_diagnostic.py — E1 failed its feasibility gate. This DIAGNOSTIC (not a protocol change)
checks whether the failure is an implementation error or a property of the data / criterion:
  1. per-joint confidence distributions per pipeline (squat, bench, all) on detected frames, r=0
  2. which key joints cause 'unreliable' frames
  3. descriptive sensitivity: coverage under alternative reliability definitions
     (one complete body side; >=6 of 8 key joints; detection only). NOT used for any decision.
Output -> results/pose_e1/e1b_*.csv
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io

E1 = P.P2_RESULTS / "pose_e1"
NAMES = ["nose", "sh_L", "sh_R", "el_L", "el_R", "wr_L", "wr_R", "hip_L", "hip_R", "kn_L", "kn_R", "an_L", "an_R"]
KEY = [1, 2, 5, 6, 7, 8, 9, 10]
LEFT, RIGHT = [1, 5, 7, 9], [2, 6, 8, 10]


def main():
    idx = pd.read_csv(P.P2_RESULTS / "stage4_1" / "features" / "dev_index.csv", encoding="utf-8-sig")
    conf_rows, cov_rows, cause_rows = [], [], []
    for p in ["MP_full", "YOLO_pose", "YOLOdet_MP_crop"]:
        z = np.load(E1 / f"pose_{p}.npz"); kp, det = z["kp"][:, 0], z["det"][:, 0]
        c = np.nan_to_num(kp[..., 2])
        for grp, m in (("all", np.ones(len(idx), bool)), ("back_squat", (idx.label == "back_squat").values),
                       ("flat_bench", (idx.label == "flat_bench").values)):
            mm = m & det
            conf_rows.append(dict(pipeline=p, group=grp, detected=int(mm.sum()),
                                  **{f"med_{n}": round(float(np.median(c[mm, i])), 3) for i, n in enumerate(NAMES)}))
            cause_rows.append(dict(pipeline=p, group=grp,
                                   **{f"below05_{NAMES[i]}": round(float((c[mm, i] < 0.5).mean()), 3) for i in KEY}))
        defs = {"protocol: all 8 key >=0.5": (c[:, KEY] >= 0.5).all(1),
                "one full side >=0.5": (c[:, LEFT] >= 0.5).all(1) | (c[:, RIGHT] >= 0.5).all(1),
                ">=6 of 8 key >=0.5": (c[:, KEY] >= 0.5).sum(1) >= 6,
                "detected only": np.ones(len(idx), bool)}
        for name, rel in defs.items():
            f = idx.assign(rel=det & rel)
            cl = f.groupby("video_or_clip").agg(label=("label", "first"), rel=("rel", "mean"))
            cl["cov"] = cl.rel >= 0.5
            cov_rows.append(dict(pipeline=p, definition=name, all_clips=round(cl["cov"].mean(), 3),
                                 back_squat=round(cl[cl.label == "back_squat"]["cov"].mean(), 3),
                                 flat_bench=round(cl[cl.label == "flat_bench"]["cov"].mean(), 3)))
    for n, rows in (("e1b_joint_confidence", conf_rows), ("e1b_unreliable_causes", cause_rows),
                    ("e1b_coverage_sensitivity", cov_rows)):
        safe_io.write_csv(pd.DataFrame(rows), E1 / f"{n}.csv")
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(conf_rows).to_string()); print(pd.DataFrame(cause_rows).to_string())
    print(pd.DataFrame(cov_rows).to_string())


if __name__ == "__main__":
    main()
