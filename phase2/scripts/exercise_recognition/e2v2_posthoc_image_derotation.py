"""
e2v2_posthoc_image_derotation.py — POST-HOC DIAGNOSTIC (not pre-registered, not used for selection).
Question: is the rotated-condition failure caused by running pose on a rotated IMAGE (keypoint quality)
rather than by the orientation estimate? Simulates 'estimate orientation with the Stage 4.1 B0 orient
head -> rotate the IMAGE upright -> run pose': clips whose orientation estimate is correct use the
upright pose table (pose re-extracted on the de-rotated image = the r=0 extraction); clips with a wrong
estimate keep the rotated pose (no correction). Same folds / classifier / tau as the selected E2 config.
Output -> results/pose_e2e3/v2/r6of8/posthoc_image_derotation.json
"""
import json, sys, warnings
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io
import exercise_recognition.e2e3v2_evaluate as v2          # sets base.cols = cols_v2
import exercise_recognition.e2e3_evaluate as base

warnings.filterwarnings("ignore")


def main():
    cf = v2.CF / "r6of8"
    up = pd.read_csv(cf / "upright.csv", encoding="utf-8-sig")
    rot = pd.read_csv(cf / "rot_assume_upright.csv", encoding="utf-8-sig").set_index("video_or_clip")
    O = pd.read_csv(P.P2_RESULTS / "stage4_1" / "oof_clips.csv", encoding="utf-8-sig")
    ref = O[(O.backbone == "B0_imagenet") & (O.strategy == "orient_head") & (O.condition == "rotated")].set_index("clip")
    correct = (ref.rot == ref.rot_hat)
    test = up.set_index("video_or_clip").copy()
    wrong = [c for c in test.index if not correct[c]]
    test.loc[wrong] = rot.loc[wrong, test.columns]
    test = test.reset_index()
    out = {}
    for name, te in (("image_derotation_with_B0_estimate", test), ("upright_reference", up)):
        d = base.crossfit(base.run_cv([up], te, "temporal", "full", "logreg"))
        out[name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in base.route_stats(d).items()}
    out["orientation_estimate_accuracy"] = round(float(correct.mean()), 4)
    out["orientation_estimate_accuracy_by_true_rot"] = {int(k): round(float(v), 3) for k, v in correct.groupby(ref.rot).mean().items()}
    out["note"] = "post-hoc diagnostic; exploratory; not used for any selection"
    safe_io.write_json(v2.OUT / "r6of8" / "posthoc_image_derotation.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
