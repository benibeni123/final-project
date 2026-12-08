"""
r2_make_test_videos.py — FUNCTIONAL test videos for the router (not an evaluation: the clips are
development/training clips). Frames of one Kaggle development clip -> MP4 at 3 fps (the clip's
sampling is 1 of every 10 raw frames). Plus a 'phone-like' copy: frames stored rotated 90 deg CCW
with a display matrix of 90 deg CW, to test orientation handling end to end.
Output -> results/demo/functional_inputs/
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd
from common import paths as P, safe_io
from common.video_orientation import patch_rotation_copy

OUT = P.P2_RESULTS / "demo" / "functional_inputs"


def write(frames, path, fps=3):
    h, w = frames[0].shape[:2]
    wr = cv2.VideoWriter(str(safe_io.guard(path)), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames: wr.write(cv2.resize(f, (w, h)))
    wr.release()


def main():
    safe_io.makedirs(OUT)
    idx = pd.read_csv(P.P2_RESULTS / "stage4_1" / "features" / "dev_index.csv", encoding="utf-8-sig")
    L = idx.groupby("video_or_clip").agg(label=("label", "first"), n=("key", "size")).reset_index()
    picks = {lab: L[L.label == lab].sort_values("n").iloc[-1].video_or_clip for lab in ("back_squat", "flat_bench", "deadlift", "pull_up")}
    for lab, clip in picks.items():
        g = idx[idx.video_or_clip == clip].sort_values("frame_no")
        fr = [cv2.imdecode(np.fromfile(str(P.KAGGLE_DATASET / k), np.uint8), cv2.IMREAD_COLOR) for k in g.key]
        write(fr, OUT / f"dev_{lab}.mp4")
        if lab == "back_squat":
            tmp = OUT / "dev_back_squat_storedCCW.mp4"
            write([cv2.rotate(f, cv2.ROTATE_90_COUNTERCLOCKWISE) for f in fr], tmp)
            patch_rotation_copy(tmp, OUT / "dev_back_squat_phoneMeta90.mp4", 90, safe_io)
        print(lab, clip, len(fr))


if __name__ == "__main__":
    main()
