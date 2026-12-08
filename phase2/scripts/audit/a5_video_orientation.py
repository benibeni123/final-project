"""
a5_video_orientation.py — how does predict_video's cv2.VideoCapture deliver frames?
For each video in C:\\final_project\\video_test: container size, rotation metadata, and the
size of the first decoded frame with OpenCV's default auto-orientation (what predict_video
gets) vs. with auto-orientation disabled (raw stored orientation). Also saves both first
frames side by side for visual inspection. Read-only on the videos.
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "audit"


def first_frame(path, auto):
    cap = cv2.VideoCapture(str(path))
    if not auto:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    info = dict(w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                fps=round(cap.get(cv2.CAP_PROP_FPS), 2), n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                orient_meta=cap.get(cv2.CAP_PROP_ORIENTATION_META),
                orient_auto=cap.get(cv2.CAP_PROP_ORIENTATION_AUTO))
    ok, fr = cap.read(); cap.release()
    info["frame_shape"] = None if not ok else fr.shape[:2]
    return info, fr


def main():
    res = {}
    for v in sorted((P.FINAL / "video_test").iterdir()):
        if v.suffix.lower() not in (".mp4", ".mov", ".avi", ".mkv"):
            res[v.name] = "not a video"; continue
        a, fa = first_frame(v, True)
        b, fb = first_frame(v, False)
        res[v.name] = {"default(auto)": a, "raw": b}
        if fa is not None and fb is not None:
            def fit(img):
                s = 300 / max(img.shape[:2]); return cv2.resize(img, None, fx=s, fy=s)
            A, B = fit(fa), fit(fb)
            H = max(A.shape[0], B.shape[0])
            pad = lambda x: np.vstack([x, np.zeros((H - x.shape[0], x.shape[1], 3), np.uint8)])
            safe_io.write_image(OUT / "a5_video_orientation" / f"{v.stem}.jpg",
                                np.hstack([pad(A), np.full((H, 8, 3), 255, np.uint8), pad(B)]))
        print(v.name, res[v.name])
    safe_io.write_json(OUT / "a5_video_orientation.json", res)


if __name__ == "__main__":
    main()
