"""
o1_orientation_metadata_test.py — verify how OpenCV (this machine, cv2 4.13) handles MP4 rotation
metadata, using SYNTHETIC videos created inside phase2 (no original file is written):
  1. synthetic 320x180 clip with an asymmetric marker (red square top-left, text) -> mp4v
  2. copies with display matrix 0/90/180/270 (tkhd patched)
  3. for each: our metadata reader, cv2 CAP_PROP_ORIENTATION_META, first-frame shape with
     auto-orientation ON (default) / OFF, and where the red marker ends up
  4. metadata-only read of the 4 original files in video_test (no frame decoding / no visual use)
Output -> results/orientation/o1_metadata_test.json
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from common import paths as P, safe_io
from common.video_orientation import read_rotation, patch_rotation_copy

OUT = P.P2_RESULTS / "orientation"
SYN = OUT / "synthetic"


def marker_corner(frame):
    red = (frame[..., 2] > 150) & (frame[..., 1] < 80) & (frame[..., 0] < 80)
    ys, xs = np.nonzero(red)
    if not len(ys): return None
    h, w = frame.shape[:2]
    return ("top" if ys.mean() < h / 2 else "bottom") + "-" + ("left" if xs.mean() < w / 2 else "right")


def main():
    safe_io.makedirs(SYN)
    base = safe_io.guard(SYN / "synthetic_r0.mp4")
    wr = cv2.VideoWriter(str(base), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for i in range(30):
        f = np.full((180, 320, 3), 255, np.uint8)
        f[10:50, 10:50] = (0, 0, 255)                      # red marker top-left (BGR)
        cv2.putText(f, f"UP {i}", (120, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        wr.write(f)
    wr.release()
    res = {"opencv": cv2.__version__, "synthetic": {}, "video_test_metadata": {}}
    for rot in (0, 90, 180, 270):
        p = SYN / f"synthetic_meta{rot}.mp4"
        patch_rotation_copy(base, p, rot, safe_io)
        r = {"reader": read_rotation(p)["rotation_cw"]}
        for auto in (1, 0):
            cap = cv2.VideoCapture(str(p)); cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, auto)
            meta = cap.get(cv2.CAP_PROP_ORIENTATION_META)
            ok, fr = cap.read(); cap.release()
            r[f"auto{auto}"] = {"orientation_meta": meta, "shape": None if not ok else list(fr.shape[:2]),
                                "marker": None if not ok else marker_corner(fr)}
        res["synthetic"][rot] = r
        print(rot, r)
    for v in sorted((P.FINAL / "video_test").glob("*.mp4")):      # metadata only
        res["video_test_metadata"][v.name] = read_rotation(v)["rotation_cw"]
    print(res["video_test_metadata"])
    expected = {0: "top-left", 90: "top-right", 180: "bottom-right", 270: "bottom-left"}
    res["opencv_auto_rotation_correct"] = {rot: res["synthetic"][rot]["auto1"]["marker"] == expected[rot] for rot in expected}
    res["reader_correct"] = {rot: res["synthetic"][rot]["reader"] == rot for rot in expected}
    safe_io.write_json(OUT / "o1_metadata_test.json", res)
    print(res["opencv_auto_rotation_correct"], res["reader_correct"])


if __name__ == "__main__":
    main()
