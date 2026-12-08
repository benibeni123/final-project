"""
o3_orientation_labeling_tool.py — manual orientation-labeling workflow (tool only).

For each video in an input list, renders ONE sheet: 3 frames (20/50/80%) x 4 candidate rotations
(0 / 90 CW / 180 / 90 CCW, labelled A-D), and writes a CSV template to be filled by the labeler:
  video, rotation_to_upright_cw (0/90/180/270), confidence (sure/unsure), labeler, date, note
Labels live only in phase2; original files are only read.
NOT to be run on the held-out phone recordings until Ben authorises final evaluation (protocol:
results/orientation/ORIENTATION_LABELING_PROTOCOL.md). Dry run here on development Kaggle clips only.
Usage: o3_orientation_labeling_tool.py <frames_csv: columns video,path> <out_dir_name>
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd
from common import paths as P, safe_io

ROT = [("A: 0", None), ("B: 90 CW", cv2.ROTATE_90_CLOCKWISE), ("C: 180", cv2.ROTATE_180),
       ("D: 90 CCW", cv2.ROTATE_90_COUNTERCLOCKWISE)]
T = 170


def tile(img, txt):
    h, w = img.shape[:2]; s = T / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    c = np.full((T + 18, T, 3), 255, np.uint8); c[:img.shape[0], :img.shape[1]] = img
    cv2.putText(c, txt, (3, T + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 180), 1)
    return c


def main():
    frames = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
    out = P.P2_RESULTS / "orientation" / sys.argv[2]
    rows = []
    for v, g in frames.groupby("video"):
        picks = [g.iloc[int(q * (len(g) - 1))] for q in (0.2, 0.5, 0.8)]
        imgs = [cv2.imdecode(np.fromfile(str(p.path), np.uint8), cv2.IMREAD_COLOR) for p in picks]
        sheet = np.vstack([np.hstack([tile(im if r is None else cv2.rotate(im, r), name) for im in imgs])
                           for name, r in ROT])
        safe_io.write_image(out / "sheets" / f"{v.replace('|', '_')}.jpg", sheet, 85)
        rows.append(dict(video=v, rotation_to_upright_cw="", confidence="", labeler="", date="", note=""))
    safe_io.write_csv(pd.DataFrame(rows), out / "orientation_labels_TEMPLATE.csv")
    print("sheets:", len(rows), "->", out)


if __name__ == "__main__":
    main()
