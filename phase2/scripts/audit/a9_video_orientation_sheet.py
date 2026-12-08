"""
a9_video_orientation_sheet.py — one middle frame per training video, AS STORED (no rotation),
labelled with video id / resolution / fold, for a manual orientation survey (upright vs
stored sideways). Output: results/audit/a9_orientation_<exercise>.jpg
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "audit"
T, PER_ROW = 120, 12


def main():
    fr = pd.read_csv(OUT / "a1_frames.csv", encoding="utf-8-sig").drop_duplicates("filename")
    for ex, g in fr.groupby("exercise"):
        tiles = []
        vids = sorted(g.video.unique(), key=lambda v: (v.split("_")[0], int(v.split("_")[1])))
        for v in vids:
            f = g[g.video == v].sort_values("filename")
            r = f.iloc[len(f) // 2]
            img = cv2.imdecode(np.fromfile(str(P.FINAL / r.used_path), np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]; s = T / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)))
            c = np.full((T + 28, T, 3), 255, np.uint8); c[:img.shape[0], :img.shape[1]] = img
            cv2.putText(c, v, (2, T + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            cv2.putText(c, f"{w}x{h} f{r.fold}", (2, T + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 200), 1)
            tiles.append(c)
        while len(tiles) % PER_ROW: tiles.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(tiles[i:i + PER_ROW]) for i in range(0, len(tiles), PER_ROW)])
        safe_io.write_image(OUT / f"a9_orientation_{ex}.jpg", sheet, 85)
        print(ex, len(vids))


if __name__ == "__main__":
    main()
