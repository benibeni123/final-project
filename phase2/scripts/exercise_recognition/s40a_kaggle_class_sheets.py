"""
s40a_kaggle_class_sheets.py — Stage 4.0 manual source verification aid for every Kaggle class.
One sheet per class: one middle frame per clip, ordered by numeric clip id (consecutive ids are
usually cut from the same YouTube video), labelled with id, frames and the automatic level-1 group.
g* stills are shown on a separate row block. Output -> results/stage4/sheets/kaggle_<class>.jpg
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "stage4" / "sheets"
T, PER_ROW = 180, 8


def tile(rel, l1, l2):
    img = cv2.imdecode(np.fromfile(str(P.KAGGLE_DATASET / rel), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]; s = T / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    c = np.full((T + 30, T, 3), 255, np.uint8); c[:img.shape[0], :img.shape[1]] = img
    cv2.putText(c, l1, (2, T + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.putText(c, l2, (2, T + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 190), 1)
    return c


def main():
    kk = pd.read_csv(P.P2_RESULTS / "audit" / "a3_kaggle_frames.csv", encoding="utf-8-sig")
    kk["vid"] = kk.vid.astype(str)
    cl = pd.read_csv(P.P2_DATA / "kaggle_clip_clusters.csv", encoding="utf-8-sig")
    l1 = dict(zip(cl.clip_id, cl.level1.astype(str)))
    for cls, g in kk.groupby("cls"):
        tiles = []
        clips = g[~g.is_g].groupby("vid")
        for vid in sorted(clips.groups, key=int):
            fr = clips.get_group(vid).sort_values("frame")
            m = fr.iloc[len(fr) // 2]
            tiles.append(tile(m.key, f"id {vid}  n={len(fr)}", f"auto L1={l1.get(f'{cls}|{vid}', '?')}"))
        while len(tiles) % PER_ROW: tiles.append(np.full_like(tiles[0], 255))
        gs = g[g.is_g].sort_values("frame")
        gt = [tile(r.key, f"g{r.frame}", "still image") for r in gs.itertuples()]
        if gt:
            while len(gt) % PER_ROW: gt.append(np.full_like(gt[0], 255))
            tiles += [np.full_like(tiles[0], 200)] * PER_ROW + gt
        sheet = np.vstack([np.hstack(tiles[i:i + PER_ROW]) for i in range(0, len(tiles), PER_ROW)])
        safe_io.write_image(OUT / f"kaggle_{cls.replace(' ', '_')}.jpg", sheet, 80)
        print(cls, g[~g.is_g].vid.nunique(), "clips", len(gs), "g")


if __name__ == "__main__":
    main()
