"""
a4_pair_sheets.py — visual confirmation of the suspicious video pairs from a3:
for each pair, 4 matched frame pairs side by side (nearest-hash match), labelled with
filename / fold / label / Hamming distance. Output: results/audit/a4_pairs/*.jpg
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "audit"
TILE = 240


def load(path):
    img = cv2.imdecode(np.fromfile(str(P.FINAL / path), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]; s = TILE / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    canvas = np.full((TILE + 34, TILE, 3), 255, np.uint8)
    canvas[:img.shape[0], :img.shape[1]] = img
    return canvas


def put(img, txt, y, color=(0, 0, 0)):
    cv2.putText(img, txt, (3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)


def main():
    vp = pd.read_csv(OUT / "a3_ours_video_pairs.csv", encoding="utf-8-sig")
    fp = pd.read_csv(OUT / "a3_ours_frame_pairs.csv", encoding="utf-8-sig")
    fr = pd.read_csv(OUT / "a1_frames.csv", encoding="utf-8-sig").set_index("filename")
    vp = vp[vp["a_frames_d<=20"] >= 5]
    for r in vp.itertuples():
        g = fp[(fp.a == r.video_a) & (fp.b == r.video_b)].sort_values("d")
        g = g.drop_duplicates("fa")
        pick = g.iloc[np.linspace(0, len(g) - 1, min(4, len(g))).astype(int)]
        cols = []
        for q in pick.itertuples():
            pa, pb = load(fr.used_path[q.fa]), load(fr.used_path[q.fb])
            for img, fn in ((pa, q.fa), (pb, q.fb)):
                put(img, fn.replace(".jpg", ""), TILE + 12)
                put(img, f"fold {fr.fold[fn]}  label {fr.label[fn]}  d={q.d}", TILE + 27,
                    (0, 0, 200) if fr.fold[q.fa] != fr.fold[q.fb] else (0, 120, 0))
            cols.append(np.vstack([pa, pb]))
        sheet = np.hstack(cols)
        safe_io.write_image(OUT / "a4_pairs" / f"{r.video_a}__{r.video_b}.jpg", sheet, 85)
    print("sheets:", len(vp))


if __name__ == "__main__":
    main()
