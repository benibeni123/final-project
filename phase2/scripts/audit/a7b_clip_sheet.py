"""
a7b_clip_sheet.py — larger per-clip sheet (3 frames per clip: 10%, 50%, 90%) for manual
source verification. Usage: a7b_clip_sheet.py <class> [clip ids comma-separated]
Output: results/audit/a7_sheets/<class>__clips.jpg
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "audit"
T = 210


def tile(rel, txt):
    img = cv2.imdecode(np.fromfile(str(P.KAGGLE_DATASET / rel), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]; s = T / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    c = np.full((T + 16, T, 3), 255, np.uint8); c[:img.shape[0], :img.shape[1]] = img
    cv2.putText(c, txt, (2, T + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 180), 1)
    return c


def main():
    cls = sys.argv[1]
    kk = pd.read_csv(OUT / "a3_kaggle_frames.csv", encoding="utf-8-sig")
    kk = kk[(kk.cls == cls) & (~kk.is_g)].copy(); kk["vid"] = kk.vid.astype(str)
    cl = pd.read_csv(P.P2_DATA / "kaggle_clip_clusters.csv", encoding="utf-8-sig")
    cl = cl[cl.cls == cls]
    src = dict(zip(cl.clip_id.str.split("|").str[1], cl.source))
    vids = sys.argv[2].split(",") if len(sys.argv) > 2 else sorted(kk.vid.unique(), key=int)
    blocks = []
    for v in vids:
        fr = kk[kk.vid == v].sort_values("frame")
        picks = [fr.iloc[int(q * (len(fr) - 1))] for q in (0.1, 0.5, 0.9)]
        blocks.append(np.hstack([tile(p.key, f"{v} (src {src.get(v)}) f{p.frame}") for p in picks]
                                + [np.full((T + 16, 12, 3), 255, np.uint8)]))
    per_row = 2
    while len(blocks) % per_row: blocks.append(np.full_like(blocks[0], 255))
    sheet = np.vstack([np.hstack(blocks[i:i + per_row]) for i in range(0, len(blocks), per_row)])
    name = f"{cls}__clips" + ("" if len(sys.argv) <= 2 else "_" + sys.argv[2].replace(",", "-")[:40])
    safe_io.write_image(OUT / "a7_sheets" / f"{name}.jpg", sheet, 80)
    print(name)


if __name__ == "__main__":
    main()
