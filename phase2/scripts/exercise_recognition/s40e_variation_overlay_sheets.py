"""
s40e_variation_overlay_sheets.py — Stage 4.0 visual review aids (read-only):
  overlay_wb_*.jpg : every wb_* internet video with MIXED labels: up to 3 CSV-correct frames
                     (green tag) next to up to 3 CSV-wrong frames (red tag) -> do on-screen
                     check/cross marks track the per-frame label?
  variation_squat_web.jpg : squat videos that are not own landscape phone recordings
  variation_bench_own.jpg : one frame of every b_* video
  kaggle_suspects.jpg     : Kaggle clips flagged for variation (bench 47,48,52,53,55,60,61; squat 27)
Output -> results/stage4/review/
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "stage4" / "review"


def tile(img, T, txt, col=(0, 0, 0)):
    h, w = img.shape[:2]; s = T / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    c = np.full((T + 18, T, 3), 255, np.uint8); c[:img.shape[0], :img.shape[1]] = img
    cv2.putText(c, txt, (2, T + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    return c


def grid(tiles, per):
    while len(tiles) % per: tiles.append(np.full_like(tiles[0], 255))
    return np.vstack([np.hstack(tiles[i:i + per]) for i in range(0, len(tiles), per)])


def rd(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def main():
    fr = pd.read_csv(P.P2_RESULTS / "audit" / "a1_frames.csv", encoding="utf-8-sig").drop_duplicates("filename")
    fr["frame_no"] = fr.filename.str.extract(r"_frame_(\d+)")[0].astype(int)
    fr["pre"] = fr.video.str.split("_").str[0]
    fr["num"] = fr.video.str.split("_").str[1].astype(int)

    # ---- overlay investigation ----
    mixed = fr[(fr.pre == "wb")].groupby("video").label.mean()
    mixed = mixed[(mixed > 0) & (mixed < 1)].index.tolist()
    mixed = sorted(mixed, key=lambda v: int(v.split("_")[1]))
    rows = []
    for v in mixed:
        g = fr[fr.video == v].sort_values("frame_no")
        t = []
        for lab, col in ((1, (0, 140, 0)), (0, (0, 0, 200))):
            s = g[g.label == lab]
            for r in s.iloc[np.unique(np.linspace(0, len(s) - 1, min(3, len(s))).astype(int))].itertuples():
                t.append(tile(rd(P.FINAL / r.used_path), 170, f"{v} f{r.frame_no} {'C' if lab else 'W'}", col))
        while len(t) < 6: t.append(np.full_like(t[0], 255))
        rows.append(np.hstack(t))
    for i in range(0, len(rows), 8):
        safe_io.write_image(OUT / f"overlay_wb_{i // 8 + 1}.jpg", np.vstack(rows[i:i + 8]), 85)
    print("mixed-label wb videos:", len(mixed), mixed)

    # ---- squat web / non-phone videos ----
    sq = fr[(fr.pre == "s")]
    res = sq.groupby("video").apply(lambda g: (g.width.iloc[0], g.height.iloc[0]), include_groups=False)
    web = [v for v, (w, h) in res.items() if (w, h) not in ((848, 480), (480, 848), (960, 544), (3840, 2160), (640, 352))]
    web = sorted(web, key=lambda v: int(v.split("_")[1]))
    t = []
    for v in web:
        g = fr[fr.video == v].sort_values("frame_no")
        for q in (0.3, 0.7):
            r = g.iloc[int(q * (len(g) - 1))]
            t.append(tile(rd(P.FINAL / r.used_path), 190, f"{v} f{r.frame_no}"))
    safe_io.write_image(OUT / "variation_squat_web.jpg", grid(t, 10), 85)
    print("squat non-phone videos:", web)

    # ---- own bench ----
    t = []
    for v in sorted(fr[fr.pre == "b"].video.unique(), key=lambda v: int(v.split("_")[1])):
        g = fr[fr.video == v].sort_values("frame_no")
        r = g.iloc[len(g) // 2]
        t.append(tile(rd(P.FINAL / r.used_path), 170, f"{v}"))
    safe_io.write_image(OUT / "variation_bench_own.jpg", grid(t, 10), 85)

    # ---- kaggle suspects ----
    kk = pd.read_csv(P.P2_RESULTS / "audit" / "a3_kaggle_frames.csv", encoding="utf-8-sig")
    kk = kk[~kk.is_g].copy(); kk["vid"] = kk.vid.astype(str)
    t = []
    for cls, ids in (("bench press", ["47", "48", "52", "53", "55", "60", "61"]), ("squat", ["27", "25", "9"])):
        for vid in ids:
            g = kk[(kk.cls == cls) & (kk.vid == vid)].sort_values("frame")
            for q in (0.2, 0.8):
                r = g.iloc[int(q * (len(g) - 1))]
                t.append(tile(rd(P.KAGGLE_DATASET / r.key), 200, f"{cls[:5]} {vid} f{r.frame}"))
    safe_io.write_image(OUT / "kaggle_suspects.jpg", grid(t, 8), 85)


if __name__ == "__main__":
    main()
