"""
s40b_our_videos_review.py — Stage 4.0 review aid for our 176 training videos.

1. automatic orientation proposal: MediaPipe Pose (static) on 3 frames per video at 0/90/180/270
   degrees clockwise; rotation with the highest mean landmark visibility. RESULT: not usable
   (150/176 videos with margin < 0.05, near-uniform choice) -> kept only as a documented negative
   result; orientation is labelled manually from the sheets
2. review sheets: 2 frames per video (25% / 75%) AS STORED, labelled with video id, resolution,
   frames, fold and share of CSV-correct frames
Outputs -> results/stage4/our_videos_orientation_auto.csv, results/stage4/sheets/ours_*.jpg
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd
import mediapipe as mp
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "stage4"
ROT = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
T, PER_ROW = 150, 12


def rot(img, r):
    return img if ROT[r] is None else cv2.rotate(img, ROT[r])


def read(p):
    return cv2.imdecode(np.fromfile(str(P.FINAL / p), np.uint8), cv2.IMREAD_COLOR)


def main():
    fr = pd.read_csv(P.P2_RESULTS / "audit" / "a1_frames.csv", encoding="utf-8-sig").drop_duplicates("filename")
    fr["frame_no"] = fr.filename.str.extract(r"_frame_(\d+)")[0].astype(int)
    pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.5)
    rows = []
    for v, g in fr.sort_values("frame_no").groupby("video"):
        picks = [g.iloc[int(q * (len(g) - 1))] for q in (0.25, 0.5, 0.75)]
        score = {}
        for r in ROT:
            s = []
            for pk in picks:
                im = rot(read(pk.used_path), r)
                res = pose.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                s.append(np.mean([l.visibility for l in res.pose_landmarks.landmark]) if res.pose_landmarks else 0.0)
            score[r] = float(np.mean(s))
        best = max(score, key=score.get)
        srt = sorted(score.values(), reverse=True)
        rows.append(dict(video=v, exercise=g.exercise.iloc[0], fold=int(g.fold.iloc[0]), frames=len(g),
                         res=f"{g.width.iloc[0]}x{g.height.iloc[0]}", frac_correct=round(g.label.mean(), 2),
                         rot_proposed=best, score_0=score[0], score_90=score[90], score_180=score[180],
                         score_270=score[270], margin=srt[0] - srt[1],
                         f25=picks[0].used_path, f75=picks[2].used_path))
    d = pd.DataFrame(rows)
    safe_io.write_csv(d, OUT / "our_videos_orientation_auto.csv")

    def tile(path, r, txt1, txt2):
        im = rot(read(path), r); h, w = im.shape[:2]; s = T / max(h, w)
        im = cv2.resize(im, (int(w * s), int(h * s)))
        c = np.full((T + 30, T, 3), 255, np.uint8); c[:im.shape[0], :im.shape[1]] = im
        cv2.putText(c, txt1, (2, T + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
        cv2.putText(c, txt2, (2, T + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 190), 1)
        return c

    for prefix in ("s", "ws", "b", "wb"):
        sub = d[d.video.str.split("_").str[0] == prefix]
        sub = sub.iloc[sub.video.str.split("_").str[1].astype(int).argsort()]
        tiles = []
        for r in sub.itertuples():          # shown AS STORED: the automatic proposal proved unreliable
            t1 = f"{r.video} {r.res} n={r.frames}"
            t2 = f"f{r.fold} correct={r.frac_correct}"
            tiles += [tile(r.f25, 0, t1, t2), tile(r.f75, 0, "", "")]
        while len(tiles) % PER_ROW: tiles.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(tiles[i:i + PER_ROW]) for i in range(0, len(tiles), PER_ROW)])
        safe_io.write_image(OUT / "sheets" / f"ours_{prefix}.jpg", sheet, 80)
    print(d.rot_proposed.value_counts().to_dict(), "| low-margin (<0.05):", int((d.margin < 0.05).sum()))
    print(pd.crosstab(d.res.str.split("x").map(lambda t: int(t[0]) > int(t[1])), d.rot_proposed))


if __name__ == "__main__":
    main()
