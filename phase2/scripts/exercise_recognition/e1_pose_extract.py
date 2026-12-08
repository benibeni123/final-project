"""
e1_pose_extract.py — E1: run 3 pose pipelines on the Stage 4.1 development frames at 3 rotations
(protocol: results/pose_e1/protocol_E1.json). Read-only on images and weights.
Stores the 13 common COCO joints in PIXEL coordinates of the rotated image + confidence.
Output -> results/pose_e1/pose_<pipeline>.npz  (kp [N,3,13,3] = x,y,conf ; det [N,3] ; wh [N,3,2] ; ms [N,3])
"""
import sys, time
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd
from PIL import Image
import mediapipe as mp
from ultralytics import YOLO
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "pose_e1"
ROTS = [0, 1, 3]
MP_IDS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]     # nose, sh, el, wr, hip, knee, ankle (L,R)
YOLO_IDS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]        # same order in COCO-17
PIPES = ["MP_full", "YOLO_pose", "YOLOdet_MP_crop"]


def mp_run(pose, rgb):
    r = pose.process(rgb)
    if not r.pose_landmarks: return None
    h, w = rgb.shape[:2]
    lm = r.pose_landmarks.landmark
    return np.array([[lm[i].x * w, lm[i].y * h, lm[i].visibility] for i in MP_IDS], np.float32)


def main():
    idx = pd.read_csv(P.P2_RESULTS / "stage4_1" / "features" / "dev_index.csv", encoding="utf-8-sig")
    N = len(idx)
    det_m, pose_m = YOLO(str(P.YOLO_DET_WEIGHTS)), YOLO(str(P.YOLO_POSE_WEIGHTS))
    mp_full = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=0.5)
    mp_crop = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=0.5)
    R = {p: dict(kp=np.full((N, 3, 13, 3), np.nan, np.float32), det=np.zeros((N, 3), bool),
                 wh=np.zeros((N, 3, 2), np.int32), ms=np.zeros((N, 3), np.float32)) for p in PIPES}
    for i, key in enumerate(idx.key):
        base = Image.open(P.KAGGLE_DATASET / key).convert("RGB")
        for j, r in enumerate(ROTS):
            rgb = np.array(base.rotate(90 * r, expand=True))
            h, w = rgb.shape[:2]
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for p in PIPES: R[p]["wh"][i, j] = (w, h)
            # MP_full
            t0 = time.perf_counter(); k = mp_run(mp_full, rgb); R["MP_full"]["ms"][i, j] = (time.perf_counter() - t0) * 1e3
            if k is not None: R["MP_full"]["kp"][i, j] = k; R["MP_full"]["det"][i, j] = True
            # YOLO_pose
            t0 = time.perf_counter(); res = pose_m(bgr, verbose=False)[0]
            R["YOLO_pose"]["ms"][i, j] = (time.perf_counter() - t0) * 1e3
            if res.keypoints is not None and len(res.boxes):
                b = res.boxes.xyxy.cpu().numpy(); a = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
                kd = res.keypoints.data.cpu().numpy()[a]
                R["YOLO_pose"]["kp"][i, j] = kd[YOLO_IDS]; R["YOLO_pose"]["det"][i, j] = True
            # YOLOdet + MP on crop (original squat pipeline logic)
            t0 = time.perf_counter(); res = det_m(bgr, classes=[0], verbose=False)[0]
            k = None
            if len(res.boxes):
                b = res.boxes.xyxy.cpu().numpy(); x1, y1, x2, y2 = b[np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))].astype(int)
                x1p, y1p, x2p, y2p = max(0, x1 - 30), max(0, y1 - 30), min(w, x2 + 30), min(h, y2 + 30)
                k = mp_run(mp_crop, np.ascontiguousarray(rgb[y1p:y2p, x1p:x2p]))
                if k is not None: k[:, 0] += x1p; k[:, 1] += y1p
            R["YOLOdet_MP_crop"]["ms"][i, j] = (time.perf_counter() - t0) * 1e3
            if k is not None: R["YOLOdet_MP_crop"]["kp"][i, j] = k; R["YOLOdet_MP_crop"]["det"][i, j] = True
        if i % 500 == 0: print(i, N, flush=True)
    for p in PIPES:
        with safe_io.open_write(OUT / f"pose_{p}.npz", "wb") as f:
            np.savez_compressed(f, **R[p])
    print("done")


if __name__ == "__main__":
    main()
