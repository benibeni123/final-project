"""
live_demo.py
==================================================================
Live real-time exercise form demo — webcam feed with overlaid
form-quality predictions.

Usage:
    python C:\\final_project\\scripts\\live_demo.py --exercise squat
    python C:\\final_project\\scripts\\live_demo.py --exercise bench --camera 1
    python C:\\final_project\\scripts\\live_demo.py --exercise squat --fold 2

Controls (while window is open):
    Q / ESC  — quit
    R        — toggle recording to disk  (saves live_recording_<exercise>.mp4)
    S        — save current frame as screenshot
    SPACE    — freeze / unfreeze display (inference keeps running)

How it works:
    - Main thread  : captures frames from webcam, displays at camera FPS.
    - Worker thread: runs pose extraction + model inference on the latest
                     captured frame. Updates a shared result that the main
                     thread reads for overlay.
    Because display and inference are decoupled, the window stays smooth
    (30 fps) even if inference is slower (~15-20 fps on GPU, ~2-4 fps on CPU).

Frame-by-frame model:
    Each frame is processed independently — the model has no memory of
    previous frames. The 30-frame rolling average is purely for display
    stability (prevents flickering on transition frames between reps).

GPU strongly recommended. On CPU inference will lag ~0.3-0.5 s per frame.
==================================================================
"""

import os, sys, time, threading, collections, argparse, datetime
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# ---- import shared utilities from predict_video.py ----
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from predict_video import (
    # model
    HybridModel, load_models, make_pose_vector, eval_tfm,
    # feature extraction
    crop_largest_person, extract_yolo_keypoints, calc_yolo_angles,
    extract_mediapipe_squat_features, extract_bench_features,
    # overlay helpers
    draw_border, draw_panel, draw_skeleton,
    # constants
    EX2ID, POSE_PAD, SQUAT_DIM, BENCH_DIM,
    MIN_SHOULDER_LENGTH, KEY_JOINTS, SKELETON_CONNECTIONS,
    COLOR, LABEL, MODEL_DIR, TAG, N_FOLDS,
)

import mediapipe as mp
from ultralytics import YOLO


# =========================================================
# CONFIG
# =========================================================
SMOOTH_FRAMES  = 30
WINDOW_NAME    = "Exercise Form — Live Demo"


# =========================================================
# Inference worker thread
# =========================================================
class InferenceWorker(threading.Thread):
    """
    Runs in background. Continuously processes the latest frame and
    writes results to self.result (protected by self.lock).
    """
    def __init__(self, exercise, models_stds, device,
                 mp_pose_obj, yolo_det, yolo_pose):
        super().__init__(daemon=True)
        self.exercise     = exercise
        self.models_stds  = models_stds
        self.device       = device
        self.mp_pose_obj  = mp_pose_obj
        self.yolo_det     = yolo_det
        self.yolo_pose    = yolo_pose

        self.lock         = threading.Lock()
        self._latest_frame = None
        self._frame_lock   = threading.Lock()
        self.stop_event   = threading.Event()

        self.result       = {"label": 1, "conf": 0.5,
                             "pose_ok": False, "infer_fps": 0.0}
        self._prob_buffer = collections.deque(maxlen=SMOOTH_FRAMES)
        self._infer_times = collections.deque(maxlen=20)

    def push_frame(self, frame):
        with self._frame_lock:
            self._latest_frame = frame.copy()

    def stop(self):
        self.stop_event.set()

    def run(self):
        while not self.stop_event.is_set():
            with self._frame_lock:
                frame = self._latest_frame
            if frame is None:
                time.sleep(0.005)
                continue

            t0 = time.perf_counter()
            features_dict = None
            mp_lm         = None
            crop_bbox     = None

            try:
                if self.exercise == "squat":
                    crop, crop_bbox = crop_largest_person(frame, self.yolo_det)
                    if crop is not None:
                        yolo_kpts, yolo_kn = extract_yolo_keypoints(crop, self.yolo_pose)
                        yolo_angles        = calc_yolo_angles(yolo_kn)
                        crop_rgb           = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                        mp_res             = self.mp_pose_obj.process(crop_rgb)
                        if mp_res.pose_landmarks:
                            lm       = mp_res.pose_landmarks.landmark
                            mp_feats = extract_mediapipe_squat_features(lm)
                            if mp_feats["mp_length_shoulders"] >= MIN_SHOULDER_LENGTH:
                                features_dict = {**mp_feats}
                                if yolo_kpts:   features_dict.update(yolo_kpts)
                                if yolo_angles: features_dict.update(yolo_angles)
                                mp_lm = lm
                else:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_res    = self.mp_pose_obj.process(frame_rgb)
                    if mp_res.pose_landmarks:
                        lm            = mp_res.pose_landmarks.landmark
                        features_dict = extract_bench_features(lm)
                        mp_lm         = lm
            except Exception:
                pass

            # ensemble inference
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_t   = eval_tfm(Image.fromarray(img_rgb)).unsqueeze(0).to(self.device)
            ex_t    = torch.tensor([EX2ID[self.exercise]],
                                   dtype=torch.long, device=self.device)

            logits_sum = None
            with torch.no_grad():
                for model, std in self.models_stds:
                    pose_vec = make_pose_vector(features_dict, self.exercise, std)
                    pose_t   = torch.tensor(pose_vec).unsqueeze(0).to(self.device)
                    logits   = model(img_t, pose_t, ex_t).float()
                    logits_sum = logits if logits_sum is None else logits_sum + logits

            probs = F.softmax(logits_sum / len(self.models_stds), dim=1)[0].cpu().numpy()
            pred  = int(probs.argmax())
            conf  = float(probs[pred])

            # smooth
            self._prob_buffer.append(conf if pred == 1 else 1.0 - conf)
            smooth_prob = float(np.mean(self._prob_buffer))
            smooth_pred = 1 if smooth_prob >= 0.5 else 0
            smooth_conf = smooth_prob if smooth_pred == 1 else 1.0 - smooth_prob

            elapsed = time.perf_counter() - t0
            self._infer_times.append(elapsed)
            infer_fps = 1.0 / (np.mean(self._infer_times) + 1e-9)

            with self.lock:
                self.result = {
                    "label":     smooth_pred,
                    "conf":      smooth_conf,
                    "pose_ok":   features_dict is not None,
                    "mp_lm":     mp_lm,
                    "crop_bbox": crop_bbox,
                    "infer_fps": infer_fps,
                }


# =========================================================
# HUD helpers
# =========================================================
def draw_hud(frame, result, cam_fps, recording, frozen, n_models):
    """Draw all overlays on frame in-place."""
    h, w = frame.shape[:2]
    label = result["label"]
    conf  = result["conf"]

    # border
    draw_border(frame, label, thickness=14)

    # skeleton
    if result.get("mp_lm") is not None:
        draw_skeleton(frame, result["mp_lm"], bbox=result.get("crop_bbox"))

    # bottom info panel
    draw_panel(frame, result.get("exercise", ""), label, conf,
               n_models, result["pose_ok"])

    # top bar — FPS + controls
    bar_h = 38
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    fps_str = (f"cam {cam_fps:.0f}fps  |  "
               f"infer {result['infer_fps']:.0f}fps  |  "
               f"{'[REC]' if recording else 'R=record'}  |  "
               f"{'[FROZEN]' if frozen else ''}  |  Q=quit")
    cv2.putText(frame, fps_str, (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)

    # big confidence badge top-right
    badge_txt = f"{conf*100:.0f}%"
    badge_col = COLOR[label]
    (tw, th), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_DUPLEX, 1.4, 2)
    bx = w - tw - 20
    cv2.putText(frame, badge_txt, (bx, 70),
                cv2.FONT_HERSHEY_DUPLEX, 1.4, badge_col, 2, cv2.LINE_AA)


# =========================================================
# Main
# =========================================================
def main():
    ap = argparse.ArgumentParser(description="Live exercise form demo")
    ap.add_argument("--exercise", required=True, choices=["squat", "bench"])
    ap.add_argument("--camera",   type=int, default=0,
                    help="Camera device index (default 0)")
    ap.add_argument("--fold",     type=int, default=None,
                    help="Single fold instead of ensemble (0-4)")
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--tag",       default=TAG)
    ap.add_argument("--smooth",    type=int, default=SMOOTH_FRAMES)
    ap.add_argument("--width",     type=int, default=1280)
    ap.add_argument("--height",    type=int, default=720)
    args = ap.parse_args()

    folds  = [args.fold] if args.fold is not None else list(range(N_FOLDS))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n=== live_demo.py ===")
    print(f"  exercise : {args.exercise}")
    print(f"  device   : {device}")
    print(f"  folds    : {folds}  ({'ensemble' if len(folds)>1 else 'single fold'})")
    if device.type == "cpu":
        print("  [warn] CPU mode — inference will be slow (~2-4 fps). "
              "GPU recommended for real-time.")

    # ---- models ----
    print("\nLoading checkpoints ...")
    models_stds = load_models(args.model_dir, args.tag, folds, device)

    # ---- pose tools ----
    print("Loading MediaPipe ...")
    mp_pose_obj = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    yolo_det = yolo_pose = None
    if args.exercise == "squat":
        print("Loading YOLOv8 ...")
        yolo_det  = YOLO("yolov8n.pt")
        yolo_pose = YOLO("yolov8n-pose.pt")

    # ---- camera ----
    print(f"Opening camera {args.camera} ...")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"[error] cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera resolution: {fw}x{fh}")

    # ---- inference thread ----
    worker = InferenceWorker(args.exercise, models_stds, device,
                             mp_pose_obj, yolo_det, yolo_pose)
    worker.result["exercise"] = args.exercise
    worker.start()

    # ---- display state ----
    recording = False
    writer    = None
    frozen    = False
    frozen_frame = None

    cam_times = collections.deque(maxlen=30)
    t_prev    = time.perf_counter()

    print(f"\nWindow open. Controls: Q/ESC=quit  R=record  S=screenshot  SPACE=freeze\n")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, min(fw, 1280), min(fh, 720))

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[warn] camera read failed, retrying ...")
            time.sleep(0.05)
            continue

        # camera FPS
        t_now = time.perf_counter()
        cam_times.append(t_now - t_prev)
        t_prev   = t_now
        cam_fps  = 1.0 / (np.mean(cam_times) + 1e-9)

        # push frame to inference worker (non-blocking)
        worker.push_frame(frame)

        # snapshot result (non-blocking)
        with worker.lock:
            result = dict(worker.result)
        result["exercise"] = args.exercise

        # freeze support
        if frozen and frozen_frame is not None:
            display = frozen_frame.copy()
        else:
            display = frame.copy()
            if frozen:
                frozen_frame = display.copy()

        draw_hud(display, result, cam_fps, recording, frozen, len(folds))

        # optional recording
        if recording:
            if writer is None:
                ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    f"..\\live_recording_{args.exercise}_{ts}.mp4")
                path = os.path.normpath(path)
                writer = cv2.VideoWriter(
                    path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (fw, fh))
                print(f"[REC] recording -> {path}")
            writer.write(display)

        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):          # Q / ESC
            break
        elif key == ord('r'):              # R — toggle recording
            if not recording:
                recording = True
            else:
                recording = False
                if writer:
                    writer.release(); writer = None
                    print("[REC] stopped.")
        elif key == ord('s'):              # S — screenshot
            ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                f"..\\screenshot_{args.exercise}_{ts}.png")
            path = os.path.normpath(path)
            cv2.imwrite(path, display)
            print(f"[screenshot] saved -> {path}")
        elif key == ord(' '):              # SPACE — freeze
            frozen = not frozen
            if not frozen:
                frozen_frame = None

    # ---- cleanup ----
    worker.stop()
    cap.release()
    cv2.destroyAllWindows()
    if writer:
        writer.release()
    mp_pose_obj.close()
    print("Done.")


if __name__ == "__main__":
    main()
