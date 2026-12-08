"""
exercise_router.py — automatic exercise recognition + routing to the ORIGINAL HybridModel (unchanged).

  video/webcam -> orientation -> YOLOv8n-Pose (tracked person, ~3 Hz) -> 9-sample windows ->
  pose recognizer (SQUAT / BENCH / OTHER / UNKNOWN) -> video-level decision (offline) or hysteresis
  (live) -> SQUAT/BENCH only: original form model (5-fold ensemble, predict_video.py feature
  extraction + inference, hash-verified checkpoints, weights untouched) -> annotated output in phase2.

Usage:
  python exercise_router.py --video path\\to\\clip.mp4 [--rotate auto|0|90|180|270] [--orient-fallback pose]
                            [--no-form] [--form-stride 1] [--out-name demo1]
  python exercise_router.py --live 0 [--record]                     (webcam)
  python exercise_router.py --live path\\to\\clip.mp4 --headless --record --out-name sim   (live logic on a file)
Outputs (only inside phase2\\results\\demo\\): <name>_routed.mp4, <name>_summary.json
Exercise-recognition confidence is NOT a form score; the form output is EXPERIMENTAL.
"""
import argparse, collections, json, pickle, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, torch
from ultralytics import YOLO
from common import paths as P, safe_io
from common.video_orientation import read_rotation
from recognition.rec_features import window_features, yolo_to13, usable_mask
from recognition.r1_train_recognizer import decide

DEMO = P.P2_RESULTS / "demo"
REC = P.P2_MODELS / "exercise_recognition" / "recognizer_v1.pkl"
REC_HZ, WIN, STEP = 3.0, 9, 3                    # samples/s, window length, window step (samples)
LOCK_N = 3                                        # live hysteresis: consecutive windows to lock/unlock
MAX_SPAN = 30                                     # max samples (~10 s) covered by one window of usable frames
ROT_CV = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
COL = {"SQUAT": (60, 170, 60), "BENCH": (200, 120, 40), "OTHER": (128, 128, 128), "UNKNOWN": (40, 40, 200)}


# ---------------------------------------------------------------- orientation
class OrientedVideo:
    """Decoded frames upright. Uses OpenCV auto-orientation (validated 4/4 on synthetic MP4s) and
    verifies it against the container display matrix so rotation is never applied twice."""

    def __init__(self, path, rotate="auto"):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        self.cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        if not self.cap.isOpened(): raise IOError(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.meta_cv = self.cap.get(cv2.CAP_PROP_ORIENTATION_META)
        try: self.meta_file = read_rotation(path)["rotation_cw"] if Path(path).suffix.lower() in (".mp4", ".mov", ".m4v") else None
        except Exception: self.meta_file = None
        raw = cv2.VideoCapture(self.path); raw.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        ok_r, fr_raw = raw.read(); raw.release()
        self.extra = 0
        if rotate != "auto":
            self.extra = int(rotate); self.mode = f"manual {rotate} deg (on top of decoder output)"
        else:
            self.mode = "decoder auto-orientation"
            if self.meta_file in (90, 270) and ok_r:
                ok_d, fr_dec = self._peek()
                if ok_d and fr_dec.shape[:2] == fr_raw.shape[:2]:   # decoder ignored the matrix -> apply once
                    self.extra = self.meta_file; self.mode = f"manual {self.meta_file} deg (decoder ignored metadata)"
            elif self.meta_file == 180 and self.meta_cv != 180:
                self.extra = 180; self.mode = "manual 180 deg (decoder ignored metadata)"

    def _peek(self):
        pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES); ok, fr = self.cap.read()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, pos); return ok, fr

    def read(self):
        ok, fr = self.cap.read()
        if ok and self.extra: fr = cv2.rotate(fr, ROT_CV[self.extra])
        return ok, fr

    def info(self):
        return {"fps": self.fps, "frames": self.n, "opencv_orientation_meta": self.meta_cv,
                "container_rotation_cw": self.meta_file, "applied": self.mode}


def pose_orientation_fallback(frames, pose_model):
    """No-metadata fallback (documented ~2/3 accuracy on development data): rotation with the most
    usable-pose frames over the given frames."""
    best, best_s = 0, -1
    for r in (0, 90, 180, 270):
        s = 0
        for f in frames:
            im = f if r == 0 else cv2.rotate(f, ROT_CV[r])
            res = pose_model(im, verbose=False)[0]
            if res.keypoints is not None and len(res.boxes):
                b = res.boxes.xyxy.cpu().numpy(); a = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
                s += int(usable_mask(yolo_to13(res.keypoints.data.cpu().numpy()[a])[None])[0])
        if s > best_s: best, best_s = r, s
    return best


# ---------------------------------------------------------------- person tracking + pose
class PoseTracker:
    def __init__(self, model):
        self.m, self.prev = model, None

    @staticmethod
    def _iou(a, b):
        x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        i = max(0, x2 - x1) * max(0, y2 - y1)
        return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-6)

    def __call__(self, frame):
        res = self.m(frame, verbose=False)[0]
        if res.keypoints is None or not len(res.boxes): return np.full((13, 3), np.nan, np.float32), None
        b = res.boxes.xyxy.cpu().numpy(); area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        if self.prev is not None:
            iou = np.array([self._iou(x, self.prev) for x in b])
            a = int(np.argmax(iou)) if iou.max() > 0.3 else int(np.argmax(area))
        else:
            a = int(np.argmax(area))
        self.prev = b[a]
        return yolo_to13(res.keypoints.data.cpu().numpy()[a]), b[a]


# ---------------------------------------------------------------- recognizer
class Recognizer:
    def __init__(self):
        blob = pickle.loads(REC.read_bytes())
        self.m, self.med, self.cols, self.tau, self.vetoes = blob["model"], blob["medians"], blob["cols"], blob["tau"], blob["vetoes"]
        cl = list(self.m.classes_); self.i_sq, self.i_bn = cl.index("back_squat"), cl.index("flat_bench")

    def window(self, kp_seq):
        import pandas as pd
        row = window_features(np.stack(kp_seq))
        t = pd.DataFrame([row])
        for c in self.cols:
            if c not in t: t[c] = np.nan
        x = t[self.cols].fillna(pd.Series(self.med)).fillna(0).values
        p = self.m.predict_proba(x)[0]
        lab = decide(np.array([p[self.i_sq]]), np.array([p[self.i_bn]]), t, self.tau, self.vetoes)[0]
        return lab, float(p[self.i_sq]), float(p[self.i_bn]), row["n_reliable"]


def video_decision(labels):
    """offline: majority over decisive windows; needs >= 2 decisive windows and >= 60% agreement."""
    dec = [l for l in labels if l != "UNKNOWN"]
    if len(dec) < 2: return "UNKNOWN", 0.0
    c = collections.Counter(dec); lab, n = c.most_common(1)[0]
    share = n / len(dec)
    return (lab if share >= 0.6 else "UNKNOWN"), share


class Hysteresis:
    def __init__(self): self.state, self.cand, self.cnt = "UNKNOWN", None, 0

    def update(self, lab):
        if lab == self.state: self.cand, self.cnt = None, 0; return self.state
        self.cnt = self.cnt + 1 if lab == self.cand else 1; self.cand = lab
        if self.cnt >= LOCK_N: self.state, self.cand, self.cnt = lab, None, 0
        return self.state


# ---------------------------------------------------------------- original form model (unchanged)
class FormModel:
    """predict_video.py feature extraction + inference, checkpoints loaded hash-verified (strict)."""

    def __init__(self, device):
        sys.path.insert(0, str(P.PO_SCRIPTS))
        import predict_video as pv                          # import-safe (verified Stage 0/1)
        import mediapipe as mp
        from common.hybrid_model import load_fold
        self.pv, self.device = pv, device
        self.models = []
        for k in range(5):
            model, meta, _ = load_fold(k, device)
            st = meta["pose_standardizer"]
            self.models.append((model, {"sq_mu": np.array(st["sq_mu"], np.float32), "sq_sd": np.array(st["sq_sd"], np.float32),
                                        "bn_mu": np.array(st["bn_mu"], np.float32), "bn_sd": np.array(st["bn_sd"], np.float32),
                                        "squat_cols": st["squat_cols"], "bench_cols": st["bench_cols"]}))
        self.mp_pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, enable_segmentation=False,
                                              min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.det, self.kp = YOLO(str(P.YOLO_DET_WEIGHTS)), YOLO(str(P.YOLO_POSE_WEIGHTS))
        self.buf = collections.deque(maxlen=pv.SMOOTH_FRAMES)

    def __call__(self, frame, exercise):
        pv, feats = self.pv, None
        try:
            if exercise == "squat":
                crop, _ = pv.crop_largest_person(frame, self.det)
                if crop is not None:
                    yk, ykn = pv.extract_yolo_keypoints(crop, self.kp); ya = pv.calc_yolo_angles(ykn)
                    r = self.mp_pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    if r.pose_landmarks:
                        f = pv.extract_mediapipe_squat_features(r.pose_landmarks.landmark)
                        if f["mp_length_shoulders"] >= pv.MIN_SHOULDER_LENGTH:
                            feats = {**f, **(yk or {}), **(ya or {})}
            else:
                r = self.mp_pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if r.pose_landmarks: feats = pv.extract_bench_features(r.pose_landmarks.landmark)
        except Exception:
            feats = None
        pred, conf = pv.infer(frame, exercise, feats, self.models, self.device)
        self.last_raw = float(conf if pred == 1 else 1 - conf)     # this frame's ensemble P(correct), unsmoothed
        self.buf.append(self.last_raw)
        p = float(np.mean(self.buf))
        return p, feats is not None

    def reset(self): self.buf.clear()


# ---------------------------------------------------------------- drawing
def draw(frame, ex_state, ex_conf, form_p, pose_ok):
    h, w = frame.shape[:2]; c = COL[ex_state]
    cv2.rectangle(frame, (0, 0), (w, 56), (25, 25, 25), -1)
    cv2.putText(frame, f"EXERCISE: {ex_state}", (12, 24), cv2.FONT_HERSHEY_DUPLEX, 0.7, c, 2, cv2.LINE_AA)
    cv2.putText(frame, f"recognition window agreement {ex_conf:.0%}  (not a form score)", (12, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    if form_p is not None:
        lab = "CORRECT" if form_p >= 0.5 else "INCORRECT"
        fc = (50, 200, 50) if form_p >= 0.5 else (50, 50, 220)
        cv2.rectangle(frame, (0, h - 46), (w, h), (25, 25, 25), -1)
        cv2.putText(frame, f"FORM (EXPERIMENTAL): {lab}  P(correct)={form_p:.2f}  {'pose+img' if pose_ok else 'img only'}",
                    (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, fc, 2, cv2.LINE_AA)
    elif ex_state in ("OTHER", "UNKNOWN"):
        cv2.putText(frame, "no form assessment", (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------- offline video
def run_video(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vid = OrientedVideo(args.video, args.rotate)
    pose_model = YOLO(str(P.YOLO_POSE_WEIGHTS)); rec = Recognizer()
    stride = max(1, int(round(vid.fps / REC_HZ)))
    frames_cache = []
    if args.orient_fallback == "pose" and vid.meta_file in (None, 0) and args.rotate == "auto":
        cap = OrientedVideo(args.video); fs = []
        for i in range(int(vid.fps * 3)):
            ok, f = cap.read()
            if not ok: break
            if i % stride == 0: fs.append(f)
        r = pose_orientation_fallback(fs[:9], pose_model)
        if r: vid = OrientedVideo(args.video, str(r)); vid.mode += " [pose fallback, ~2/3 accurate]"
    # ---- pass 1: recognition ----
    trk = PoseTracker(pose_model); kps, t_pose, i = [], [], 0
    while True:
        ok, f = vid.read()
        if not ok: break
        if i % stride == 0:
            t0 = time.perf_counter(); kp, _ = trk(f); t_pose.append(time.perf_counter() - t0); kps.append(kp)
        i += 1
    n_frames = i
    # windows are built from USABLE pose samples only (features are computed on usable frames anyway),
    # spanning at most MAX_SPAN samples; if the video yields < 2 such windows, one whole-video window
    usable = [i for i, k in enumerate(kps) if not np.isnan(k[0, 2]) and usable_mask(np.nan_to_num(k)[None])[0]]
    wins, t_rec = [], []
    for s in range(0, max(0, len(usable) - WIN + 1), STEP):
        ids = usable[s:s + WIN]
        if ids[-1] - ids[0] > MAX_SPAN: continue
        t0 = time.perf_counter(); lab, psq, pbn, nrel = rec.window([kps[i] for i in ids]); t_rec.append(time.perf_counter() - t0)
        wins.append(dict(start_frame=ids[0] * stride, end_frame=ids[-1] * stride, label=lab, p_squat=psq, p_bench=pbn, usable=nrel))
    if len(wins) < 2 and len(usable) >= 3:
        lab, psq, pbn, nrel = rec.window([kps[i] for i in usable])
        wins = [dict(start_frame=usable[0] * stride, end_frame=usable[-1] * stride, label=lab, p_squat=psq,
                     p_bench=pbn, usable=nrel, whole_video=True)] * 2
    decision, share = video_decision([w["label"] for w in wins])
    first_lock = next((w["end_frame"] for w in wins if w["label"] == decision), None) if decision not in ("UNKNOWN",) else None
    # ---- pass 2: form + annotation ----
    name = args.out_name or Path(args.video).stem
    out_mp4 = safe_io.guard(DEMO / f"{name}_routed.mp4"); safe_io.makedirs(DEMO)
    vid2 = OrientedVideo(args.video, vid.mode.split()[1] if vid.mode.startswith("manual") else "auto")
    ok, f0 = vid2.read(); h, w = f0.shape[:2]
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), vid.fps, (w, h))
    form = FormModel(device) if (decision in ("SQUAT", "BENCH") and not args.no_form) else None
    ex = {"SQUAT": "squat", "BENCH": "bench"}.get(decision)
    form_ps, t_form, last_p, last_ok, i, f = [], [], None, False, 0, f0
    while ok:
        if form is not None and i % args.form_stride == 0:
            t0 = time.perf_counter(); last_p, last_ok = form(f, ex); t_form.append(time.perf_counter() - t0); form_ps.append(last_p)
        writer.write(draw(f, decision, share, last_p if form is not None else None, last_ok))
        ok, f = vid2.read(); i += 1
    writer.release()
    summary = {"video": str(args.video), "orientation": vid.info(), "recognition_rate_hz": vid.fps / stride,
               "samples": len(kps), "windows": len(wins), "window_labels": dict(collections.Counter(w["label"] for w in wins)),
               "decision": decision, "window_agreement": share, "decision_after_frame": first_lock,
               "decision_after_seconds": None if first_lock is None else round(first_lock / vid.fps, 2),
               "form_model": None if form is None else {"exercise": ex, "mean_p_correct": float(np.mean(form_ps)),
                                                        "share_frames_correct": float(np.mean(np.array(form_ps) >= 0.5)),
                                                        "note": "EXPERIMENTAL original HybridModel output (5-fold ensemble)"},
               "latency_ms": {"pose_per_sample": round(1000 * float(np.median(t_pose)), 1) if t_pose else None,
                              "recognizer_per_window": round(1000 * float(np.median(t_rec)), 2) if t_rec else None,
                              "form_per_frame": round(1000 * float(np.median(t_form)), 1) if t_form else None},
               "frames": n_frames, "output_video": str(out_mp4), "windows_detail": wins}
    safe_io.write_json(DEMO / f"{name}_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "windows_detail"}, indent=1))
    return summary


# ---------------------------------------------------------------- live webcam
def run_webcam(args):
    """live mode: camera index (e.g. 0) or a video path to simulate a live stream (--headless: no window)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src = int(args.live) if str(args.live).isdigit() else str(args.live)
    cap = cv2.VideoCapture(src); cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened(): sys.exit(f"[error] live source not available: {src}")
    t_frame, states = [], []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; stride = max(1, int(round(fps / REC_HZ)))
    trk, rec, hys = PoseTracker(YOLO(str(P.YOLO_POSE_WEIGHTS))), Recognizer(), Hysteresis()
    form = None if args.no_form else FormModel(device)
    kps, i, writer, last_lab, form_p, pose_ok = collections.deque(maxlen=WIN), 0, None, "UNKNOWN", None, False
    agree = collections.deque(maxlen=LOCK_N)
    while True:
        ok, f = cap.read()
        if not ok: break
        t0 = time.perf_counter()
        if i % stride == 0:
            kp, _ = trk(f)
            if not np.isnan(kp[0, 2]) and usable_mask(np.nan_to_num(kp)[None])[0]:
                kps.append(kp); pose_ok = True                      # live window = last WIN usable samples
            else:
                pose_ok = False
            if len(kps) == WIN and (i // stride) % STEP == 0:
                lab, *_ = rec.window(list(kps)); agree.append(lab)
                state = hys.update(lab)
                if state != last_lab and form is not None: form.reset()
                last_lab = state
        ex = {"SQUAT": "squat", "BENCH": "bench"}.get(last_lab)
        if form is None or not ex:
            form_p = None
        elif i % args.form_stride == 0 or form_p is None:          # original model is ~220 ms/frame
            form_p = form(f, ex)[0]
        share = (sum(a == last_lab for a in agree) / len(agree)) if agree else 0.0
        out = draw(f, last_lab, share, form_p, pose_ok)
        t_frame.append(time.perf_counter() - t0); states.append(last_lab)
        if args.record:
            if writer is None:
                safe_io.makedirs(DEMO)
                writer = cv2.VideoWriter(str(safe_io.guard(DEMO / f"live_{args.out_name or time.strftime('%Y%m%d_%H%M%S')}.mp4")),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
            writer.write(out)
        if not args.headless:
            cv2.imshow("exercise router (q to quit)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
        i += 1
    cap.release()
    if not args.headless: cv2.destroyAllWindows()
    if writer is not None: writer.release()
    first = {s: next((k for k, x in enumerate(states) if x == s), None) for s in ("SQUAT", "BENCH", "OTHER")}
    res = {"source": str(src), "frames": i, "fps": fps, "frame_ms_median": round(1000 * float(np.median(t_frame)), 1),
           "frame_ms_p95": round(1000 * float(np.percentile(t_frame, 95)), 1),
           "state_share": {s: round(states.count(s) / max(1, len(states)), 3) for s in ("SQUAT", "BENCH", "OTHER", "UNKNOWN")},
           "first_frame_in_state": first}
    if args.out_name: safe_io.write_json(DEMO / f"live_{args.out_name}_summary.json", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--video"); g.add_argument("--live", help="camera index (0) or a video path to simulate live")
    ap.add_argument("--rotate", default="auto", choices=["auto", "0", "90", "180", "270"])
    ap.add_argument("--orient-fallback", default="none", choices=["none", "pose"])
    ap.add_argument("--no-form", action="store_true"); ap.add_argument("--form-stride", type=int, default=1)
    ap.add_argument("--record", action="store_true"); ap.add_argument("--headless", action="store_true")
    ap.add_argument("--out-name", default=None)
    a = ap.parse_args()
    run_video(a) if a.video else run_webcam(a)
