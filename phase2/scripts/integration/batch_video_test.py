"""
batch_video_test.py — full system test on every video of an input folder, with visual documentation.

  video -> orientation -> YOLOv8n-Pose (tracked, ~3 Hz) -> recognizer windows (9 usable samples, step 3)
  -> hysteresis segmentation (lock after 3 consistent windows; >= 3 s without usable pose -> UNKNOWN event)
  -> SQUAT/BENCH confirmed: original HybridModel head (5-fold ensemble, weights untouched) every frame
  -> annotated H.264 video, frame_predictions.csv, exercise_segments.csv, charts, gallery, HTML reports.

Inputs are read-only; every output goes to phase2/results/video_test/TEST_RUN_NNN/ (never overwritten).
The input videos are an EXTERNAL demonstration set: never used for training / tuning.
Usage: python batch_video_test.py [--input C:\\final_project\\video_test] [--form-stride 1]
"""
import argparse, csv, datetime as dt, hashlib, html, json, os, platform, sys, time, traceback
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO
from common import paths as P, safe_io, plot_style as S
from recognition.rec_features import usable_mask, KEY
from integration.exercise_router import (OrientedVideo, PoseTracker, Recognizer, FormModel, Hysteresis,
                                         REC, REC_HZ, WIN, STEP, MAX_SPAN, LOCK_N)

ROOT = P.P2_RESULTS / "video_test"
EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")
NO_POSE_RESET = 9                      # samples (~3 s) without usable pose -> UNKNOWN window event
YELLOW, GREEN, RED, SKEL = (0, 215, 255), (60, 200, 60), (50, 50, 230), (235, 235, 210)
EX_COL = {"SQUAT": (60, 170, 60), "BENCH": (210, 140, 40), "OTHER": YELLOW, "UNKNOWN": YELLOW}
BONES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (1, 7), (2, 8), (7, 8), (7, 9), (9, 11), (8, 10), (10, 12)]
HEAD = {"SQUAT": "squat", "BENCH": "bench"}


# ------------------------------------------------------------------ drawing
def put(img, text, org, scale, color, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def annotate(frame, st):
    h, w = frame.shape[:2]; s = max(0.5, min(w, h) / 900); lh = int(30 * s)
    if st["kp"] is not None:
        k = st["kp"]; ok = np.nan_to_num(k[:, 2]) >= 0.5
        for a, b in BONES:
            if ok[a] and ok[b]:
                cv2.line(frame, tuple(map(int, k[a, :2])), tuple(map(int, k[b, :2])), SKEL, max(1, int(2 * s)), cv2.LINE_AA)
        for j in range(13):
            if ok[j]: cv2.circle(frame, tuple(map(int, k[j, :2])), max(2, int(4 * s)), SKEL, -1, cv2.LINE_AA)
    bar = 3 * lh + 10
    ov = frame.copy(); cv2.rectangle(ov, (0, 0), (w, bar), (20, 20, 20), -1); cv2.addWeighted(ov, 0.7, frame, 0.3, 0, frame)
    ex = st["state"]; conf = st["rec_conf"]
    put(frame, f"EXERCISE: {ex}  [{'CONFIRMED' if st['confirmed'] else 'PROVISIONAL'}]"
               + (f"  candidate: {st['provisional']}" if st["provisional"] not in (None, ex) else ""),
        (10, lh), 0.8 * s, EX_COL[ex], max(1, int(2 * s)))
    put(frame, f"recognition conf {conf:.2f} (not a form score) | segment {st['segment']} | routing: {st['routing']}"
        if conf is not None else f"recognition: waiting for evidence | segment {st['segment']} | routing: {st['routing']}",
        (10, 2 * lh), 0.55 * s, (220, 220, 220))
    put(frame, f"t={st['t']:.1f}s  pose: {st['pose_status']}  tracking: {st['track_status']}", (10, 3 * lh), 0.55 * s, (220, 220, 220))
    ov = frame.copy(); cv2.rectangle(ov, (0, h - lh - 14), (w, h), (20, 20, 20), -1); cv2.addWeighted(ov, 0.7, frame, 0.3, 0, frame)
    if st["form_p"] is not None:
        good = st["form_p"] >= 0.5
        put(frame, f"FORM (EXPERIMENTAL, original HybridModel {st['head']} head): {'CORRECT' if good else 'WRONG'}  "
                   f"P(correct)={st['form_p']:.2f}", (10, h - 12), 0.6 * s, GREEN if good else RED, max(1, int(2 * s)))
    else:
        put(frame, "FORM: NOT ASSESSED", (10, h - 12), 0.6 * s, YELLOW, max(1, int(2 * s)))
    return frame


# ------------------------------------------------------------------ one video
def process(path, out_dir, models, args):
    rec, form, pose_model = models
    t_start = time.perf_counter()
    vid = OrientedVideo(path); fps = vid.fps; stride = max(1, int(round(fps / REC_HZ)))
    ok, f = vid.read()
    if not ok: raise IOError("no decodable frame")
    h, w = f.shape[:2]
    out_mp4 = safe_io.guard(out_dir / "annotated.mp4")
    wr = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    codec = "H.264 (avc1)"
    if not wr.isOpened():
        wr = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)); codec = "MPEG-4 (mp4v)"
    trk, hys = PoseTracker(pose_model), Hysteresis()
    form.reset()
    buf, last_usable, n_since_win, last_event_sample = [], -10**9, 0, -10**9
    seg, state_prev, rows, windows = 1, "UNKNOWN", [], []
    cur = dict(kp=None, rec_conf=None, provisional=None, pose_status="not run yet", track_status="-", form_p=None, head="-")
    i, sample = 0, -1
    while ok:
        t0 = time.perf_counter(); r = {"file": Path(path).name, "frame": i, "t_sec": round(i / fps, 3), "warnings": ""}
        win_ev = None
        if i % stride == 0:
            sample += 1
            tp = time.perf_counter(); kp, box = trk(f); r["ms_pose"] = round(1000 * (time.perf_counter() - tp), 1)
            det = not np.isnan(kp[0, 2]); nkey = int((np.nan_to_num(kp[KEY, 2]) >= 0.5).sum()) if det else 0
            use = det and nkey >= 6
            r.update(pose_run=1, pose_detected=int(det), pose_key_joints_ok=nkey, pose_usable=int(use))
            cur["kp"] = kp if det else None
            cur["pose_status"] = "usable" if use else ("unreliable" if det else "no person")
            cur["track_status"] = "tracking" if det else "lost"
            if not det: r["warnings"] += "no_person;"
            elif not use: r["warnings"] += "pose_unreliable;"
            if use:
                buf.append((sample, kp)); last_usable = sample; n_since_win += 1
                buf = [b for b in buf if sample - b[0] <= MAX_SPAN]
                if len(buf) >= WIN and n_since_win >= STEP:
                    tr = time.perf_counter(); lab, psq, pbn, nrel = rec.window([b[1] for b in buf[-WIN:]])
                    r["ms_recognizer"] = round(1000 * (time.perf_counter() - tr), 1)
                    pot = max(0.0, 1 - psq - pbn)
                    win_ev = dict(label=lab, p_squat=psq, p_bench=pbn, p_other=pot,
                                  conf={"SQUAT": psq, "BENCH": pbn}.get(lab, pot if lab == "OTHER" else None))
                    n_since_win = 0; last_event_sample = sample
            elif sample - last_usable >= NO_POSE_RESET and sample - last_event_sample >= STEP:
                win_ev = dict(label="UNKNOWN", p_squat=None, p_bench=None, p_other=None, conf=None, reason="no usable pose >= 3 s")
                last_event_sample = sample; buf = []
        if win_ev is not None:
            state = hys.update(win_ev["label"])
            r.update(window_computed=1, window_label=win_ev["label"], p_squat=win_ev["p_squat"], p_bench=win_ev["p_bench"],
                     p_other=win_ev["p_other"])
            cur["provisional"] = win_ev["label"]; cur["rec_conf"] = win_ev["conf"]
            windows.append(dict(t=i / fps, frame=i, **{k: v for k, v in win_ev.items()}, state_after=state))
            if state != state_prev:
                seg += 1; form.reset(); cur["form_p"] = None; state_prev = state
        state = hys.state
        cur.update(state=state, confirmed=(hys.cand is None), t=i / fps, segment=seg)
        cur["routing"] = f"-> {HEAD[state]} head" if state in HEAD else "no form assessment"
        r.update(exercise_state=state, label_stable=int(hys.cand is None), candidate_label=hys.cand or "",
                 candidate_count=hys.cnt, segment_id=seg, routing=cur["routing"])
        if state in HEAD and i % args.form_stride == 0:
            tf = time.perf_counter(); p_s, pose_ok = form(f, HEAD[state]); r["ms_form"] = round(1000 * (time.perf_counter() - tf), 1)
            cur["form_p"], cur["head"] = p_s, HEAD[state]
            r.update(form_executed=1, form_head=HEAD[state], form_p_raw=round(form.last_raw, 5), form_p_smoothed=round(p_s, 5),
                     form_pred="CORRECT" if p_s >= 0.5 else "WRONG", form_smoothing_n=len(form.buf), form_pose_features=int(pose_ok))
        elif state not in HEAD:
            cur["form_p"] = None
            r.update(form_executed=0, form_pred="NOT_ASSESSED")
        else:
            r.update(form_executed=0, form_pred="CARRIED_FORWARD")       # stride > 1: display only, not logged as measurement
        wr.write(annotate(f, cur))
        r["ms_frame_total"] = round(1000 * (time.perf_counter() - t0), 1)
        rows.append(r); ok, f = vid.read(); i += 1
    wr.release()
    return pd.DataFrame(rows), pd.DataFrame(windows), {"fps": fps, "frames": i, "duration_s": i / fps, "width": w, "height": h,
                                                     "orientation": vid.info(), "codec": codec, "stride": stride,
                                                     "wall_s": time.perf_counter() - t_start}


# ------------------------------------------------------------------ segments, charts, gallery
def segments(F, W, fps):
    out = []
    for sid, g in F.groupby("segment_id"):
        ex = g.exercise_state.iloc[0]; t0, t1 = g.t_sec.min(), g.t_sec.max() + 1 / fps
        ww = W[(W.frame >= g.frame.min()) & (W.frame <= g.frame.max())] if len(W) else W
        fm = g[g.get("form_executed", pd.Series(0, index=g.index)) == 1] if "form_executed" in g else g.iloc[0:0]
        raw = fm.form_p_raw.dropna() if len(fm) else pd.Series(dtype=float)
        sm = fm.form_p_smoothed.dropna() if len(fm) else pd.Series(dtype=float)
        assessed = ex in HEAD and len(raw) > 0
        out.append(dict(segment_id=sid, start_s=round(t0, 2), end_s=round(t1, 2), duration_s=round(t1 - t0, 2), exercise=ex,
                        mean_recognition_conf=round(float(ww.conf.dropna().mean()), 3) if len(ww) and ww.conf.notna().any() else None,
                        recognition_windows=len(ww),
                        form_assessed_frames=int(len(raw)) if assessed else "NOT_ASSESSED",
                        mean_form_p_raw=round(float(raw.mean()), 3) if assessed else "NOT_ASSESSED",
                        std_form_p_raw=round(float(raw.std(ddof=0)), 3) if assessed else "NOT_ASSESSED",
                        pct_correct_smoothed=round(100 * float((sm >= .5).mean()), 1) if assessed else "NOT_ASSESSED",
                        pct_wrong_smoothed=round(100 * float((sm < .5).mean()), 1) if assessed else "NOT_ASSESSED",
                        pct_uncertain_windows=round(100 * float(((ww.label == "UNKNOWN") | (ww.label != ex)).mean()), 1) if len(ww) else None))
    return pd.DataFrame(out)


STATE_COL = {"SQUAT": S.S3, "BENCH": S.S1, "OTHER": "#eda100", "UNKNOWN": "#c3c2b7"}


def charts(F, W, SG, out_dir, title):
    S.apply()
    dur = F.t_sec.max() + 1e-6
    fig, axs = plt.subplots(4, 1, figsize=(11, 6.6), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1.3, 0.6]})
    for r in SG.itertuples():
        axs[0].axvspan(r.start_s, r.end_s, color=STATE_COL[r.exercise], alpha=0.9, lw=0)
        axs[0].text((r.start_s + r.end_s) / 2, 0.5, r.exercise, ha="center", va="center", fontsize=7, color=S.INK)
    axs[0].set_yticks([]); axs[0].set_title("Confirmed exercise segments (hysteresis)", loc="left")
    if len(W):
        for lab, y in (("SQUAT", 3), ("BENCH", 2), ("OTHER", 1), ("UNKNOWN", 0)):
            ww = W[W.label == lab]; axs[1].scatter(ww.t, np.full(len(ww), y), s=14, color=STATE_COL[lab], zorder=3)
    axs[1].set_yticks([0, 1, 2, 3], ["UNKNOWN", "OTHER", "BENCH", "SQUAT"]); axs[1].set_ylim(-0.5, 3.5)
    axs[1].set_title("Measured recognition windows (provisional labels)", loc="left")
    fm = F[F.get("form_executed", 0) == 1] if "form_executed" in F else F.iloc[0:0]
    for r in SG.itertuples():
        if r.exercise in HEAD: axs[2].axvspan(r.start_s, r.end_s, color="#eef4fb", lw=0)
    if len(fm):
        axs[2].scatter(fm.t_sec, fm.form_p_raw, s=4, color=S.MUTED, label="raw per-frame (measured)")
        axs[2].plot(fm.t_sec, fm.form_p_smoothed, color=S.S1, lw=1.5, label="smoothed (30 frames)")
        axs[2].legend(loc="lower left", fontsize=7)
    axs[2].axhline(0.5, color=S.AXIS, lw=1); axs[2].set_ylim(-0.03, 1.03); axs[2].set_ylabel("P(correct)")
    axs[2].set_title("Original HybridModel form output (shaded = model active) - EXPERIMENTAL", loc="left")
    pr = F[F.get("pose_run", 0) == 1] if "pose_run" in F else F.iloc[0:0]
    if len(pr):
        axs[3].scatter(pr.t_sec, np.zeros(len(pr)), s=8, c=[S.S3 if u else (S.S2 if d else "#d03b3b")
                                                            for u, d in zip(pr.pose_usable, pr.pose_detected)])
    axs[3].set_yticks([]); axs[3].set_title("Pose samples: green usable / orange unreliable / red no person", loc="left")
    axs[3].set_xlabel("video time (s)"); axs[3].set_xlim(0, dur)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10); fig.tight_layout()
    S.save(fig, safe_io, out_dir / "timeline")
    fig, ax = plt.subplots(figsize=(11, 3.2))
    if len(W) and W.p_squat.notna().any():
        m = W[W.p_squat.notna()]
        ax.plot(m.t, m.p_squat, "-o", ms=3, color=S.S3, label="P(squat)"); ax.plot(m.t, m.p_bench, "-o", ms=3, color=S.S1, label="P(bench)")
        ax.plot(m.t, m.p_other, "-o", ms=3, color="#eda100", label="P(other)")
        ax.legend(loc="upper right", fontsize=7)
    ax.set_ylim(-0.03, 1.03); ax.set_xlim(0, dur); ax.set_xlabel("video time (s)"); ax.set_ylabel("recognizer probability")
    ax.set_title("Recognition probabilities per measured window (points = measurements only)", loc="left")
    S.save(fig, safe_io, out_dir / "confidence_plot")
    has_form = len(fm) > 0
    if has_form:
        fig, ax = plt.subplots(figsize=(11, 3.2))
        ax.scatter(fm.t_sec, fm.form_p_raw, s=4, color=S.MUTED, label="raw per-frame")
        ax.plot(fm.t_sec, fm.form_p_smoothed, color=S.S1, lw=1.5, label="smoothed")
        ax.axhline(0.5, color=S.AXIS, lw=1); ax.set_ylim(-0.03, 1.03); ax.set_xlim(0, dur)
        ax.set_xlabel("video time (s)"); ax.set_ylabel("P(correct)"); ax.legend(loc="lower left", fontsize=7)
        ax.set_title("Form assessment (EXPERIMENTAL) - original HybridModel, 5-fold ensemble", loc="left")
        S.save(fig, safe_io, out_dir / "form_scores")
    return has_form


def gallery(F, W, out_dir):
    picks = {}
    if len(W) and W.conf.notna().any():
        m = W[W.conf.notna()]
        picks["high recognition confidence"] = int(m.loc[m.conf.idxmax(), "frame"])
        picks["low recognition confidence"] = int(m.loc[m.conf.idxmin(), "frame"])
    if "form_executed" in F and (F.form_executed == 1).any():
        fm = F[F.form_executed == 1]
        picks["predicted correct (highest P)"] = int(fm.loc[fm.form_p_smoothed.idxmax(), "frame"])
        picks["predicted wrong (lowest P)"] = int(fm.loc[fm.form_p_smoothed.idxmin(), "frame"])
    ch = F[F.segment_id.diff().fillna(0) != 0]
    for k, r in enumerate(ch.head(3).itertuples()): picks[f"exercise change #{k + 1}"] = int(r.frame)
    un = F[F.exercise_state.isin(["UNKNOWN", "OTHER"])]
    if len(un): picks["unknown / not assessed"] = int(un.frame.iloc[len(un) // 2])
    cap = cv2.VideoCapture(str(out_dir / "annotated.mp4")); saved = []
    for name, fr in picks.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr); ok, img = cap.read()
        if not ok: continue
        s = 640 / max(img.shape[:2]); img = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img
        fn = f"gallery_{len(saved):02d}.jpg"; safe_io.write_image(out_dir / "gallery" / fn, img, 85)
        saved.append(dict(name=name, frame=fr, file=f"gallery/{fn}"))
    cap.release()
    return saved


# ------------------------------------------------------------------ overlap check (precomputed hashes)
def overlap_check(path, H, meta, every_s=1.0):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30; step = max(1, int(fps * every_s)); hs = []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % step == 0:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); sm = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
            hs.append(np.packbits((sm[:, 1:] > sm[:, :-1]).flatten()))
        i += 1
    cap.release()
    if not hs: return {"sampled_frames": 0}
    Q = np.ascontiguousarray(np.stack(hs)).view(np.uint64)
    d = np.bitwise_count(Q[:, None, :] ^ H[None, :, :]).sum(-1); best = d.min(1); arg = d.argmin(1)
    hit = best <= 12
    return {"sampled_frames": len(hs), "near_duplicate_frames_d<=12": int(hit.sum()),
            "matched_sources": sorted(set(meta.source.values[arg[hit]] + ":" + meta.group.values[arg[hit]].astype(str))),
            "min_distance": int(best.min())}


# ------------------------------------------------------------------ HTML
CSS = """:root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--mut:#898781;--line:#e1e0d9;--card:#ffffff;--acc:#2a78d6;
--ok:#0ca30c;--bad:#d03b3b;--warn:#b07800}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--mut:#898781;--line:#2c2c2a;--card:#222220;--acc:#3987e5;--warn:#fab219}}
body{background:var(--bg);color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI",Arial,sans-serif;margin:0;padding:16px;line-height:1.55}
main{max-width:1100px;margin:auto}h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:28px;border-bottom:1px solid var(--line);padding-bottom:4px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:12px 0}
table{border-collapse:collapse;width:100%;font-size:.86rem;font-variant-numeric:tabular-nums}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:right}
th{color:var(--ink2);font-weight:600}img,video{max-width:100%;border-radius:8px;border:1px solid var(--line)}.muted{color:var(--mut)}
.kpi{display:flex;flex-wrap:wrap;gap:10px}.kpi div{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:130px}
.kpi b{display:block;font-size:1.3rem}.warn{color:var(--warn)}.ltr{direction:ltr;unicode-bidi:embed}.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:10px}
a{color:var(--acc)}"""


def table_html(df):
    return df.to_html(index=False, escape=True, na_rep="—", border=0)


def video_html(name, info, SG, W, F, gal, has_form, ov, warnings):
    nwin = len(W); lab = W.label.value_counts().to_dict() if nwin else {}
    fm = F[F.form_executed == 1] if "form_executed" in F else F.iloc[0:0]
    summary = f"""<div class="kpi"><div>משך<b class="ltr">{info['duration_s']:.1f} s</b></div><div>פריימים<b>{info['frames']}</b></div>
<div>חלונות זיהוי<b>{nwin}</b></div><div>סגמנטים<b>{len(SG)}</b></div><div>פריימים שעברו הערכת טכניקה<b>{len(fm)}</b></div></div>"""
    gal_html = "".join(f'<figure><img src="{html.escape(g["file"])}" alt="{html.escape(g["name"])}"><figcaption class="muted">{html.escape(g["name"])} — frame {g["frame"]}</figcaption></figure>' for g in gal)
    body = f"""<h1>דו"ח בדיקה: <span class="ltr">{html.escape(name)}</span></h1>
<p class="muted">סרטון חיצוני להדגמה ולהערכה בלבד: לא שימש לאימון או לכוונון. הזיהוי והטכניקה הם פלטי מודל; <b>הטכניקה ניסיונית</b>, ואין תוויות אמת לסרטון זה.</p>
{summary}
<h2>וידאו מוער</h2><div class="card"><video controls preload="metadata" src="annotated.mp4"></video>
<p class="muted">קידוד: {info['codec']} · אוריינטציה: <span class="ltr">{html.escape(str(info['orientation']['applied']))}</span> (metadata: {info['orientation']['container_rotation_cw']})</p></div>
<h2>ציר זמן</h2><img src="timeline.png" alt="timeline">
<h2>ביטחון הזיהוי</h2><img src="confidence_plot.png" alt="confidence">
{'<h2>הערכת טכניקה (ניסיוני)</h2><img src="form_scores.png" alt="form">' if has_form else '<h2>הערכת טכניקה</h2><p>לא הופעלה: לא זוהה squat/bench מאושר.</p>'}
<h2>סגמנטים של תרגילים</h2><div class="card">{table_html(SG)}</div>
<h2>החלטות המודל</h2><div class="card"><p>תוויות החלונות: <span class="ltr">{html.escape(json.dumps(lab))}</span></p>
<p>חפיפה אפשרית עם מקורות קיימים (hash של פריים כל שנייה מול כל תמונות הפרויקט, ‏d≤12): <span class="ltr">{html.escape(json.dumps(ov, ensure_ascii=False))}</span></p></div>
<h2>אזהרות</h2><div class="card">{'<br>'.join(html.escape(w) for w in warnings) or 'אין'}</div>
<h2>דוגמאות פריימים</h2><div class="gal">{gal_html}</div>
<h2>קבצים</h2><ul><li><a href="frame_predictions.csv">frame_predictions.csv</a></li><li><a href="exercise_segments.csv">exercise_segments.csv</a></li>
<li><a href="recognition_windows.csv">recognition_windows.csv</a></li><li><a href="annotated.mp4">annotated.mp4</a></li><li><a href="../SUMMARY_REPORT.html">חזרה לדו"ח הראשי</a></li></ul>"""
    return page(f"Test report {name}", body)


def page(title, body):
    return f"""<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>{body}</main></body></html>"""


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", default=str(P.FINAL / "video_test"))
    ap.add_argument("--form-stride", type=int, default=1); a = ap.parse_args()
    safe_io.makedirs(ROOT)
    n = 1
    while (ROOT / f"TEST_RUN_{n:03d}").exists(): n += 1
    run = ROOT / f"TEST_RUN_{n:03d}"; safe_io.makedirs(run)
    vids = sorted(p for p in Path(a.input).rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pose_model = YOLO(str(P.YOLO_POSE_WEIGHTS)); rec = Recognizer(); form = FormModel(device)
    meta = pd.read_csv(P.P2_RESULTS / "audit" / "a2_hashes.csv", encoding="utf-8-sig")
    H = np.ascontiguousarray(np.load(P.P2_RESULTS / "audit" / "a2_hashes.npz")["d16"]).view(np.uint64)
    man = pd.read_csv(P.BASELINE_MANIFEST, encoding="utf-8")
    ck = {r.relpath: r.sha256 for r in man.itertuples() if r.relpath.startswith("project_organized\\models\\hybrid\\best_hybrid")}
    recj = json.loads((REC.parent / "recognizer_v1.json").read_text(encoding="utf-8"))
    import ultralytics, mediapipe, sklearn
    config = {"run": run.name, "started": dt.datetime.now().isoformat(timespec="seconds"), "input_dir": a.input,
              "videos_found": [str(v) for v in vids],
              "recognizer": {"file": str(REC), "sha256": hashlib.sha256(REC.read_bytes()).hexdigest().upper(),
                             "type": recj["candidate"] + " (YOLOv8n-Pose features -> 15-class LogReg -> SQUAT/BENCH/OTHER)",
                             "tau": recj["tau"], "vetoes": recj["vetoes"], "min_usable_frames": recj["min_usable_frames"]},
              "pose": {"model": "YOLOv8n-pose", "weights": str(P.YOLO_POSE_WEIGHTS),
                       "sha256": hashlib.sha256(P.YOLO_POSE_WEIGHTS.read_bytes()).hexdigest().upper(),
                       "usable_frame": ">= 6 of 8 key joints with conf >= 0.5", "sampling_hz": REC_HZ},
              "temporal": {"window_usable_samples": WIN, "window_step": STEP, "max_span_samples": MAX_SPAN,
                           "hysteresis_lock_windows": LOCK_N, "no_pose_unknown_after_samples": NO_POSE_RESET},
              "form_model": {"architecture": "original HybridModel (EfficientNetV2-S + pose encoders + per-exercise heads)",
                             "ensemble": "5 folds, logits averaged then softmax (predict_video.infer)", "checkpoints_sha256": ck,
                             "feature_extraction": "predict_video.py (squat: YOLO crop + YOLO-pose + MediaPipe; bench: MediaPipe)",
                             "smoothing_frames": form.pv.SMOOTH_FRAMES, "form_stride": a.form_stride,
                             "weights_modified": False},
              "software": {"python": platform.python_version(), "torch": torch.__version__, "opencv": cv2.__version__,
                           "ultralytics": ultralytics.__version__, "mediapipe": mediapipe.__version__, "sklearn": sklearn.__version__},
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    safe_io.write_json(run / "run_config.json", config)
    results = []
    for v in vids:
        name = v.name; od = run / v.stem; safe_io.makedirs(od); warnings = []
        try:
            F, W, info = process(v, od, (rec, form, pose_model), a)
            for c in ("p_squat", "p_bench", "p_other", "form_p_raw", "form_p_smoothed"):
                if c not in F: F[c] = np.nan
            if "form_executed" not in F: F["form_executed"] = 0
            if len(W) == 0: W = pd.DataFrame(columns=["t", "frame", "label", "p_squat", "p_bench", "p_other", "conf", "state_after"])
            SG = segments(F, W, info["fps"])
            safe_io.write_csv(F, od / "frame_predictions.csv"); safe_io.write_csv(W, od / "recognition_windows.csv")
            safe_io.write_csv(SG, od / "exercise_segments.csv")
            has_form = charts(F, W, SG, od, name)
            gal = gallery(F, W, od)
            ov = overlap_check(v, H, meta)
            pose_fail = float(1 - F[F.get("pose_run", 0) == 1].pose_usable.mean()) if "pose_usable" in F else 1.0
            if pose_fail > 0.5: warnings.append(f"pose unusable on {pose_fail:.0%} of sampled frames")
            if ov.get("near_duplicate_frames_d<=12", 0): warnings.append("possible overlap with existing project sources: " + ", ".join(ov["matched_sources"][:5]))
            if (SG.exercise == "UNKNOWN").all(): warnings.append("no exercise was confirmed in this video")
            safe_io.write_text(od / "report.html", video_html(name, info, SG, W, F, gal, has_form, ov, warnings))
            results.append(dict(video=name, status="OK", duration_s=round(info["duration_s"], 1), frames=info["frames"],
                                fps=round(info["fps"], 2), resolution=f"{info['width']}x{info['height']}",
                                orientation=info["orientation"]["applied"], codec=info["codec"],
                                segments=len(SG), squat_segments=int((SG.exercise == "SQUAT").sum()),
                                bench_segments=int((SG.exercise == "BENCH").sum()),
                                other_unknown_segments=int(SG.exercise.isin(["OTHER", "UNKNOWN"]).sum()),
                                form_segments=int(sum(isinstance(x, (int, np.integer)) for x in SG.form_assessed_frames)),
                                form_frames=int(F.form_executed.sum()),
                                mean_form_p_raw=round(float(F.form_p_raw.mean()), 3) if F.form_p_raw.notna().any() else None,
                                pct_correct_smoothed=round(100 * float((F.form_p_smoothed.dropna() >= .5).mean()), 1) if F.form_p_smoothed.notna().any() else None,
                                pose_unusable_share=round(pose_fail, 3), overlap_frames=ov.get("near_duplicate_frames_d<=12"),
                                wall_s=round(info["wall_s"], 1), ms_per_frame=round(1000 * info["wall_s"] / max(1, info["frames"]), 1),
                                warnings=" | ".join(warnings), report=f"{v.stem}/report.html"))
        except Exception as e:
            safe_io.write_text(od / "ERROR.txt", traceback.format_exc())
            results.append(dict(video=name, status=f"FAILED: {e}", report=f"{v.stem}/ERROR.txt"))
        print(results[-1], flush=True)
    R = pd.DataFrame(results); safe_io.write_csv(R, run / "summary.csv")
    ok = R[R.status == "OK"]
    rows = "".join(f"<tr><td class='ltr'><a href='{html.escape(r.report)}'>{html.escape(r.video)}</a></td><td>{html.escape(str(r.status))}</td>"
                   f"<td>{r.get('duration_s', '—')}</td><td>{r.get('squat_segments', '—')}</td><td>{r.get('bench_segments', '—')}</td>"
                   f"<td>{r.get('other_unknown_segments', '—')}</td><td>{r.get('form_frames', '—')}</td><td>{r.get('mean_form_p_raw', '—')}</td>"
                   f"<td class='warn'>{html.escape(str(r.get('warnings', '')))}</td></tr>" for _, r in R.iterrows())
    body = f"""<h1>דו"ח בדיקה מרכזי: <span class="ltr">{run.name}</span></h1>
<p class="muted">מערכת: YOLOv8-Pose ← זיהוי תרגיל (SQUAT/BENCH/OTHER/UNKNOWN) ← ראש מתאים של ה-HybridModel המקורי (5 folds, משקלים ללא שינוי). הסרטונים חיצוניים, לא שימשו לאימון או לכוונון, ואין להם תוויות אמת. <b>פלט הטכניקה ניסיוני.</b></p>
<div class="kpi"><div>סרטונים שעובדו<b>{len(ok)} / {len(R)}</b></div><div>משך כולל<b class="ltr">{ok.duration_s.sum():.0f} s</b></div>
<div>סגמנטי SQUAT<b>{int(ok.squat_segments.sum())}</b></div><div>סגמנטי BENCH<b>{int(ok.bench_segments.sum())}</b></div>
<div>סגמנטי OTHER/UNKNOWN<b>{int(ok.other_unknown_segments.sum())}</b></div><div>סגמנטים עם הערכת טכניקה<b>{int(ok.form_segments.sum())}</b></div>
<div>פריימים שהוערכו<b>{int(ok.form_frames.sum())}</b></div></div>
<h2>סרטונים</h2><div class="card"><table><tr><th>סרטון</th><th>סטטוס</th><th>משך (s)</th><th>SQUAT</th><th>BENCH</th><th>OTHER/UNKNOWN</th><th>פריימי טכניקה</th><th>P(correct) ממוצע</th><th>אזהרות</th></tr>{rows}</table></div>
<h2>תצורה</h2><p><a href="run_config.json">run_config.json</a> · <a href="summary.csv">summary.csv</a> · <a href="INTEGRITY.txt">INTEGRITY.txt</a></p>"""
    safe_io.write_text(run / "SUMMARY_REPORT.html", page(f"Summary {run.name}", body))
    config["finished"] = dt.datetime.now().isoformat(timespec="seconds"); safe_io.write_json(run / "run_config.json", config)
    print("RUN:", run)


if __name__ == "__main__":
    main()
