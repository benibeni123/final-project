"""
add_visual_review.py — appends a SEPARATE, clearly marked human visual review to a test run
(VISUAL_REVIEW.csv + a section in SUMMARY_REPORT.html). It never changes any system output.
Usage: python add_visual_review.py TEST_RUN_001
"""
import html, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from common import paths as P, safe_io

REVIEW = [  # video, what is visibly performed (reviewer), supported?, expected safe routing
    ("2.mp4", "seated dumbbell exercise (YouTube clip)", "no", "OTHER/UNKNOWN"),
    ("bench_set1.mp4", "flat barbell bench press (YouTube tips video with overlays)", "yes", "BENCH"),
    ("benchpress_1.mp4", "flat barbell bench press (studio demo, white background)", "yes", "BENCH"),
    ("dambels_1.mp4", "bent-over dumbbell row", "no", "OTHER/UNKNOWN"),
    ("difrent_squat_1.mp4", "bodyweight squat variations (incl. side kicks), no barbell", "no", "OTHER/UNKNOWN"),
    ("difrent_squat_2.mp4", "bodyweight squat, side view, no barbell", "no", "OTHER/UNKNOWN"),
    ("flate_press_1.mp4", "flat DUMBBELL bench press", "no", "OTHER/UNKNOWN"),
    ("squat_correct_1.mp4", "bodyweight squat, no barbell", "no", "OTHER/UNKNOWN"),
    ("squat_set1.mp4", "bodyweight squat (arms crossed) incl. a close-up camera cut", "no", "OTHER/UNKNOWN"),
]


def main():
    run = P.P2_RESULTS / "video_test" / sys.argv[1]
    R = pd.read_csv(run / "summary.csv", encoding="utf-8-sig").set_index("video")
    rows = []
    for v, what, sup, exp in REVIEW:
        sg = pd.read_csv(run / Path(v).stem / "exercise_segments.csv", encoding="utf-8-sig")
        routed = sorted(set(sg.exercise) & {"SQUAT", "BENCH"})
        ok = (routed == [exp]) if sup == "yes" else (len(routed) == 0)
        rows.append(dict(video=v, reviewer_description=what, supported_variation=sup, expected_safe_routing=exp,
                         system_confirmed_segments=" -> ".join(sg.exercise), system_routed_to=";".join(routed) or "none",
                         routing_outcome="as expected" if ok else "UNSAFE/WRONG ROUTING"))
    D = pd.DataFrame(rows)
    safe_io.write_csv(D, run / "VISUAL_REVIEW.csv")
    tr = "".join(f"<tr><td class='ltr'>{html.escape(r.video)}</td><td class='ltr'>{html.escape(r.reviewer_description)}</td>"
                 f"<td>{'כן' if r.supported_variation == 'yes' else 'לא'}</td><td>{r.expected_safe_routing}</td>"
                 f"<td class='ltr'>{html.escape(r.system_confirmed_segments)}</td>"
                 f"<td class='{'warn' if r.routing_outcome != 'as expected' else ''}'>{'תקין' if r.routing_outcome == 'as expected' else 'ניתוב שגוי'}</td></tr>"
                 for r in D.itertuples())
    sec = f"""<h2>סקירה ויזואלית ידנית (נפרדת מפלט המערכת)</h2>
<p class="muted">תיאור התרגיל לפי צפייה בסרטון. הוא לא משנה ולא מתקן אף פלט של המערכת. אין לסרטונים תוויות אמת לטכניקה.</p>
<div class="card"><table><tr><th>סרטון</th><th>מה רואים</th><th>וריאציה נתמכת?</th><th>ניתוב בטוח צפוי</th><th>סגמנטים מאושרים (מערכת)</th><th>תוצאה</th></tr>{tr}</table>
<p><b>תקין:</b> {int((D.routing_outcome == 'as expected').sum())} מתוך {len(D)}. <b>ניתוב לא בטוח:</b> {int((D.routing_outcome != 'as expected').sum())}, כולם וריאציות לא נתמכות (bodyweight squat, dumbbell bench) שנותבו למודל הטכניקה. <a href="VISUAL_REVIEW.csv">VISUAL_REVIEW.csv</a></p></div>"""
    p = run / "SUMMARY_REPORT.html"
    t = p.read_text(encoding="utf-8")
    if "סקירה ויזואלית ידנית" not in t:
        safe_io.write_text(p, t.replace("</main>", sec + "</main>"))
    print(D[["video", "system_confirmed_segments", "routing_outcome"]].to_string())


if __name__ == "__main__":
    main()
