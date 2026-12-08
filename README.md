# Exercise Form Classification — Squat & Bench Press

פרויקט גמר: מערכת שמסווגת **איכות ביצוע** (נכון / לא נכון) של שני תרגילים — **סקוואט** ו-**לחיצת חזה (bench press)** — מתוך תמונות/וידאו, בעזרת מודל היברידי של רשת קונבולוציה + מאפייני שלד (pose).

> הריפו מכיל **קוד וגרפים של תוצאות כלליות בלבד**. הדאטה (תמונות, סרטונים, קובצי CSV) ומשקולות המודלים המאומנים לא נכללו. בגרסה הציבורית הזו הוסרו גם חלקי קוד, גרפים ונתונים שעסקו במידע אישי, לשמירה על פרטיות.

---

## ארכיטקטורה

```
תמונה 384×384 ──► EfficientNetV2-S (backbone משותף) ──┐
                                                       ├──► ראש fusion לפי תרגיל ──► P(correct)
מאפייני pose ──► pose encoder לפי תרגיל ───────────────┘
                (squat: 184-d, bench: 27-d)
```

- **Backbone משותף** EfficientNetV2-S, ו-**encoder + ראש fusion נפרדים לכל תרגיל** (ניתוב לפי `exercise_id`).
- **LayerNorm** (ולא BatchNorm) ב-MLP, כי הניתוב יוצר תת-batch-ים בגודל 1.
- **Modality dropout (30%)** על ענף ה-pose, ובלי פיצ'ר `pose_valid` — כי חוסר ב-pose מתואם עם התווית בדאטה.
- מאפייני ה-pose חולצו עם YOLOv8-Pose ו-MediaPipe (זוויות מפרקים, הטיה וכו').

## שיטת הערכה

- **19,854 פריימים מתויגים מ-176 סרטונים.**
- **5-fold cross-validation מקובץ לפי סרטון** — כל הפריימים של סרטון נמצאים באותו fold, כדי למנוע דליפה בין train ל-test.
- דווח ממוצע ± סטיית תקן על פני 5 ה-folds.

## תוצאות (Test, 5-fold CV)

| מודל | Accuracy | F1 | Squat acc | Bench acc |
|---|---|---|---|---|
| **Hybrid** (image + pose) | **77.69% ± 16.14** | 0.78 ± 0.16 | 76.73 ± 27.51 | 78.68 ± 9.22 |
| Frozen backbone + pose | 77.25% ± 15.55 | 0.77 ± 0.15 | 77.78 ± 27.92 | 76.51 ± 10.26 |
| Pose only | 68.04% ± 11.79 | 0.68 ± 0.12 | 76.96 ± 16.49 | 58.44 ± 8.10 |

*(סטיית תקן של אוכלוסייה על 5 folds, מתוך `cv_summary_*.json`.)*

**מגבלות ידועות:**
- לדוגמאות "squat לא נכון" יש מעט מקורות בלתי תלויים → זו הסיבה לשונות הגבוהה בין folds בסקוואט (±27%).
- זווית הצילום מתואמת עם התווית (למשל צילום מלמעלה = כמעט תמיד "נכון").
- ה-pose לא רואה את המוט/ציוד — לכן וריאציות שלא נכללו באימון (סקוואט בלי משקל, לחיצת משקולות יד) עלולות להיות מנותבות לתרגיל הלא נכון.

---

## מבנה הריפו

```
scripts/                         שלב 1 — אימון והערכה
├── extract_pose_features.py     חילוץ מאפייני pose (squat: YOLOv8 + MediaPipe, bench: MediaPipe)
├── hybrid_cv_training.py        אימון המודל ההיברידי, 5-fold CV
├── frozen_backbone_cv.py        baseline: backbone קפוא + pose
├── pose_only_cv.py              baseline: pose בלבד
├── compare_results.py           השוואת hybrid מול image-only (מהניסוי המוקדם ב-legacy)
├── predict_video.py             הסקה על וידאו פריים-אחר-פריים + וידאו מוער
├── live_demo.py                 דמו בזמן אמת ממצלמה
└── legacy/                      ניסויים מוקדמים (CNN ראשון, ResNet50, תיוג שלד...)

phase2/                          שלב 2 — ביקורת דאטה, ניתוח דליפה וזיהוי תרגיל
├── scripts/
│   ├── common/                  נתיבים, I/O מוגן, עותק של HybridModel
│   ├── audit/                   ביקורת דאטה: מבנה ותוויות, כפילויות (hash), train/serve skew, אוריינטציה
│   ├── oof/                     שחזור תחזיות out-of-fold, ניתוח דליפה ורגישות
│   ├── exercise_recognition/    זיהוי סוג תרגיל מ-pose, אוריינטציית וידאו
│   ├── recognition/             אימון מזהה התרגיל (SQUAT/BENCH/OTHER)
│   └── integration/             exercise_router.py — ניתוב וידאו→תרגיל→מודל טכניקה; batch_video_test.py
└── protection/                  אימות שלמות (hash) — מוודא שקבצי המקור לא שונו

results/{hybrid,frozen,pose_only}/   עקומות אימון ו-confusion matrices לכל fold

SUPERVISOR_REQUIREMENTS_PACKAGE/
├── 04_GRAPHS/                   גרפים: התפלגות פריימים, זווית מצלמה, ביצועים לפי fold, השוואת מודלים, דליפה
├── 06_MODEL_EXPLANATIONS/       תרשים הארכיטקטורה
└── 07_FINAL_PRESENTATION_MATERIAL/  גרפים למצגת
```

## שלב 2 — מערכת ניתוב (Exercise Router)

וידאו או מצלמה → תיקון אוריינטציה → YOLOv8n-Pose → חלונות של 9 פריימים → **SQUAT / BENCH / OTHER / UNKNOWN**.
רק SQUAT/BENCH מועברים למודל הטכניקה ההיברידי; OTHER/UNKNOWN לא מקבלים ציון טכניקה.
פרטים מלאים: [`phase2/scripts/integration/README_ROUTER.md`](phase2/scripts/integration/README_ROUTER.md).

## הרצה

```bash
pip install -r requirements.txt
```

הנתיבים בקוד מוגדרים קשיח לסביבת הפיתוח (`C:\final_project\...`), ראו `phase2/scripts/common/paths.py` וראש כל סקריפט בתיקייה `scripts/`. כדי להריץ צריך את הדאטה ואת המשקולות, שלא נכללו בריפו.

```powershell
# אימון ההיברידי (5 folds)
python scripts/hybrid_cv_training.py

# ניתוב + הערכת טכניקה על קובץ וידאו
python phase2/scripts/integration/exercise_router.py --video path/to/clip.mp4 --out-name myclip

# מצלמה חיה
python phase2/scripts/integration/exercise_router.py --live 0 --form-stride 8
```

**סביבה:** Python 3.10, PyTorch 2.11 (CUDA 12.8), MediaPipe 0.10.9, Ultralytics YOLOv8.

---

**כותב:** בן אמיתי
