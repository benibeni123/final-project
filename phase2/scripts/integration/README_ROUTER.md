# מערכת זיהוי תרגילים וניתוב: הוראות הפעלה

## מה המערכת עושה
וידאו או מצלמה → תיקון אוריינטציה → YOLOv8n-Pose (האדם המרכזי, בקצב ~3Hz) → חלונות של 9 פריימים שמישים → **SQUAT / BENCH / OTHER / UNKNOWN**.
- **SQUAT/BENCH:** הפריימים עוברים לראש המתאים של **ה-HybridModel המקורי**, שלא שונה: אנסמבל של 5 folds, שנטען אחרי אימות hash. החילוץ וההסקה הם של `predict_video.py` המקורי.
- **OTHER/UNKNOWN:** לא מתבצעת הערכת טכניקה.
- **ביטחון הזיהוי אינו ציון טכניקה.** פלט הטכניקה **ניסיוני**, ובמיוחד ב-back squat.

## דרישות
סביבת ה-venv הקיימת של הפרויקט: torch, ‏ultralytics, ‏mediapipe 0.10.9, ‏opencv 4.13, ‏scikit-learn.
- המשקלים נקראים בלבד מתוך `project_organized\weights\` ו-`project_organized\models\hybrid\`.
- המזהה נקרא מתוך `phase2\models\exercise_recognition\recognizer_v1.pkl`.
- לא נדרשת שום הורדה.

## הרצה (מתוך `C:\final_project`)
```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$py = "C:\final_project\venv\Scripts\python.exe"
$r  = "C:\final_project\project_organized\phase2\scripts\integration\exercise_router.py"

# קובץ וידאו: זיהוי + טכניקה + וידאו מוער
& $py $r --video "C:\path\to\clip.mp4" --out-name myclip

# זיהוי בלבד (מהיר)
& $py $r --video "C:\path\to\clip.mp4" --no-form

# מצלמה בזמן אמת (q ליציאה); --form-stride 8 מומלץ, כי מודל הטכניקה המקורי לוקח ~220ms לפריים
& $py $r --live 0 --form-stride 8 [--record --out-name session1]

# סימולציה של מצב live על קובץ, בלי חלון
& $py $r --live "C:\path\to\clip.mp4" --headless --record --out-name sim
```

**פלטים:** רק ב-`phase2\results\demo\`:
- `<name>_routed.mp4`: הווידאו המוער.
- `<name>_summary.json`: ההחלטה, החלונות, האוריינטציה וזמני הריצה.

**קובץ המקור לא משתנה ולא נכתב לידו.**

## אוריינטציה
- **ברירת המחדל:** OpenCV מסובב לפי ה-display matrix. נבדק על 4 מתוך 4 סרטונים סינתטיים. הקוד מוודא שהפענוח אכן יישם את הסיבוב. אם הפענוח התעלם מה-matrix, הוא מסובב פעם אחת בלבד, ולא פעמיים.
- **`--rotate 90`:** כפייה ידנית, לסרטונים בלי metadata.
- **`--orient-fallback pose`:** ניחוש לפי Pose (~86% בפיתוח), אבל **מעלה את הניתוב השגוי ל-5.8%**. כבוי כברירת מחדל.

## כללי החלטה
- **חלון:** 9 פריימים שמישים (לפחות 6 מתוך 8 מפרקים, בביטחון ≥0.5), בצעד של 3, ובטווח של עד ~10 שניות.
- **החלטת וידאו:** רוב של לפחות 60% מהחלונות המכריעים, ולפחות 2 חלונות. אחרת **UNKNOWN**.
- **מצב live:** נעילה, או שחרור, אחרי 3 חלונות עקביים (היסטרזיס).
