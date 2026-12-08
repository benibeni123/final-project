"""
compare_results.py
==================================================================
Reads results_hybrid.json and results_imageonly.json (produced by hybrid_training.py)
and prints a clean side-by-side comparison: overall, per-class, and per-exercise,
for both the validation and test splits. Also writes comparison_table.csv for your writeup.

Usage:
    python compare_results.py
    python compare_results.py --dir hybrid_outputs
    python compare_results.py --hybrid path/to/results_hybrid.json --baseline path/to/results_imageonly.json
==================================================================
"""

import os
import json
import argparse
import csv


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def derive_per_class(cm):
    """cm = [[TN, FP], [FN, TP]] with labels [0,1]. Returns per-class precision/recall/f1."""
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    out = {}
    # class 0 (wrong form)
    p0 = tn / (tn + fn) if (tn + fn) else 0.0
    r0 = tn / (tn + fp) if (tn + fp) else 0.0
    f0 = 2 * p0 * r0 / (p0 + r0) if (p0 + r0) else 0.0
    # class 1 (correct form)
    p1 = tp / (tp + fp) if (tp + fp) else 0.0
    r1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p1 * r1 / (p1 + r1) if (p1 + r1) else 0.0
    out["class0_wrong"] = dict(precision=p0, recall=r0, f1=f0, support=tn + fp)
    out["class1_correct"] = dict(precision=p1, recall=r1, f1=f1, support=fn + tp)
    return out


def fmt(x, pct=False):
    if x is None:
        return "  --  "
    return f"{x:6.2f}" if pct else f"{x:6.3f}"


def delta(a, b):
    if a is None or b is None:
        return "   -- "
    d = a - b
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:5.2f}"


def section(title):
    print("\n" + "=" * 64)
    print(f"  {title}")
    print("=" * 64)


def compare_split(split, hyb, base, writer):
    h = hyb.get(split) if hyb else None
    b = base.get(split) if base else None
    if not h and not b:
        return

    section(f"{split.upper()} SPLIT  —  hybrid vs image-only")
    print(f"{'metric':<26}{'hybrid':>10}{'image-only':>12}{'Δ (hyb-base)':>14}")
    print("-" * 64)

    # overall
    for key, label, pct in [("acc", "accuracy (%)", True),
                            ("precision", "precision (weighted)", False),
                            ("recall", "recall (weighted)", False),
                            ("f1", "f1 (weighted)", False)]:
        hv = h.get(key) if h else None
        bv = b.get(key) if b else None
        print(f"{label:<26}{fmt(hv, pct):>10}{fmt(bv, pct):>12}{delta(hv, bv):>14}")
        writer.writerow([split, label, hv, bv, (hv - bv) if (hv is not None and bv is not None) else ""])

    # per-class (derived from confusion matrices)
    if h and "confusion_matrix" in h:
        hc = derive_per_class(h["confusion_matrix"])
    else:
        hc = None
    if b and "confusion_matrix" in b:
        bc = derive_per_class(b["confusion_matrix"])
    else:
        bc = None

    if hc or bc:
        print("-" * 64)
        for cls in ("class0_wrong", "class1_correct"):
            for metric in ("precision", "recall", "f1"):
                hv = hc[cls][metric] if hc else None
                bv = bc[cls][metric] if bc else None
                label = f"{cls} {metric}"
                print(f"{label:<26}{fmt(hv):>10}{fmt(bv):>12}{delta(hv, bv):>14}")
                writer.writerow([split, label, hv, bv,
                                 (hv - bv) if (hv is not None and bv is not None) else ""])

    # per-exercise accuracy
    he = h.get("per_exercise_acc", {}) if h else {}
    be = b.get("per_exercise_acc", {}) if b else {}
    exercises = sorted(set(he) | set(be))
    if exercises:
        print("-" * 64)
        for ex in exercises:
            hv = he.get(ex)
            bv = be.get(ex)
            label = f"{ex} accuracy (%)"
            print(f"{label:<26}{fmt(hv, True):>10}{fmt(bv, True):>12}{delta(hv, bv):>14}")
            writer.writerow([split, label, hv, bv,
                             (hv - bv) if (hv is not None and bv is not None) else ""])

    # confusion matrices side by side
    print("-" * 64)
    print("confusion matrices  [[TN, FP], [FN, TP]]  (rows=true 0/1, cols=pred 0/1)")
    if h and "confusion_matrix" in h:
        print(f"  hybrid     : {h['confusion_matrix']}")
    if b and "confusion_matrix" in b:
        print(f"  image-only : {b['confusion_matrix']}")


def compare_cv(hyb, base):
    """Compare two cv_summary_*.json files (mean +/- std across folds)."""
    section("CROSS-VALIDATION COMPARISON  (mean +/- std across folds)")

    def row(label, hkey, bkey=None, split="test", sub=None):
        bkey = bkey or hkey
        def get(d):
            if not d: return None
            v = d["summary"][split].get(hkey)
            return v
        hv = get(hyb); bv = get(base)
        def fmt_ms(v):
            return f"{v[0]:6.2f} ± {v[1]:.2f}" if v else "    --    "
        d_txt = "   -- "
        if hv and bv:
            d = hv[0] - bv[0]
            d_txt = f"{'+' if d>=0 else ''}{d:5.2f}"
        print(f"{label:<28}{fmt_ms(hv):>16}{fmt_ms(bv):>16}{d_txt:>10}")

    for split in ("val", "test"):
        print(f"\n--- {split.upper()} (held-out folds) ---")
        print(f"{'metric':<28}{'hybrid':>16}{'image-only':>16}{'Δacc':>10}")
        print("-" * 70)
        row("accuracy (%)", "acc_mean_std", split=split)
        row("f1 (weighted)", "f1_mean_std", split=split)
        row("class0 wrong recall", "class0_wrong_recall_mean_std", split=split)
        row("squat accuracy (%)", "squat_acc_mean_std", split=split)
        row("bench accuracy (%)", "bench_acc_mean_std", split=split)

    print("\n" + "=" * 70)
    print("Reading guide:")
    print("  - Use TEST mean±std as the headline (held-out videos, 5 folds).")
    print("  - Low std = stable/credible. High std = high-variance (few videos per fold).")
    print("  - class0 wrong recall = fraction of bad-form frames correctly caught.")
    print("  - Δacc > 0 means the pose branch helped on average.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hybrid_outputs",
                    help="directory containing results_*.json or cv_summary_*.json")
    ap.add_argument("--cv", action="store_true",
                    help="compare cross-validation summaries (cv_summary_*.json)")
    ap.add_argument("--hybrid", default=None)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--out", default="comparison_table.csv")
    args = ap.parse_args()

    if args.cv:
        hyb = load(args.hybrid or os.path.join(args.dir, "cv_summary_hybrid.json"))
        base = load(args.baseline or os.path.join(args.dir, "cv_summary_imageonly.json"))
        if hyb is None and base is None:
            print("No cv_summary_*.json found. Run hybrid_cv_training.py first (both modes).")
            return
        section("CV RUN METADATA")
        for name, r in [("hybrid", hyb), ("image-only", base)]:
            if r:
                print(f"  {name:<11}: folds={r.get('n_folds')} img_size={r.get('img_size')} use_pose={r.get('use_pose')}")
        compare_cv(hyb, base)
        return

    hyb_path = args.hybrid or os.path.join(args.dir, "results_hybrid.json")
    base_path = args.baseline or os.path.join(args.dir, "results_imageonly.json")

    hyb = load(hyb_path)
    base = load(base_path)

    if hyb is None:
        print(f"[warn] hybrid results not found at {hyb_path}")
    if base is None:
        print(f"[warn] image-only results not found at {base_path}")
    if hyb is None and base is None:
        print("Nothing to compare. Run hybrid_training.py first (both modes).")
        return

    section("RUN METADATA")
    for name, r in [("hybrid", hyb), ("image-only", base)]:
        if r:
            print(f"  {name:<11}: best_val_acc={r.get('best_val_acc'):.2f}  "
                  f"epochs_run={r.get('epochs_run')}  img_size={r.get('img_size')}  "
                  f"use_pose={r.get('use_pose')}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "metric", "hybrid", "image_only", "delta_hyb_minus_base"])
        for split in ("val", "test"):
            compare_split(split, hyb, base, writer)

    print("\n" + "=" * 64)
    print(f"  wrote {args.out}")
    print("=" * 64)
    print("\nReading guide:")
    print("  - class0_wrong recall  = how often genuinely-wrong form is caught (the safety-critical number).")
    print("  - Δ column             = hybrid minus image-only; positive means the pose branch helped.")
    print("  - Compare TEST, not VAL, for your headline claim (val guided model selection).")


if __name__ == "__main__":
    main()
