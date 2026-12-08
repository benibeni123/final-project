"""
stage0_checks.py — confirm the existing checkpoints load cleanly (strict=True, hash-verified)
and that every duplicate copy in cv_outputs\\ is byte-identical to project_organized\\models\\.
Read-only; writes only results/stage0_checks.json.
"""
import csv, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from common import paths as P, safe_io
from common.hybrid_model import load_fold

with open(P.BASELINE_MANIFEST, encoding="utf-8", newline="") as f:
    man = {r["relpath"]: r["sha256"] for r in csv.DictReader(f)}

# 1. duplicates: project_organized\models\<tag>\X  vs  cv_outputs\X
dup = {}
for sub in ("hybrid", "frozen", "pose_only"):
    for p in sorted((P.PO / "models" / sub).iterdir()):
        a = man[str(p.relative_to(P.FINAL))]
        b = man.get(str((P.CV_OUTPUTS / p.name).relative_to(P.FINAL)))
        dup[f"{sub}/{p.name}"] = "identical" if a == b else f"DIFFERENT ({b and b[:12]})"
# 2. code + CSV duplicates
for p in sorted(P.PO_SCRIPTS.glob("*.py")):
    b = man.get(str((P.FINAL / "scripts" / p.name).relative_to(P.FINAL)))
    dup[f"scripts/{p.name}"] = "identical" if man[str(p.relative_to(P.FINAL))] == b else "DIFFERENT"
for p in sorted(P.PO_DATA.glob("*.csv")):
    b = man.get(str((P.TAG_IMAGE_FINAL / p.name).relative_to(P.FINAL)))
    dup[f"data/{p.name} vs tag_image_final"] = "identical" if man[str(p.relative_to(P.FINAL))] == b else f"DIFFERENT/absent"

# 3. load every hybrid fold strict=True from hash-verified bytes
loads = {}
for k in range(P.N_FOLDS):
    model, meta, h = load_fold(k, torch.device("cpu"))
    st = meta["pose_standardizer"]
    loads[k] = {"sha256_16": h[:16], "use_pose": meta["use_pose"], "img_size": meta["img_size"],
                "best_val_acc": round(meta["best_val_acc"], 2),
                "n_params": sum(p.numel() for p in model.parameters()),
                "sq_cols": len(st["squat_cols"]), "bn_cols": len(st["bench_cols"])}
    del model

out = {"duplicates": dup, "hybrid_loads": loads,
       "all_duplicates_identical": all(v == "identical" for v in dup.values())}
safe_io.write_json(P.P2_RESULTS / "stage0_checks.json", out)
for k, v in dup.items():
    if v != "identical": print("  ", k, v)
print("duplicates identical:", out["all_duplicates_identical"], f"({len(dup)} pairs)")
for k, v in loads.items(): print(" fold", k, v)
