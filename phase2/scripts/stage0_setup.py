"""stage0_setup.py — self-test the write guard, then create the approved phase2 tree."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import safe_io, paths as P

for bad in [P.CV_OUTPUTS / "x.txt", P.PHASE2 / ".." / "models" / "x.txt",
            P.MODELS_HYBRID / "x.pth", Path(r"C:\temp\x.txt")]:
    try:
        safe_io.guard(bad)
        sys.exit(f"GUARD FAILED: {bad}")
    except PermissionError:
        print("refused OK:", bad)

DIRS = ["protection/reports",
        "scripts/audit", "scripts/oof",
        "scripts/exercise_recognition", "scripts/integration",
        "data", "models/exercise_recognition",
        "results/audit", "results/oof",
        "results/exercise_recognition", "results/integration",
        "exports/figures", "exports/tables"]
for d in DIRS:
    safe_io.makedirs(P.PHASE2 / d)
print("created", len(DIRS), "dirs under", P.PHASE2)
