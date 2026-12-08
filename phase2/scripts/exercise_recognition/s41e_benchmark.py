"""
s41e_benchmark.py — measured inference cost on the RTX 5070 laptop GPU for each backbone + linear
head (15 classes): batch 1, FP16 autocast, 50 warm-up + 300 timed iterations, CUDA-synchronised;
median / p95 latency, peak allocated memory, parameters, FP16 size. Also batch 4 (aug4_tta_mean
needs 4 rotations per frame). Output -> results/stage4_1/compute.csv
"""
import sys, time
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from common import paths as P, safe_io
from exercise_recognition.s41b_extract_features import load_backbones


def bench(m, size, bs, dev):
    x = torch.randn(bs, 3, size, size, device=dev)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(350):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            m(x); torch.cuda.synchronize()
            if i >= 50: t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95)), (torch.cuda.max_memory_allocated() - base) / 2**20


def main():
    dev = torch.device("cuda")
    bbs = load_backbones(dev)
    rows = []
    for name, (bb, size) in bbs.items():
        m = torch.nn.Sequential(bb, torch.nn.Linear(1280, 15)).to(dev).eval()
        params = sum(p.numel() for p in m.parameters())
        for bs in (1, 4):
            med, p95, mem = bench(m, size, bs, dev)
            rows.append(dict(backbone=name, input=size, batch=bs, latency_ms_median=round(med, 2),
                             latency_ms_p95=round(p95, 2), peak_activation_mb=round(mem, 1),
                             params_m=round(params / 1e6, 2), fp16_size_mb=round(params * 2 / 2**20, 1)))
        print(rows[-2], rows[-1], flush=True)
    safe_io.write_csv(pd.DataFrame(rows), P.P2_RESULTS / "stage4_1" / "compute.csv")
    print("GPU:", torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()
