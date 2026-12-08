"""
s41c_evaluate_heads.py — Stage 4.1 grouped-CV evaluation of identical linear heads on the frozen
features of 7 backbones x 5 orientation strategies x 2 conditions (upright / rotated simulation).
Implements results/stage4_1/protocol.json exactly. Development pool only.
Outputs -> results/stage4_1/{folds.csv, oof_clips.parquet-like csv, metrics_*.csv}
"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from common import paths as P, safe_io

ROOT = P.P2_RESULTS / "stage4_1"
FEAT = ROOT / "features"
BACKBONES = ["B0_imagenet", "V2S_imagenet"] + [f"V2S_hybrid_f{k}" for k in range(5)]
STRATS = ["none", "aug4", "aug4_tta_mean", "orient_head", "maxconf_tta"]
SUP = ["back_squat", "flat_bench"]
SEED, K, CAP = 42, 5, 20
DEV = torch.device("cuda")


# ---------------- folds ----------------
def make_folds(idx):
    g = idx.groupby("global_source").agg(clips=("video_or_clip", "nunique"), labels=("label", lambda s: set(s)))
    srcs = g.index.tolist()
    cls_src = idx.groupby("label").global_source.apply(lambda s: sorted(set(s))).to_dict()
    rng = np.random.default_rng(SEED)
    best, best_cost = None, np.inf
    for _ in range(20000):
        a = dict(zip(srcs, rng.integers(0, K, len(srcs))))
        if any(len({a[s] for s in ss}) < 2 for ss in cls_src.values()):
            continue
        sizes = np.bincount([a[s] for s in srcs], weights=g.clips.values, minlength=K)
        if (sizes == 0).any(): continue
        cost = sizes.std()
        if cost < best_cost: best, best_cost = a, cost
    assert best is not None, "no feasible fold assignment"
    return best


# ---------------- heads ----------------
def train_head(X, y, n_cls, w=None):
    torch.manual_seed(SEED)
    X = torch.tensor(X, dtype=torch.float32, device=DEV); y = torch.tensor(y, device=DEV)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    cnt = torch.bincount(y, minlength=n_cls).float()
    cw = (len(y) / (n_cls * cnt.clamp(min=1)))
    lin = torch.nn.Linear(X.shape[1], n_cls).to(DEV)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-3)
    lossf = torch.nn.CrossEntropyLoss(weight=cw)
    for _ in range(300):
        opt.zero_grad(); loss = lossf(lin(Xs), y); loss.backward(); opt.step()
    lin.eval()
    def predict(Z):
        with torch.no_grad():
            Z = (torch.tensor(Z, dtype=torch.float32, device=DEV) - mu) / sd
            return torch.softmax(lin(Z), 1).cpu().numpy()
    return predict


def main():
    idx = pd.read_csv(FEAT / "dev_index.csv", encoding="utf-8-sig")
    classes = sorted(idx.label.unique()); ci = {c: i for i, c in enumerate(classes)}
    idx["y"] = idx.label.map(ci)
    fa = make_folds(idx)
    idx["fold"] = idx.global_source.map(fa)
    safe_io.write_csv(idx.groupby(["fold", "label"]).agg(clips=("video_or_clip", "nunique"),
                      sources=("global_source", "nunique"), frames=("key", "size")).reset_index(), ROOT / "folds.csv")
    rng = np.random.default_rng(SEED)
    clip_rot = {c: int(rng.choice([0, 1, 3])) for c in sorted(idx.video_or_clip.unique())}
    cap_rng = np.random.default_rng(SEED)
    capped = idx.groupby("video_or_clip", group_keys=False).apply(
        lambda g: g.iloc[np.sort(cap_rng.choice(len(g), min(CAP, len(g)), replace=False))], include_groups=False).index
    idx["in_cap"] = idx.index.isin(capped)

    rows = []
    for bb in BACKBONES:
        F = np.load(FEAT / f"{bb}.npy").astype(np.float32)          # [N,4,1280]
        for k in range(K):
            tr = np.where((idx.fold != k) & idx.in_cap)[0]
            va = idx[idx.fold == k]
            ytr = idx.y.values[tr]
            h_up = train_head(F[tr, 0], ytr, len(classes))
            h_aug = train_head(F[tr].reshape(-1, F.shape[2]), np.repeat(ytr, 4), len(classes))
            h_rot = train_head(F[tr].reshape(-1, F.shape[2]), np.tile(np.arange(4), len(tr)), 4)
            for clip, g in va.groupby("video_or_clip"):
                ii = g.index.values; y = int(g.y.iloc[0])
                for cond in ("upright", "rotated"):
                    r = clip_rot[clip] if cond == "rotated" else 0
                    obs = F[ii, r]
                    out = {}
                    out["none"] = h_up(obs)
                    out["aug4"] = h_aug(obs)
                    out["aug4_tta_mean"] = np.mean([h_aug(F[ii, j]) for j in range(4)], axis=0)
                    rh = int(h_rot(obs).mean(0).argmax())
                    out["orient_head"] = h_up(F[ii, (r - rh) % 4])
                    cand = [h_up(F[ii, (r + u) % 4]) for u in range(4)]
                    out["maxconf_tta"] = cand[int(np.argmax([c.mean(0).max() for c in cand]))]
                    for st, pf in out.items():
                        pc = pf.mean(0); am = int(pc.argmax())
                        rows.append(dict(backbone=bb, strategy=st, condition=cond, fold=k, clip=clip,
                                         global_source=g.global_source.iloc[0], label=classes[y], y=y,
                                         pred=classes[am], p_pred=float(pc[am]),
                                         p_squat=float(pc[ci["back_squat"]]), p_bench=float(pc[ci["flat_bench"]]),
                                         frame_agree=float((pf.argmax(1) == am).mean()), n_frames=len(ii),
                                         rot=r, rot_hat=rh if st == "orient_head" else -1))
            print(bb, "fold", k, "done", flush=True)
    O = pd.DataFrame(rows)
    safe_io.write_csv(O, ROOT / "oof_clips.csv")
    safe_io.write_json(ROOT / "eval_meta.json", {"classes": classes, "clip_rot_counts":
                       pd.Series(clip_rot).value_counts().to_dict(), "n_clips": int(idx.video_or_clip.nunique())})
    print("rows", len(O))


if __name__ == "__main__":
    main()
