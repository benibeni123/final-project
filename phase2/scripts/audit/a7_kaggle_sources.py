"""
a7_kaggle_sources.py — group Kaggle clip IDs into SOURCE clusters (clips cut from the same
original video / same scene must never be split across train/test).

  * frame embeddings: EfficientNetV2-S ImageNet (local torch cache, no download), GAP 1280-d
  * clip-pair similarity: for every frame, cosine to its nearest frame in the other clip;
    pair score = median of those NN cosines (both directions), plus dHash near-dup links (a3)
  * AVERAGE-linkage clustering within class (single-linkage/union-find chained whole gyms
    together, and g* stills bridged unrelated clips -> g* are kept out, one group each):
        level1 "same video"      : avg score >= 0.95  (+ dHash must-link, >=3 frame pairs)
        level2 "same scene/gym"  : avg score >= 0.90  (conservative proxy until manual review)
  * contact sheets (one frame per clip, grouped by level2) for manual verification
ImageNet features cannot separate different creators filmed in similar gyms, so level2 is a
proxy only; squat/bench are verified by eye (a7c). Nothing is excluded.
Outputs -> results/audit/a7_*, data/kaggle_clip_clusters.csv
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "audit"
LEVELS = {"level1": 0.95, "level2": 0.90}


def embed_all(paths, device):
    m = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.DEFAULT)
    m.classifier = torch.nn.Identity(); m.to(device).eval()
    tf = transforms.Compose([transforms.Resize((384, 384)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(paths), 64):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[s:s + 64]]).to(device)
            f = m(x).float()
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(out)


class UF:
    def __init__(self, items): self.p = {i: i for i in items}
    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def sheet(df, path, title_col="clip_id"):
    T = 150; per_row = 10; tiles = []
    for r in df.itertuples():
        img = cv2.imdecode(np.fromfile(str(P.KAGGLE_DATASET / r.key), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]; s = T / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
        c = np.full((T + 30, T, 3), 255, np.uint8); c[:img.shape[0], :img.shape[1]] = img
        cv2.putText(c, f"{r.vid} n={r.n}", (2, T + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        cv2.putText(c, f"src {r.source}", (2, T + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1)
        tiles.append(c)
    while len(tiles) % per_row: tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)]
    safe_io.write_image(path, np.vstack(rows), 80)


def main():
    kk = pd.read_csv(OUT / "a3_kaggle_frames.csv", encoding="utf-8-sig")
    kk["vid"] = kk.vid.astype(str)
    kp = pd.read_csv(OUT / "a3_kaggle_clip_pairs.csv", encoding="utf-8-sig")
    cache = OUT / "a7_kaggle_embeddings.npy"
    if cache.exists():
        E = np.load(cache)
    else:
        E = embed_all([str(P.KAGGLE_DATASET / k) for k in kk.key], torch.device("cuda"))
        with safe_io.open_write(cache, "wb") as f:
            np.save(f, E)
    # g* stills: each image is its own "clip"
    kk.loc[kk.is_g, "vid"] = "g" + kk.loc[kk.is_g, "frame"].astype(str)
    kk["clip_id"] = kk.cls + "|" + kk.vid

    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    pair_rows, clusters = [], []
    for cls, g in kk.groupby("cls"):
        clips = sorted(g[~g.is_g].clip_id.unique())
        gclips = sorted(g[g.is_g].clip_id.unique())
        idx = {c: g.index[g.clip_id == c].values for c in clips + gclips}
        D = np.zeros((len(clips), len(clips)))
        for i, a in enumerate(clips):
            for j in range(i + 1, len(clips)):
                b = clips[j]
                S = E[idx[a]] @ E[idx[b]].T
                score = float(np.median(np.concatenate([S.max(1), S.max(0)])))
                pair_rows.append(dict(cls=cls, a=a, b=b, nn_cos_median=round(score, 4),
                                      max_cos=round(float(S.max()), 4)))
                D[i, j] = D[j, i] = 1 - score
        must = [(r.a, r.b) for r in kp[(kp.a.str.startswith(cls + "|")) & (kp.n_pairs >= 3)].itertuples()
                if r.a in clips and r.b in clips]
        Z = linkage(squareform(D, checks=False), "average") if len(clips) > 1 else None
        lab = {}
        for lv, thr in LEVELS.items():
            f = fcluster(Z, 1 - thr, "distance") if Z is not None else np.ones(1, int)
            uf = UF(clips + [f"__{k}" for k in set(f)])
            for c, k in zip(clips, f):
                uf.union(c, f"__{k}")
            for a, b in must:
                uf.union(a, b)
            roots = sorted({uf.find(c) for c in clips})
            lab[lv] = {c: roots.index(uf.find(c)) for c in clips}
        for c in clips:
            clusters.append(dict(cls=cls, clip_id=c, level1=lab["level1"][c], level2=lab["level2"][c],
                                 source=lab["level2"][c], source_id=f"{cls}#{lab['level2'][c]}",
                                 n=len(idx[c]), is_g=False))
        for c in gclips:
            clusters.append(dict(cls=cls, clip_id=c, level1=f"{c.split('|')[1]}", level2=f"{c.split('|')[1]}",
                                 source=c.split("|")[1], source_id=c, n=len(idx[c]), is_g=True))
    pairs = pd.DataFrame(pair_rows)
    cl = pd.DataFrame(clusters)
    safe_io.write_csv(pairs, OUT / "a7_kaggle_clip_pair_similarity.csv")
    safe_io.write_csv(cl, P.P2_DATA / "kaggle_clip_clusters.csv")

    # contact sheets: one middle frame per clip, ordered by source
    for cls, g in cl.groupby("cls"):
        rep = []
        for r in g.sort_values(["source", "clip_id"], key=lambda s: s.astype(str)).itertuples():
            fr = kk[kk.clip_id == r.clip_id].sort_values("frame")
            m = fr.iloc[len(fr) // 2]
            rep.append(dict(key=m.key, vid=r.clip_id.split("|")[1], n=r.n, source=r.source))
        sheet(pd.DataFrame(rep), OUT / "a7_sheets" / f"{cls}.jpg")

    ng = cl[~cl.is_g]
    summ = ng.groupby("cls").agg(clips=("clip_id", "size"), level1_groups=("level1", "nunique"),
                                 level2_groups=("level2", "nunique"), frames=("n", "sum")).reset_index()
    big = ng.groupby(["cls", "level2"]).n.sum().groupby("cls").max()
    summ["largest_source_frames"] = summ.cls.map(big)
    summ["g_images"] = summ.cls.map(cl[cl.is_g].groupby("cls").size()).fillna(0).astype(int)
    safe_io.write_csv(summ, OUT / "a7_kaggle_source_summary.csv")
    print(summ.to_string())
    print("pair score quantiles:", pairs.nn_cos_median.quantile([.5, .9, .95, .99]).round(3).to_dict())


if __name__ == "__main__":
    main()
