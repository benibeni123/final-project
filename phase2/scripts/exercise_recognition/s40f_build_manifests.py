"""
s40f_build_manifests.py — Stage 4.0 CANDIDATE manifests for exercise recognition (not final until
Ben approves). Original files are only referenced (path + SHA-256), never copied or modified.

Design (recommended variant 'A'):
  * Kaggle -> train / val / test, split by GLOBAL source (cross-class channels kept whole)
  * our phone data -> TEST ONLY (in-domain test; avoids teaching 'our recording style = squat/bench')
  * unsupported variations (ours + Kaggle) and 4 held-out OOD classes -> test only, never used for
    training, model selection or threshold tuning
  * excluded from every experiment (recorded, not deleted): Kaggle g* still images, ambiguous items
Checks: every frame in exactly one role; no global source in two splits; no near-duplicate
(256-bit dHash <= 12) between train and any val/test frame.
Outputs -> data/stage4/manifest_frames.csv, results/stage4/split_*.csv
"""
import hashlib, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "stage4"
SEED = 42
OOD_CLASSES = ["hip thrust", "romanian deadlift", "chest fly machine", "russian twist"]
MERGE = {"barbell biceps curl": "biceps_curl", "hammer curl": "biceps_curl"}
CLASS_NAME = {"squat": "back_squat", "bench press": "flat_bench"}
KAGGLE_UNSUPPORTED = {("squat", "17"): "bodyweight_squat", ("squat", "18"): "bodyweight_squat",
                      ("squat", "19"): "bodyweight_squat", ("squat", "27"): "front_squat"}
KAGGLE_AMBIGUOUS = {("squat", v): "legs_only_no_bar_visible" for v in ("21", "22", "23", "24")}


def our_variation(video, table):
    exact = table[table.video_pattern == video]
    if len(exact): return exact.iloc[0]
    return table[table.video_pattern == video.split("_")[0] + "_*"].iloc[0]


def assign_splits(src, rng, tries=4000):
    """src: rows (global_source, cls, frames). Assign each global source to train/val/test so that
    every class has >=1 test source and (if it has >=3 sources) >=1 val source; minimise deviation
    from 65/15/20 frame shares per class. Random search, deterministic seed."""
    gsrc = sorted(src.global_source.unique())
    cls_src = src.groupby("cls").global_source.apply(set).to_dict()
    tot = src.groupby("cls").frames.sum()
    best, best_cost = None, np.inf
    for _ in range(tries):
        a = dict(zip(gsrc, rng.choice(["train", "val", "test"], len(gsrc), p=[.62, .16, .22])))
        ok, cost = True, 0.0
        for c, ss in cls_src.items():
            sp = [a[s] for s in ss]
            if "test" not in sp or "train" not in sp or (len(ss) >= 3 and "val" not in sp):
                ok = False; break
            share = src[src.cls == c].assign(sp=lambda d: d.global_source.map(a)).groupby("sp").frames.sum() / tot[c]
            cost += (share.get("train", 0) - .65) ** 2 + (share.get("val", 0) - .15) ** 2 + (share.get("test", 0) - .20) ** 2
        if ok and cost < best_cost:
            best, best_cost = a, cost
    return best, best_cost


def main():
    rng = np.random.default_rng(SEED)
    kk = pd.read_csv(P.P2_DATA / "stage4" / "kaggle_frames_with_sources.csv", encoding="utf-8-sig")
    kk["vid"] = kk.vid.astype(str)
    allk = pd.read_csv(P.P2_RESULTS / "audit" / "a3_kaggle_frames.csv", encoding="utf-8-sig")
    meta = pd.read_csv(P.P2_RESULTS / "audit" / "a2_hashes.csv", encoding="utf-8-sig")
    sha = dict(zip(meta.key, meta.sha256))

    # ---------------- Kaggle ----------------
    K = allk[["key", "cls", "is_g"]].merge(kk[["key", "vid", "source_group", "global_source"]], on="key", how="left")
    K["dataset"] = "kaggle"; K["video_or_clip"] = K.cls + "|" + K.vid.fillna("g")
    K["role"], K["label"], K["reason"] = "", "", ""
    for i, r in K.iterrows():
        if r.is_g:
            K.loc[i, ["role", "reason"]] = ["excluded", "still image / illustration / stock (g*)"]; continue
        key = (r.cls, r.vid)
        if key in KAGGLE_UNSUPPORTED:
            K.loc[i, ["role", "label", "reason"]] = ["test_unsupported", KAGGLE_UNSUPPORTED[key], "unsupported variation"]
        elif key in KAGGLE_AMBIGUOUS:
            K.loc[i, ["role", "label", "reason"]] = ["excluded", "", KAGGLE_AMBIGUOUS[key]]
        elif r.cls in OOD_CLASSES:
            K.loc[i, ["role", "label", "reason"]] = ["test_unknown_ood", r.cls.replace(" ", "_"), "held-out unknown class"]
        else:
            K.loc[i, "label"] = CLASS_NAME.get(r.cls, MERGE.get(r.cls, r.cls.replace(" ", "_")))
    known = K[K.role == ""]
    src = known.groupby(["global_source", "label"]).size().rename("frames").reset_index().rename(columns={"label": "cls"})
    split, cost = assign_splits(src, rng)
    assert split is not None, "no feasible source split"
    K.loc[K.role == "", "role"] = K.loc[K.role == "", "global_source"].map(split)

    # ---------------- ours (test only) ----------------
    fr = pd.read_csv(P.P2_RESULTS / "audit" / "a1_frames.csv", encoding="utf-8-sig").drop_duplicates("filename")
    var = pd.read_csv(P.P2_DATA / "stage4" / "our_video_variations.csv", encoding="utf-8")
    sg = pd.read_csv(P.P2_DATA / "ours_video_source_groups.csv", encoding="utf-8-sig").set_index("video")
    rows = []
    for r in fr.itertuples():
        v = our_variation(r.video, var)
        lab = {"barbell_back_squat": "back_squat", "flat_barbell_bench": "flat_bench"}.get(v.variation, v.variation)
        role = {"yes": "test_indomain_supported", "no": "test_unsupported", "unknown": "excluded"}[v.supported]
        grp = sg.source_group.get(r.video, "")
        grp = grp if isinstance(grp, str) and grp else f"ours|{r.video}"
        rows.append(dict(key=r.used_path, cls=r.exercise, dataset="ours", video_or_clip=r.video,
                         source_group=grp, global_source=grp,
                         role=role, label=lab, reason=f"variation={v.variation} ({v.confidence})",
                         form_label_csv=int(r.label)))
    O = pd.DataFrame(rows)

    M = pd.concat([K.drop(columns=["is_g", "vid"]), O], ignore_index=True)
    M["sha256"] = [sha.get(k) if d == "kaggle" else None for k, d in zip(M.key, M.dataset)]
    a1sha = dict(zip(fr.used_path, fr.sha256))
    M.loc[M.dataset == "ours", "sha256"] = M.loc[M.dataset == "ours", "key"].map(a1sha)
    assert M.key.is_unique and M.role.ne("").all()

    # ---------------- leakage checks ----------------
    leaks = M[M.role.isin(["train", "val", "test"])].groupby("global_source").role.nunique()
    assert (leaks == 1).all(), f"global source in >1 split: {leaks[leaks > 1]}"
    H = np.ascontiguousarray(np.load(P.P2_RESULTS / "audit" / "a2_hashes.npz")["d16"]).view(np.uint64)
    hk = {("ours" if s == "ours" else "kaggle", k): i for i, (s, k) in enumerate(zip(meta.source, meta.key))}
    our_key = dict(zip(fr.used_path, fr.filename))
    idx = [hk.get(("kaggle", k)) if d == "kaggle" else hk.get(("ours", our_key.get(k))) for k, d in zip(M.key, M.dataset)]
    M["_h"] = idx
    tr = M[M.role == "train"]._h.dropna().astype(int).values
    nd = {}
    for role in sorted(set(M.role) - {"train", "excluded"}):
        q = M[M.role == role]._h.dropna().astype(int).values
        best = np.full(len(q), 999)
        for s in range(0, len(q), 256):
            d = np.bitwise_count(H[q[s:s + 256], None, :] ^ H[None, tr, :]).sum(-1)
            best[s:s + 256] = d.min(1)
        nd[role] = {"frames": int(len(q)), "near_dup_to_train_d<=12": int((best <= 12).sum()),
                    "exact_dup_to_train": int((best == 0).sum())}
    M = M.drop(columns=["_h"])
    safe_io.write_csv(M, P.P2_DATA / "stage4" / "manifest_frames.csv")

    # ---------------- summaries ----------------
    s = (M.groupby(["role", "label"]).agg(frames=("key", "size"), clips=("video_or_clip", "nunique"),
                                          sources=("global_source", "nunique")).reset_index())
    safe_io.write_csv(s, OUT / "split_summary.csv")
    safe_io.write_csv(pd.DataFrame([{"role": k, **v} for k, v in nd.items()]), OUT / "split_leakage_check.csv")
    excl = M[M.role == "excluded"].groupby(["dataset", "reason"]).size().rename("frames").reset_index()
    safe_io.write_csv(excl, OUT / "excluded_summary.csv")
    h = hashlib.sha256(P.P2_DATA.joinpath("stage4", "manifest_frames.csv").read_bytes()).hexdigest().upper()
    safe_io.write_text(OUT / "manifest_frames.sha256", f"{h}  manifest_frames.csv\n")
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print(s.pivot_table(index="label", columns="role", values="sources", aggfunc="sum").fillna(0).astype(int))
    print(s.pivot_table(index="label", columns="role", values="frames", aggfunc="sum").fillna(0).astype(int))
    print(nd); print(excl); print("split cost", round(cost, 4))


if __name__ == "__main__":
    main()
