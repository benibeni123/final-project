"""
s40d_kaggle_source_summary.py — per-class summary of the MANUAL Kaggle source verification
(data/kaggle_manual_sources_squat_bench.csv + data/stage4/kaggle_manual_sources_other_classes.csv):
clips, frames, manual source groups, cross-class global sources, and the automatic estimate for
comparison. Output -> results/stage4/kaggle_source_summary.csv
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from common import paths as P, safe_io


def main():
    kk = pd.read_csv(P.P2_RESULTS / "audit" / "a3_kaggle_frames.csv", encoding="utf-8-sig")
    kk = kk[~kk.is_g].copy(); kk["vid"] = kk.vid.astype(str)
    a = pd.read_csv(P.P2_DATA / "kaggle_manual_sources_squat_bench.csv", encoding="utf-8")
    b = pd.read_csv(P.P2_DATA / "stage4" / "kaggle_manual_sources_other_classes.csv", encoding="utf-8")
    b = b[~((b.cls == "squat") & (b.source_group == "SQ-A"))]          # link row only
    a["global_source"] = a.source_group.map({"SQ-A": "G_ASIAN"})
    m = pd.concat([a[["cls", "source_group", "clips", "global_source"]],
                   b[["cls", "source_group", "clips", "global_source"]]], ignore_index=True)
    rows = []
    for r in m.itertuples():
        for c in str(r.clips).split(","):
            rows.append(dict(cls=r.cls, vid=c.strip(), source_group=f"{r.cls}|{r.source_group}",
                             global_source=r.global_source if isinstance(r.global_source, str) else f"{r.cls}|{r.source_group}"))
    cm = pd.DataFrame(rows)
    dup = cm.duplicated(["cls", "vid"]).sum()
    kk = kk.merge(cm, on=["cls", "vid"], how="left")
    missing = int(kk.source_group.isna().sum())
    auto = pd.read_csv(P.P2_RESULTS / "audit" / "a7_kaggle_source_summary.csv", encoding="utf-8-sig").set_index("cls")
    g = pd.read_csv(P.P2_RESULTS / "audit" / "a3_kaggle_frames.csv", encoding="utf-8-sig").groupby("cls").is_g.sum()
    s = kk.groupby("cls").agg(clips=("vid", "nunique"), frames=("key", "size"),
                              manual_sources=("source_group", "nunique"),
                              global_sources=("global_source", "nunique"),
                              largest_source_frames=("source_group", lambda x: x.value_counts().max())).reset_index()
    s["largest_source_share"] = (s.largest_source_frames / s.frames).round(2)
    s["auto_level2_estimate"] = s.cls.map(auto.level2_groups)
    s["g_still_images"] = s.cls.map(g).astype(int)
    shared = cm.groupby("global_source").cls.nunique()
    s["sources_shared_with_other_classes"] = s.cls.map(
        cm[cm.global_source.map(shared) > 1].groupby("cls").global_source.nunique()).fillna(0).astype(int)
    safe_io.write_csv(s, P.P2_RESULTS / "stage4" / "kaggle_source_summary.csv")
    safe_io.write_csv(kk[["key", "cls", "vid", "frame", "source_group", "global_source"]],
                      P.P2_DATA / "stage4" / "kaggle_frames_with_sources.csv")
    print(s.to_string()); print("unassigned frames:", missing, "| duplicated clip assignments:", int(dup))
    print("cross-class global sources:", shared[shared > 1].to_dict())


if __name__ == "__main__":
    main()
