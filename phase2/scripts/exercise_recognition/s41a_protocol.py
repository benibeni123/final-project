"""
s41a_protocol.py — Stage 4.1 pre-registration (written before any feature or result exists).
Freezes data scope, fold assignment rule, head, orientation strategies, threshold rule and the
model-selection rule; records SHA-256 of the manifest. Refuses to overwrite.
Output -> results/stage4_1/protocol.json
"""
import datetime as dt, hashlib, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "stage4_1" / "protocol.json"

PROTOCOL = {
    "stage": "4.1 frozen-backbone comparison (approved by Ben 2026-10-29)",
    "data_scope": {
        "used": "manifest rows with dataset=kaggle and role in {train,val} (development pool only)",
        "never_opened": ["role=test (Kaggle held-out)", "test_indomain_supported", "test_unsupported",
                         "test_unknown_ood", "excluded"],
        "classes": "15 labels of the manifest; biceps_curl = barbell biceps curl + hammer curl "
                   "(original class kept in manifest column 'cls', reversible)",
    },
    "folds": {
        "unit": "global_source (cross-class channels kept whole)",
        "K": 5,
        "rule": "seeded random search (seed 42, 20000 draws) over assignments of global sources to 5 folds; "
                "feasible only if, for every class, its development sources span >= 2 folds (every held-out "
                "source has >= 1 training source of its class = leave-source-out for 2-3-source classes); "
                "choose the feasible assignment with the most balanced fold sizes (clips)",
        "source_level_oof": "every development clip/source is predicted exactly once, by a head that never saw its global source",
    },
    "backbones": {
        "B0_imagenet": "torchvision efficientnet_b0 IMAGENET1K_V1, input 224",
        "V2S_imagenet": "torchvision efficientnet_v2_s IMAGENET1K_V1 (cached file, SHA-256 DD5FE13B...), input 384",
        "V2S_hybrid_f0..f4": "backbone of best_hybrid_fold{k}.pth (hash-verified, strict load), input 384",
        "preprocessing": "PIL RGB -> Resize((S,S)) squash (as in HybridModel training) -> ImageNet normalisation; "
                         "global-average-pooled 1280-d features; FP16 autocast; frozen, eval mode",
    },
    "head": {
        "type": "multinomial logistic regression (one linear layer) on standardised features",
        "training": "full-batch Adam lr 1e-2, 300 epochs, weight decay 1e-3, class-balanced cross-entropy, seed 42",
        "frame_cap": "<= 20 frames per clip in training (seeded); evaluation uses all frames",
        "identical_for_all_backbones": True,
    },
    "orientation": {
        "dev_simulation": "each validation clip is rotated by a seeded random angle in {0,90,270} (constant "
                          "within clip, like a sideways phone video); also reported on upright clips",
        "strategies": {
            "none": "head trained on upright frames; test frames as given",
            "aug4": "head trained on all 4 rotations; test frames as given",
            "aug4_tta_mean": "aug4 head; clip probabilities averaged over the 4 rotations (no selection)",
            "orient_head": "separate 4-way rotation head trained on training folds; per clip the most likely "
                           "rotation is undone, then the upright head classifies",
            "maxconf_tta": "upright head; per clip the rotation with highest max-probability is used "
                           "(evaluated only to quantify the confidence-inflation risk Ben raised)",
        },
        "selection": "strategy chosen on rotated-simulation development OOF with the same rule as models "
                     "(below), using the mean over the 7 backbones; frozen before any test set is opened",
    },
    "clip_decision": "mean of frame probabilities over the clip -> argmax class",
    "routing": {
        "definition": "clip routed to form model if argmax in {back_squat, flat_bench} AND its mean probability >= tau",
        "tau_selection": "cross-fitted: for fold k, tau = smallest value on a 0.01 grid such that false routing of "
                         "other-known-class clips <= 5% on the OOF predictions of the OTHER folds; applied to fold k",
        "populations_reported_separately_later": ["other known classes", "unknown/OOD classes",
                                                  "unsupported squat/bench variations"],
    },
    "metrics_dev": {
        "primary_safety": "false-routing rate: other-known clips routed to back_squat/flat_bench",
        "primary_usability": "correct-routing recall of back_squat clips and of flat_bench clips",
        "secondary": ["clip-level macro-F1 (15 classes)", "per-class clip recall", "source-level recall "
                      "(majority of a source's clips correct)", "frame-to-clip decision agreement (stability)",
                      "latency / VRAM / parameters / file size on RTX 5070 laptop"],
        "uncertainty": "95% percentile bootstrap over global sources (B=2000, seed 42); classes with < 5 "
                       "development sources reported as 'x of n sources', no percentage CI",
    },
    "model_selection_rule": "among backbones whose cross-fitted false-routing <= 5%, choose the highest mean "
                            "correct-routing recall (squat, bench averaged); if two candidates' difference is within "
                            "the bootstrap CI half-width, prefer the cheaper one (latency); macro-F1 is a tie-breaker",
    "compute": {"latency": "batch 1, FP16, 50 warm-up + 300 timed iterations, CUDA-synchronised, median ms",
                "memory": "torch.cuda.max_memory_allocated during the timed loop"},
    "stop": "after 4.1 results; no held-out test set opened; Stage 4.2 not approved",
}


def main():
    if OUT.exists():
        sys.exit("[refuse] protocol.json exists (pre-registration is immutable)")
    man = P.P2_DATA / "stage4" / "manifest_frames.csv"
    PROTOCOL["created"] = dt.datetime.now().isoformat(timespec="seconds")
    PROTOCOL["manifest_sha256"] = hashlib.sha256(man.read_bytes()).hexdigest().upper()
    safe_io.write_json(OUT, PROTOCOL)
    print("written", OUT, PROTOCOL["manifest_sha256"][:16])


if __name__ == "__main__":
    main()
