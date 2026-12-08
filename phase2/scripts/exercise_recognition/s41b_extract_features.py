"""
s41b_extract_features.py — frozen features of the 7 backbones for the DEVELOPMENT pool only
(manifest dataset=kaggle, role in {train,val}); 4 rotations per frame (0/90/180/270 deg CCW).
Held-out test rows are never read. Original images are only read.
  * B0 ImageNet weights: downloaded once into phase2/models/pretrained/torch_hub (approved)
  * V2-S ImageNet weights: read-only from the existing user cache, SHA-256 verified
  * HybridModel backbones: hash-verified checkpoints, strict load, memory only
Output -> results/stage4_1/features/<backbone>.npy (float16 [N,4,1280]) + dev_index.csv
"""
import hashlib, json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights, efficientnet_v2_s
from common import paths as P, safe_io
from common.hybrid_model import load_fold

OUT = P.P2_RESULTS / "stage4_1" / "features"
HUB = P.P2_MODELS / "pretrained" / "torch_hub"
V2S_CACHE = Path(os.path.expanduser("~")) / ".cache" / "torch" / "hub" / "checkpoints" / "efficientnet_v2_s-dd5fe13b.pth"
V2S_SHA = "DD5FE13B1D60EC15317CCC8CA158186E134D3366C3DDE9CB9A4E301F2DC66C74"
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
BATCH = 16


def tfm(size):
    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), NORM])


def load_backbones(device):
    bbs = {}
    safe_io.makedirs(HUB); torch.hub.set_dir(str(safe_io.guard(HUB)))
    m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier = torch.nn.Identity(); bbs["B0_imagenet"] = (m, 224)
    raw = V2S_CACHE.read_bytes()
    assert hashlib.sha256(raw).hexdigest().upper() == V2S_SHA, "V2-S cache hash mismatch"
    import io
    m = efficientnet_v2_s(weights=None)
    m.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True), strict=True)
    m.classifier = torch.nn.Identity(); bbs["V2S_imagenet"] = (m, 384)
    for k in range(5):
        model, _, _ = load_fold(k, torch.device("cpu"))
        bbs[f"V2S_hybrid_f{k}"] = (model.backbone, 384)
    for name, (m, _) in bbs.items():
        m.to(device).eval()
        for p in m.parameters(): p.requires_grad_(False)
    return bbs


def main():
    device = torch.device("cuda")
    M = pd.read_csv(P.P2_DATA / "stage4" / "manifest_frames.csv", encoding="utf-8-sig", low_memory=False)
    D = M[(M.dataset == "kaggle") & M.role.isin(["train", "val"])].reset_index(drop=True)
    assert not D.role.isin(["test"]).any()
    D["frame_no"] = D.key.str.extract(r"(\d{5})\.jpg$")[0].astype(int)
    safe_io.write_csv(D[["key", "cls", "label", "video_or_clip", "source_group", "global_source", "role", "frame_no"]],
                      OUT / "dev_index.csv")
    bbs = load_backbones(device)
    tf = {s: tfm(s) for s in (224, 384)}
    feats = {n: np.zeros((len(D), 4, 1280), np.float16) for n in bbs}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(D), BATCH):
            imgs = [Image.open(P.KAGGLE_DATASET / k).convert("RGB") for k in D.key[s:s + BATCH]]
            rots = [im.rotate(90 * r, expand=True) for im in imgs for r in range(4)]   # [img0 r0..r3, img1 ...]
            for size in (224, 384):
                x = torch.stack([tf[size](im) for im in rots]).to(device)
                for n, (m, sz) in bbs.items():
                    if sz != size: continue
                    f = m(x).float().cpu().numpy().reshape(len(imgs), 4, -1)
                    feats[n][s:s + len(imgs)] = f
            if (s // BATCH) % 50 == 0:
                print(f"{s}/{len(D)}", flush=True)
    for n, f in feats.items():
        with safe_io.open_write(OUT / f"{n}.npy", "wb") as fh:
            np.save(fh, f)
    b0 = next(HUB.rglob("efficientnet_b0*.pth"))
    info = {"n_frames": len(D), "n_clips": int(D.video_or_clip.nunique()),
            "n_global_sources": int(D.global_source.nunique()),
            "b0_weights_file": str(b0.relative_to(P.PHASE2)),
            "b0_sha256": hashlib.sha256(b0.read_bytes()).hexdigest().upper(), "v2s_imagenet_sha256": V2S_SHA}
    safe_io.write_json(OUT / "extraction_info.json", info)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
