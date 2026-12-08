"""
a2_hashes.py — SHA-256 + perceptual dHash (64-bit and 256-bit) for every image of:
  ours    : tag_image_final (one row per unique filename; the file training loaded)
  kaggle  : Kaggle dataset (OneDrive)
SHA-256 for ours/kaggle comes from the protection manifests (already computed, read-only).
Output: results/audit/a2_hashes.csv (+ .npz with the packed bit arrays).
"""
import csv, hashlib, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np, pandas as pd
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "audit"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def dhash_bits(gray, n):
    small = cv2.resize(gray, (n + 1, n), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def hash_image(buf):
    arr = np.frombuffer(buf, np.uint8)
    g = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    h, w = g.shape
    return np.packbits(dhash_bits(g, 8)), np.packbits(dhash_bits(g, 16)), w, h


def manifest(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["relpath"]: r["sha256"] for r in csv.DictReader(f)}


def main():
    rows, d8, d16 = [], [], []

    def add(meta, buf):
        r = hash_image(buf)
        if r is None:
            meta.update(ok=False, w=None, h=None)
            return meta, np.zeros(8, np.uint8), np.zeros(32, np.uint8)
        a, b, w, h = r
        meta.update(ok=True, w=w, h=h)
        return meta, a, b

    # ---- ours (replicates build_image_map: first path in os.walk order) ----
    man = manifest(P.BASELINE_MANIFEST)
    first = {}
    for dp, _, fns in os.walk(P.TAG_IMAGE_FINAL):
        for fn in fns:
            if fn.lower().endswith(IMG_EXT):
                first.setdefault(fn, os.path.join(dp, fn))
    def ours(item):
        fn, p = item
        meta = dict(source="ours", key=fn, group=fn.split("_frame_")[0],
                    path=os.path.relpath(p, P.FINAL), sha256=man[os.path.relpath(p, P.FINAL)])
        return add(meta, np.fromfile(p, np.uint8).tobytes())
    # ---- kaggle ----
    kman = manifest(P.KAGGLE_SNAPSHOT)
    def kag(rel):
        cls = rel.split(os.sep)[0]
        meta = dict(source="kaggle", key=rel, group=cls, path=rel, sha256=kman[rel])
        return add(meta, np.fromfile(P.KAGGLE_DATASET / rel, np.uint8).tobytes())

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(ours, sorted(first.items())))
        res += list(ex.map(kag, sorted(kman)))

    for meta, a, b in res:
        rows.append(meta); d8.append(a); d16.append(b)
    df = pd.DataFrame(rows)
    safe_io.write_csv(df, OUT / "a2_hashes.csv")
    with safe_io.open_write(OUT / "a2_hashes.npz", "wb") as f:
        np.savez_compressed(f, d8=np.stack(d8), d16=np.stack(d16))
    print(df.groupby("source").agg(n=("key", "size"), ok=("ok", "sum")))


if __name__ == "__main__":
    main()
