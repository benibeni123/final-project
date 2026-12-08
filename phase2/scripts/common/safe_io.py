"""
safe_io.py — the ONLY way Phase 2 code writes to disk.

Every function resolves the target path and raises PermissionError unless it lies
inside PHASE2. Reads are unrestricted; writes outside phase2 are impossible through here.
"""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True          # never drop __pycache__ next to original scripts

from .paths import PHASE2

_ROOT = Path(os.path.realpath(PHASE2))


def guard(path) -> Path:
    p = Path(os.path.realpath(Path(path)))
    try:
        p.relative_to(_ROOT)
    except ValueError:
        raise PermissionError(f"[safe_io] refused write outside phase2: {p}")
    return p


def makedirs(path) -> Path:
    p = guard(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _parent(path) -> Path:
    p = guard(path)
    makedirs(p.parent)
    return p


def open_write(path, mode="w", encoding="utf-8", **kw):
    assert any(c in mode for c in "wax"), mode
    p = _parent(path)
    if "b" in mode:
        return open(p, mode, **kw)
    return open(p, mode, encoding=encoding, **kw)


def write_text(path, text):
    with open_write(path) as f:
        f.write(text)


def write_json(path, obj, indent=2):
    with open_write(path) as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False, default=_json_default)


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):  return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.bool_,)):    return bool(o)
    if isinstance(o, np.ndarray):     return o.tolist()
    if isinstance(o, Path):           return str(o)
    raise TypeError(type(o))


def write_csv(df, path, **kw):
    p = _parent(path)
    kw.setdefault("index", False)
    kw.setdefault("encoding", "utf-8-sig")
    df.to_csv(p, **kw)


def save_fig(fig, path, **kw):
    p = _parent(path)
    kw.setdefault("dpi", 120)
    kw.setdefault("bbox_inches", "tight")
    fig.savefig(p, **kw)


def write_image(path, img_bgr, quality=92):
    """cv2.imwrite cannot handle Hebrew paths -> imencode + tofile."""
    import cv2
    p = _parent(path)
    ext = p.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img_bgr, params)
    if not ok:
        raise IOError(f"imencode failed: {p}")
    buf.tofile(str(p))


def write_bytes(path, data: bytes):
    with open_write(path, "wb") as f:
        f.write(data)
