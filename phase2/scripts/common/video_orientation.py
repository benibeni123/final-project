"""
video_orientation.py — read-only orientation metadata for MP4/MOV files without ffprobe.

Parses the ISO-BMFF box tree (moov > trak > tkhd / mdia > hdlr) and returns, for the video track,
the 3x3 display matrix and the implied clockwise display rotation (0/90/180/270) — the same field
ffprobe reports as 'displaymatrix: rotation'. Never writes to the file.
Also: patch_rotation_copy() writes a COPY with a given display matrix (synthetic tests only; the
destination must be inside phase2 — enforced by safe_io).
"""
import struct
from pathlib import Path

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta"}


def _boxes(buf, start, end):
    i = start
    while i + 8 <= end:
        size, typ = struct.unpack(">I4s", buf[i:i + 8])
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", buf[i + 8:i + 16])[0]; hdr = 16
        elif size == 0:
            size = end - i
        if size < hdr: break
        yield typ, i, i + hdr, i + size
        i += size


def _find_tracks(buf):
    out = []
    for typ, s, b, e in _boxes(buf, 0, len(buf)):
        if typ != b"moov": continue
        for t2, s2, b2, e2 in _boxes(buf, b, e):
            if t2 != b"trak": continue
            tk, handler = None, None
            for t3, s3, b3, e3 in _boxes(buf, b2, e2):
                if t3 == b"tkhd": tk = (b3, e3)
                if t3 == b"mdia":
                    for t4, s4, b4, e4 in _boxes(buf, b3, e3):
                        if t4 == b"hdlr": handler = buf[b4 + 8:b4 + 12]
            out.append((tk, handler))
    return out


def _matrix_offset(buf, b3):
    version = buf[b3]
    # tkhd: version/flags(4) times... matrix after: v0: 4+4+4+4+4+4+8+2+2+2+2 = 40 ; v1: 4+8+8+4+4+8+8+2+2+2+2 = 52
    return b3 + (52 if version == 1 else 40)


def read_rotation(path):
    buf = Path(path).read_bytes()
    for tk, handler in _find_tracks(buf):
        if handler != b"vide" or tk is None: continue
        off = _matrix_offset(buf, tk[0])
        m = struct.unpack(">9i", buf[off:off + 36])
        a, b, c, d = (v / 65536.0 for v in m[:2] + m[3:5])     # 16.16 fixed point
        rot = {(1, 0, 0, 1): 0, (0, 1, -1, 0): 90, (-1, 0, 0, -1): 180, (0, -1, 1, 0): 270}.get(
            (round(a), round(b), round(c), round(d)), None)
        return {"matrix": m, "rotation_cw": rot}
    return {"matrix": None, "rotation_cw": None}


def patch_rotation_copy(src, dst, rotation_cw, safe_io):
    buf = bytearray(Path(src).read_bytes())
    a, b, c, d = {0: (1, 0, 0, 1), 90: (0, 1, -1, 0), 180: (-1, 0, 0, -1), 270: (0, -1, 1, 0)}[rotation_cw]
    for tk, handler in _find_tracks(bytes(buf)):
        if handler != b"vide" or tk is None: continue
        off = _matrix_offset(buf, tk[0])
        m = list(struct.unpack(">9i", buf[off:off + 36]))
        m[0], m[1], m[3], m[4] = a << 16, b << 16, c << 16, d << 16
        buf[off:off + 36] = struct.pack(">9i", *m)
    safe_io.write_bytes(dst, bytes(buf))
