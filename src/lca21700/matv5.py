"""Minimal reader for MATLAB v5 MAT-files (no SciPy needed).

Supports what the Wildfeuer et al. (2023) check-up files use: top-level struct variables whose fields
are numeric arrays; compressed (miCOMPRESSED) elements; little-endian files. Non-numeric fields
(objects, cells, chars) are skipped and returned as None.

    data = read_mat("file.mat")          # {"Dataset": {"Time": [...], "U": [...], ...}}
"""

from __future__ import annotations

import struct
import zlib
from array import array

_NUM = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "f", 9: "d", 12: "q", 13: "Q"}
_SIZE = {1: 1, 2: 1, 3: 2, 4: 2, 5: 4, 6: 4, 7: 4, 9: 8, 12: 8, 13: 8}
miINT8, miINT32, miUINT32, miMATRIX, miCOMPRESSED = 1, 5, 6, 14, 15
mxSTRUCT, mxOBJECT, mxCELL, mxCHAR = 2, 3, 1, 4


def _tag(buf: bytes, pos: int):
    t, n = struct.unpack_from("<II", buf, pos)
    if t >> 16:  # small data element
        return t & 0xFFFF, t >> 16, pos + 4, pos + 8
    return t, n, pos + 8, pos + 8 + n + ((8 - n % 8) % 8)


def _numeric(buf, pos):
    typ, n, start, nxt = _tag(buf, pos)
    a = array(_NUM[typ])
    a.frombytes(buf[start:start + n])
    return list(a), nxt


def _matrix(buf: bytes, pos: int, end: int):
    """Parse the body of a miMATRIX element; returns (name, value)."""
    typ, n, start, _ = _tag(buf, pos)               # array flags
    cls = struct.unpack_from("<I", buf, start)[0] & 0xFF
    pos = start + 8
    dims, pos = _numeric(buf, pos)
    typ, n, start, pos = _tag(buf, pos)             # name
    name = buf[start:start + n].decode("latin-1")
    if cls == mxSTRUCT:
        _, _, s, pos = _tag(buf, pos)
        flen = struct.unpack_from("<i", buf, s)[0]
        _, n, s, pos = _tag(buf, pos)
        raw = buf[s:s + n]
        fields = [raw[i:i + flen].split(b"\0")[0].decode() for i in range(0, n, flen)]
        out = {}
        nel = 1
        for d in dims:
            nel *= d
        for _ in range(nel):
            for f in fields:
                t, ln, s, nxt = _tag(buf, pos)
                out[f] = _matrix(buf, s, s + ln)[1] if t == miMATRIX and ln else None
                pos = nxt
        return name, out
    if cls in (mxOBJECT, mxCELL, mxCHAR) or cls > 15:
        return name, None
    re_, pos = _numeric(buf, pos)
    return name, re_


def read_mat(path) -> dict:
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw[126:128] != b"IM":
        raise ValueError("only little-endian MAT v5 files are supported")
    pos, out = 128, {}
    while pos + 8 <= len(raw):
        typ, n, start, nxt = _tag(raw, pos)
        if typ == miCOMPRESSED:
            body = zlib.decompress(raw[start:start + n])
            t, ln, s, _ = _tag(body, 0)
            if t == miMATRIX:
                name, val = _matrix(body, s, s + ln)
                out[name] = val
        elif typ == miMATRIX:
            name, val = _matrix(raw, start, start + n)
            out[name] = val
        pos = nxt
    return out
