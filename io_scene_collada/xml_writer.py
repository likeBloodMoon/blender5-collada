# SPDX-FileCopyrightText: 2009-2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exact OpenCOLLADA COLLADASW::StreamWriter-compatible XML writer.

Produces byte-for-byte identical formatting to Blender 4.5.1's OpenCOLLADA writer:
- UTF-8 XML declaration with LF line endings and no trailing newline after </COLLADA>
- 2-space indentation
- Self-closing empty elements (<tag .../>)
- Exact %.7g float/double formatting matching OpenCOLLADA's COLLADABU::Utils::toString
"""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable, Iterator, Sequence
from typing import BinaryIO

_F32_CHUNK = 4096
_F32_FMT_FULL = " ".join(["%.7g"] * _F32_CHUNK)
_F32_FMT_CACHE: dict[int, str] = {_F32_CHUNK: _F32_FMT_FULL}
_MAT16_FMT = " ".join(["%.7g"] * 16)
_INT_CHUNK = 262_144
_FLUSH_THRESHOLD = 524_288


def _get_f32_fmt(count: int) -> str:
    fmt = _F32_FMT_CACHE.get(count)
    if fmt is None:
        fmt = " ".join(["%.7g"] * count)
        if count <= 64:
            _F32_FMT_CACHE[count] = fmt
    return fmt


def f32(val: float) -> float:
    """Round a Python float (64-bit) to IEEE 754 32-bit float precision."""
    return struct.unpack("<f", struct.pack("<f", float(val)))[0]


def fmt_float(val: float, precision: int = 7) -> str:
    """Format a float/double matching OpenCOLLADA's COLLADABU::Utils::toString."""
    v = float(val)
    if math.isnan(v) or math.isinf(v):
        return "0"
    if v == 0.0:
        return "0"
    # OpenCOLLADA uses 6 sig figs in scientific notation (< 1e-4) and strips leading 0 in exponent
    if abs(v) < 1e-4 or abs(v) >= 1e7:
        s = f"{v:.6g}"
    else:
        s = f"{v:.{precision}g}"
    if s == "-0":
        return "0"
    if "e-0" in s:
        s = s.replace("e-0", "e-")
    elif "e+0" in s:
        s = s.replace("e+0", "e+")
    return s


def fmt_f32(val: float) -> str:
    """Format a 32-bit float matching OpenCOLLADA float output."""
    return fmt_float(f32(val), 7)


def fmt_matrix16(vals: Sequence[float]) -> str:
    """Fast formatter for 16-element COLLADA matrix values matching fmt_float()."""
    for v in vals:
        if not math.isfinite(v):
            return " ".join(fmt_float(x) for x in vals)
        if v != 0.0:
            av = -v if v < 0.0 else v
            if av < 1e-4 or av >= 1e7:
                return " ".join(fmt_float(x) for x in vals)
    return _MAT16_FMT % tuple(0.0 if x == 0.0 else x for x in vals)


def _fmt_f32_sanitized(v: float) -> str:
    """Fast formatter for already-float32, finite, +0-normalized scalars."""
    if v == 0.0:
        return "0"
    av = -v if v < 0.0 else v
    if av < 1e-4 or av >= 1e7:
        s = f"{v:.6g}"
        if "e-0" in s:
            return s.replace("e-0", "e-")
        if "e+0" in s:
            return s.replace("e+0", "e+")
        return s
    return f"{v:.7g}"


def _iter_f32_normal_chunks(lst: list[float], start: int, end: int, first: bool) -> Iterator[bytes]:
    """Yield space-separated ASCII bytes for normal-range floats lst[start:end]."""
    pos = start
    while pos < end:
        nxt = pos + _F32_CHUNK
        if nxt > end:
            nxt = end
        cnt = nxt - pos
        fmt = _F32_FMT_FULL if cnt == _F32_CHUNK else _get_f32_fmt(cnt)
        chunk_b = (fmt % tuple(lst[pos:nxt])).encode("ascii")
        if first:
            yield chunk_b
            first = False
        else:
            yield b" " + chunk_b
        pos = nxt


def iter_f32_array_bytes(arr) -> Iterator[bytes]:
    """Stream a 1D/ND numpy float32 array as space-separated OpenCOLLADA ASCII bytes."""
    import numpy as np

    a = np.asarray(arr, dtype=np.float32).ravel()
    n = a.size
    if n == 0:
        return
    if n < 64:
        if not np.isfinite(a).all():
            a = np.where(np.isfinite(a), a, np.float32(0.0))
        if (a == 0.0).any():
            a = a.copy()
            a[a == 0.0] = 0.0
        yield " ".join(map(_fmt_f32_sanitized, a.tolist())).encode("ascii")
        return

    # Process in 65,536-element slices so peak Python-list RAM stays bounded (< 3 MB)
    slice_len = 65_536
    first = True
    for start in range(0, n, slice_len):
        seg = a[start : start + slice_len]
        if not np.isfinite(seg).all():
            seg = np.where(np.isfinite(seg), seg, np.float32(0.0))
        if (seg == 0.0).any():
            seg = seg.copy()
            seg[seg == 0.0] = 0.0
        abs_s = np.abs(seg)
        sci_mask = (seg != 0.0) & ((abs_s < 1e-4) | (abs_s >= 1e7))
        lst = seg.tolist()
        m = len(lst)
        if not bool(sci_mask.any()):
            yield from _iter_f32_normal_chunks(lst, 0, m, first=first)
            first = False
        else:
            nz_sci = np.flatnonzero(sci_mask).tolist()
            pos = 0
            for si in nz_sci:
                if si > pos:
                    yield from _iter_f32_normal_chunks(lst, pos, si, first=first)
                    first = False
                sb = _fmt_f32_sanitized(lst[si]).encode("ascii")
                yield sb if first else (b" " + sb)
                first = False
                pos = si + 1
            if pos < m:
                yield from _iter_f32_normal_chunks(lst, pos, m, first=first)
                first = False


def fmt_f32_array(arr) -> str:
    """Format a 1D/ND numpy float32 array to space-separated OpenCOLLADA floats."""
    return b"".join(iter_f32_array_bytes(arr)).decode("ascii")


def iter_int_array_bytes(arr) -> Iterator[bytes]:
    """Stream a 1D/ND numpy integer array as space-separated ASCII bytes via vectorized NumPy."""
    import numpy as np

    a = np.asarray(arr).ravel()
    n = a.size
    if n == 0:
        return
    if n < 256 or not np.issubdtype(a.dtype, np.integer):
        yield " ".join(map(str, a.tolist())).encode("ascii")
        return

    mn = int(a.min())
    mx = int(a.max())
    if mn < 0 or mx >= 10_000_000_000:
        yield " ".join(map(str, a.tolist())).encode("ascii")
        return

    if mx < 10:
        nd = 1
    elif mx < 100:
        nd = 2
    elif mx < 1_000:
        nd = 3
    elif mx < 10_000:
        nd = 4
    elif mx < 100_000:
        nd = 5
    elif mx < 1_000_000:
        nd = 6
    elif mx < 10_000_000:
        nd = 7
    elif mx < 100_000_000:
        nd = 8
    elif mx < 1_000_000_000:
        nd = 9
    else:
        nd = 10

    p10 = [10**k for k in range(nd)]
    work_dtype = np.uint64 if nd == 10 else np.uint32
    for start in range(0, n, _INT_CHUNK):
        end = start + _INT_CHUNK
        is_last = end >= n
        c = a[start:end]
        m = c.size
        buf = np.empty((m, nd + 1), dtype=np.uint8)
        buf[:, nd] = 32  # ASCII space
        x = c.astype(work_dtype, copy=True)
        for col in range(nd - 1, 0, -1):
            q = x // 10
            buf[:, col] = (x - q * 10) + 48
            x = q
        buf[:, 0] = x + 48
        if nd == 1:
            raw = buf.tobytes()
        else:
            mask = np.ones((m, nd + 1), dtype=bool)
            for col in range(nd - 1):
                mask[:, col] = c >= p10[nd - 1 - col]
            raw = buf[mask].tobytes()
        yield raw[:-1] if is_last else raw


def fmt_int_array(arr) -> str:
    """Format a 1D/ND numpy integer array to space-separated ints."""
    return b"".join(iter_int_array_bytes(arr)).decode("ascii")


def fmt_int(val: int) -> str:
    return str(int(val))


def encode_xml(text: str) -> str:
    """Exact port of collada_internal.cpp encode_xml(), preserving tabs/newlines in attrs (#77)."""
    if not text:
        return ""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
        .replace("\t", "&#9;")
        .replace("\n", "&#10;")
        .replace("\r", "&#13;")
    )


_NL_INDENTS = tuple("\n" + "  " * i for i in range(64))


class ColladaStreamWriter:
    """Streaming XML writer matching OpenCOLLADA's COLLADASW::StreamWriter."""

    def __init__(self, stream: BinaryIO | None = None) -> None:
        self._stream: BinaryIO | None = stream
        self._str_chunks: list[str] = []
        self._str_len: int = 0
        self._bin_chunks: list[bytes] = []
        self._stack: list[str] = []
        self._open_tag_unclosed: bool = False
        self._has_text: bool = False

    def _emit_str(self, text: str) -> None:
        if not text:
            return
        self._str_chunks.append(text)
        self._str_len += len(text)
        if self._stream is not None and self._str_len >= _FLUSH_THRESHOLD:
            self._flush_str()

    def _flush_str(self) -> None:
        if not self._str_chunks:
            return
        encoded = "".join(self._str_chunks).encode("utf-8")
        self._str_chunks.clear()
        self._str_len = 0
        if self._stream is not None:
            self._stream.write(encoded)
        else:
            self._bin_chunks.append(encoded)

    def _finish_open_tag(self) -> None:
        if self._open_tag_unclosed:
            self._emit_str(">")
            self._open_tag_unclosed = False

    def start_document(self) -> None:
        self._emit_str(
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" '
            'version="1.4.1" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        )
        self._stack.append("COLLADA")
        self._open_tag_unclosed = False
        self._has_text = False

    def end_document(self) -> None:
        self._finish_open_tag()
        if self._stack and self._stack[-1] == "COLLADA":
            self._stack.pop()
        self._emit_str("\n</COLLADA>")
        self._flush_str()

    def open_element(self, name: str, attrs: Sequence[tuple[str, str]] | None = None) -> None:
        chunks = self._str_chunks
        if self._open_tag_unclosed:
            chunks.append(">")
            self._str_len += 1
        depth = len(self._stack)
        prefix = _NL_INDENTS[depth] if depth < 64 else ("\n" + "  " * depth)
        if attrs:
            n_attrs = len(attrs)
            if n_attrs == 1:
                k0, v0 = attrs[0]
                s = f'{prefix}<{name} {k0}="{v0}"'
            elif n_attrs == 2:
                (k0, v0), (k1, v1) = attrs
                s = f'{prefix}<{name} {k0}="{v0}" {k1}="{v1}"'
            elif n_attrs == 3:
                (k0, v0), (k1, v1), (k2, v2) = attrs
                s = f'{prefix}<{name} {k0}="{v0}" {k1}="{v1}" {k2}="{v2}"'
            else:
                s = f"{prefix}<{name}" + "".join(f' {k}="{v}"' for k, v in attrs)
        else:
            s = f"{prefix}<{name}"
        chunks.append(s)
        self._str_len += len(s)
        if self._stream is not None and self._str_len >= _FLUSH_THRESHOLD:
            self._flush_str()
        self._stack.append(name)
        self._open_tag_unclosed = True
        self._has_text = False

    def close_element(self) -> None:
        name = self._stack.pop()
        chunks = self._str_chunks
        if self._open_tag_unclosed:
            chunks.append("/>")
            self._str_len += 2
            self._open_tag_unclosed = False
        elif self._has_text:
            s = f"</{name}>"
            chunks.append(s)
            self._str_len += len(s)
        else:
            depth = len(self._stack)
            prefix = _NL_INDENTS[depth] if depth < 64 else ("\n" + "  " * depth)
            s = f"{prefix}</{name}>"
            chunks.append(s)
            self._str_len += len(s)
        if self._stream is not None and self._str_len >= _FLUSH_THRESHOLD:
            self._flush_str()
        self._has_text = False

    def append_text(self, text: str) -> None:
        self._finish_open_tag()
        self._emit_str(text)
        self._has_text = True

    def append_f32_array(self, arr) -> None:
        self._finish_open_tag()
        self._flush_str()
        stream = self._stream
        if stream is not None:
            for chunk in iter_f32_array_bytes(arr):
                stream.write(chunk)
        else:
            self._bin_chunks.extend(iter_f32_array_bytes(arr))
        self._has_text = True

    def append_int_array(self, arr, trailing_space: bool = False) -> None:
        self._finish_open_tag()
        self._flush_str()
        stream = self._stream
        wrote_any = False
        if stream is not None:
            for chunk in iter_int_array_bytes(arr):
                stream.write(chunk)
                wrote_any = True
            if trailing_space and wrote_any:
                stream.write(b" ")
        else:
            for chunk in iter_int_array_bytes(arr):
                self._bin_chunks.append(chunk)
                wrote_any = True
            if trailing_space and wrote_any:
                self._bin_chunks.append(b" ")
        self._has_text = True

    def append_values(self, values: Iterable[str]) -> None:
        self._finish_open_tag()
        joined = " ".join(values)
        if joined:
            self._emit_str(joined)
        self._has_text = True

    def write_element(
        self,
        name: str,
        text: str | None = None,
        attrs: Sequence[tuple[str, str]] | None = None,
    ) -> None:
        self.open_element(name, attrs)
        if text is not None:
            self.append_text(text)
        self.close_element()

    def write_extra_technique(
        self,
        profile: str,
        params: Sequence[tuple[str, str | None, str | None, str]],
    ) -> None:
        """Write <extra><technique profile="..."><tag sid="..." type="...">val</tag>...</technique></extra>.

        Each item in params is (tag_name, sid_or_none, type_or_none, text_value).
        """
        if not params:
            return
        self.open_element("extra")
        self.open_element("technique", [("profile", profile)])
        for tag_name, sid, ptype, text_val in params:
            attrs: list[tuple[str, str]] = []
            if sid is not None and sid != "":
                attrs.append(("sid", sid))
            if ptype is not None and ptype != "":
                attrs.append(("type", ptype))
            self.write_element(tag_name, text_val, attrs if attrs else None)
        self.close_element()
        self.close_element()

    def get_bytes(self) -> bytes:
        self._flush_str()
        return b"".join(self._bin_chunks)
