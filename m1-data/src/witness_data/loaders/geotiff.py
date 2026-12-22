"""Pure-Python/NumPy baseline GeoTIFF reader and writer (no C library required).

Supports single-band uncompressed baseline TIFF (little- or big-endian) with
GeoTIFF ModelPixelScaleTag (33550), ModelTiepointTag (33922), GeoKeyDirectoryTag (34735),
and GDAL_NODATA (42113).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

# TIFF type IDs -> (struct code, byte size)
_TIFF_TYPES: dict[int, tuple[str, int]] = {
    1: ("B", 1),   # BYTE
    2: ("s", 1),   # ASCII
    3: ("H", 2),   # SHORT
    4: ("I", 4),   # LONG
    5: ("II", 8),  # RATIONAL
    12: ("d", 8),  # DOUBLE
}

_NP_TO_SAMPLE_FMT: list[tuple[np.dtype, int, int]] = [
    (np.dtype("float32"), 3, 32),
    (np.dtype("float64"), 3, 64),
    (np.dtype("int16"), 2, 16),
    (np.dtype("int32"), 2, 32),
    (np.dtype("uint8"), 1, 8),
    (np.dtype("uint16"), 1, 16),
    (np.dtype("uint32"), 1, 32),
]

_SAMPLE_FMT_TO_NP: dict[tuple[int, int], np.dtype] = {
    (sample_fmt, bits): dt for dt, sample_fmt, bits in _NP_TO_SAMPLE_FMT
}


def _parse_epsg(crs: str) -> tuple[int, bool]:
    """Return (epsg_code, is_geographic)."""
    text = str(crs).strip().upper()
    code = 0
    if text.startswith("EPSG:"):
        try:
            code = int(text.split(":", 1)[1])
        except ValueError:
            code = 0
    is_geo = code in (4326, 4269, 4267)
    return code, is_geo


def write_geotiff(
    path: str | Path,
    data: np.ndarray,
    crs: str = "EPSG:32610",
    res_m: float = 1.0,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
    nodata: float | None = None,
) -> Path:
    """Write a single-band uncompressed GeoTIFF with spatial tags."""
    arr = np.ascontiguousarray(data)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for GeoTIFF, got {arr.ndim}D")
    rows, cols = arr.shape
    sample_fmt = None
    bits = None
    for dt, sf, bp in _NP_TO_SAMPLE_FMT:
        if arr.dtype == dt:
            sample_fmt, bits = sf, bp
            break
    if sample_fmt is None or bits is None:
        arr = arr.astype(np.float32)
        sample_fmt, bits = 3, 32

    pixel_bytes = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes(order="C")

    epsg, is_geo = _parse_epsg(crs)
    model_type = 2 if is_geo else 1
    crs_key = 2048 if is_geo else 3072
    geokey_vals = (
        1, 1, 0, 2,
        1024, 0, 1, model_type,
        crs_key, 0, 1, epsg,
    )
    pixel_scale_bytes = struct.pack("<3d", float(res_m), float(res_m), 0.0)
    tiepoint_bytes = struct.pack("<6d", 0.0, 0.0, 0.0, float(origin_x), float(origin_y), 0.0)
    geokey_bytes = struct.pack(f"<{len(geokey_vals)}H", *geokey_vals)

    entries: list[tuple[int, int, int, bytes]] = []
    # Build entries sorted by tag ID (TIFF 6.0 requirement)
    extra_blobs: dict[int, bytes] = {}

    def add_inline(tag: int, ttype: int, count: int, val_bytes: bytes) -> None:
        entries.append((tag, ttype, count, val_bytes.ljust(4, b"\x00")))

    def add_ext(tag: int, ttype: int, count: int, blob: bytes) -> None:
        entries.append((tag, ttype, count, b""))
        extra_blobs[tag] = blob

    add_inline(256, 4, 1, struct.pack("<I", cols))
    add_inline(257, 4, 1, struct.pack("<I", rows))
    add_inline(258, 3, 1, struct.pack("<H", bits))
    add_inline(259, 3, 1, struct.pack("<H", 1))          # uncompressed
    add_inline(262, 3, 1, struct.pack("<H", 1))          # BlackIsZero
    add_inline(273, 4, 1, struct.pack("<I", 0))          # StripOffsets placeholder
    add_inline(277, 3, 1, struct.pack("<H", 1))          # SamplesPerPixel
    add_inline(278, 4, 1, struct.pack("<I", rows))       # RowsPerStrip
    add_inline(279, 4, 1, struct.pack("<I", len(pixel_bytes)))
    add_inline(339, 3, 1, struct.pack("<H", sample_fmt))
    add_ext(33550, 12, 3, pixel_scale_bytes)
    add_ext(33922, 12, 6, tiepoint_bytes)
    if epsg > 0:
        add_ext(34735, 3, len(geokey_vals), geokey_bytes)
    if nodata is not None:
        nd_bytes = (repr(float(nodata)) + "\x00").encode("ascii")
        if len(nd_bytes) <= 4:
            add_inline(42113, 2, len(nd_bytes), nd_bytes)
        else:
            add_ext(42113, 2, len(nd_bytes), nd_bytes)

    entries.sort(key=lambda e: e[0])
    ifd_offset = 8
    ifd_size = 2 + len(entries) * 12 + 4
    cursor = ifd_offset + ifd_size

    offsets: dict[int, int] = {}
    blob_chunks: list[bytes] = []
    for tag, _tt, _cnt, _vb in entries:
        if tag in extra_blobs:
            offsets[tag] = cursor
            blob = extra_blobs[tag]
            blob_chunks.append(blob)
            cursor += len(blob)

    pixel_offset = cursor
    ifd_buf = bytearray()
    ifd_buf += struct.pack("<H", len(entries))
    for tag, ttype, count, val_bytes in entries:
        if tag == 273:
            val_bytes = struct.pack("<I", pixel_offset)
        elif tag in offsets:
            val_bytes = struct.pack("<I", offsets[tag])
        ifd_buf += struct.pack("<HHI", tag, ttype, count) + val_bytes
    ifd_buf += struct.pack("<I", 0)  # next IFD = 0

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(b"II" + struct.pack("<HI", 42, ifd_offset))
        f.write(ifd_buf)
        for ch in blob_chunks:
            f.write(ch)
        f.write(pixel_bytes)
    return out


def read_geotiff(path: str | Path) -> dict[str, Any]:
    """Read a single-band uncompressed GeoTIFF into a dict with data + spatial metadata."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"File too small to be TIFF: {path}")
    bo_magic = raw[:2]
    if bo_magic == b"II":
        endian = "<"
    elif bo_magic == b"MM":
        endian = ">"
    else:
        raise ValueError(f"Invalid TIFF magic bytes in {path}: {bo_magic!r}")

    magic_num = struct.unpack(f"{endian}H", raw[2:4])[0]
    tags: dict[int, Any] = {}
    if magic_num == 42:
        ifd_offset = struct.unpack(f"{endian}I", raw[4:8])[0]
        if ifd_offset < 8 or ifd_offset + 2 > len(raw):
            raise ValueError(f"Invalid or truncated TIFF IFD offset {ifd_offset} in {path}")
        n_entries = struct.unpack(f"{endian}H", raw[ifd_offset : ifd_offset + 2])[0]
        if ifd_offset + 2 + n_entries * 12 > len(raw):
            raise ValueError(f"Truncated TIFF IFD entries in {path}")
        for i in range(n_entries):
            base = ifd_offset + 2 + i * 12
            tag, ttype, count = struct.unpack(f"{endian}HHI", raw[base : base + 8])
            val_field = raw[base + 8 : base + 12]
            if ttype not in _TIFF_TYPES:
                continue
            code, unit_sz = _TIFF_TYPES[ttype]
            total_sz = count * unit_sz
            if count == 0:
                tags[tag] = "" if ttype == 2 else []
                continue
            if total_sz <= 4:
                blob = val_field[:total_sz]
            else:
                off = struct.unpack(f"{endian}I", val_field)[0]
                if off + total_sz > len(raw):
                    raise ValueError(f"Truncated TIFF tag {tag} payload in {path}")
                blob = raw[off : off + total_sz]
            if ttype == 2:
                tags[tag] = blob.rstrip(b"\x00").decode("ascii", errors="replace")
            elif ttype == 5:
                nums = struct.unpack(f"{endian}{count * 2}I", blob)
                vals_r = []
                for j in range(count):
                    denom = nums[2 * j + 1]
                    if denom == 0:
                        raise ValueError(f"Zero denominator in TIFF RATIONAL tag {tag} of {path}")
                    vals_r.append(nums[2 * j] / denom)
                tags[tag] = vals_r
            else:
                vals = struct.unpack(f"{endian}{count}{code}", blob)
                tags[tag] = vals[0] if count == 1 else list(vals)
    elif magic_num == 43:
        # BigTIFF classic uncompressed reader (64-bit offsets, 20-byte IFD entries)
        if len(raw) < 16:
            raise ValueError(f"Truncated BigTIFF header in {path}")
        off_bytes, reserved, ifd_offset = struct.unpack(f"{endian}HHQ", raw[4:16])
        if off_bytes != 8 or reserved != 0:
            raise ValueError(f"Unsupported BigTIFF header parameters in {path}")
        if ifd_offset < 16 or ifd_offset + 8 > len(raw):
            raise ValueError(f"Invalid or truncated BigTIFF IFD offset {ifd_offset} in {path}")
        n_entries = struct.unpack(f"{endian}Q", raw[ifd_offset : ifd_offset + 8])[0]
        if ifd_offset + 8 + n_entries * 20 > len(raw):
            raise ValueError(f"Truncated BigTIFF IFD entries in {path}")
        big_types = dict(_TIFF_TYPES)
        big_types[16] = ("Q", 8)  # LONG8
        for i in range(n_entries):
            base = ifd_offset + 8 + i * 20
            tag, ttype, count = struct.unpack(f"{endian}HHQ", raw[base : base + 12])
            val_field = raw[base + 12 : base + 20]
            if ttype not in big_types:
                continue
            code, unit_sz = big_types[ttype]
            total_sz = count * unit_sz
            if count == 0:
                tags[tag] = "" if ttype == 2 else []
                continue
            if total_sz <= 8:
                blob = val_field[:total_sz]
            else:
                off = struct.unpack(f"{endian}Q", val_field)[0]
                if off + total_sz > len(raw):
                    raise ValueError(f"Truncated BigTIFF tag {tag} payload in {path}")
                blob = raw[off : off + total_sz]
            if ttype == 2:
                tags[tag] = blob.rstrip(b"\x00").decode("ascii", errors="replace")
            elif ttype == 5:
                nums = struct.unpack(f"{endian}{count * 2}I", blob)
                vals_r = []
                for j in range(count):
                    denom = nums[2 * j + 1]
                    if denom == 0:
                        raise ValueError(f"Zero denominator in BigTIFF RATIONAL tag {tag} of {path}")
                    vals_r.append(nums[2 * j] / denom)
                tags[tag] = vals_r
            else:
                vals = struct.unpack(f"{endian}{count}{code}", blob)
                tags[tag] = vals[0] if count == 1 else list(vals)
    else:
        raise ValueError(f"Unsupported TIFF version magic {magic_num} in {path}")

    for req_tag in (256, 257, 273, 279):
        if req_tag not in tags:
            raise ValueError(f"Missing required TIFF tag {req_tag} in {path}")
    if any(t in tags for t in (322, 323, 324, 325)):
        raise ValueError(f"Tiled TIFF not supported without rasterio/tifffile: {path}")
    if int(tags.get(284, 1)) != 1:
        raise ValueError(f"PlanarConfiguration={tags[284]} not supported in {path}")
    if int(tags.get(317, 1)) != 1:
        raise ValueError(f"TIFF Predictor={tags[317]} not supported in {path}")

    samples_per_pixel = int(tags.get(277, 1))
    if samples_per_pixel != 1:
        raise ValueError(f"Multi-band TIFF (SamplesPerPixel={samples_per_pixel}) not supported without rasterio/tifffile")
    cols = int(tags[256])
    rows = int(tags[257])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Invalid TIFF dimensions ({rows}, {cols}) in {path}")
    bits = int(tags.get(258, 32))
    compression = int(tags.get(259, 1))
    if compression != 1:
        raise ValueError(f"Compressed TIFF (compression={compression}) not supported without rasterio/tifffile")
    sample_fmt = int(tags.get(339, 3 if bits in (32, 64) else 1))
    np_dt = _SAMPLE_FMT_TO_NP.get((sample_fmt, bits))
    if np_dt is None:
        raise ValueError(f"Unsupported GeoTIFF sample format={sample_fmt}, bits={bits}")

    strip_offsets = tags[273]
    strip_counts = tags[279]
    if isinstance(strip_offsets, int):
        strip_offsets = [strip_offsets]
    if isinstance(strip_counts, int):
        strip_counts = [strip_counts]
    if len(strip_offsets) != len(strip_counts):
        raise ValueError(f"Mismatched StripOffsets ({len(strip_offsets)}) vs StripByteCounts ({len(strip_counts)}) in {path}")
    chunks: list[bytes] = []
    for o, c in zip(strip_offsets, strip_counts):
        oi, ci = int(o), int(c)
        if oi < 0 or ci < 0 or oi + ci > len(raw):
            raise ValueError(f"Out-of-bounds TIFF strip (offset={oi}, count={ci}, len={len(raw)}) in {path}")
        chunks.append(raw[oi : oi + ci])
    buf = b"".join(chunks)
    expected_bytes = rows * cols * np_dt.itemsize
    if len(buf) != expected_bytes:
        raise ValueError(f"TIFF pixel payload size {len(buf)} != expected {expected_bytes} ({rows}x{cols}x{np_dt.itemsize}) in {path}")
    arr = np.frombuffer(buf, dtype=np_dt.newbyteorder(endian)).reshape((rows, cols))
    arr = np.ascontiguousarray(arr.astype(np_dt, copy=True))

    res_x, res_y = 1.0, 1.0
    if 33550 in tags and len(tags[33550]) >= 2:
        res_x = float(tags[33550][0])
        res_y = float(tags[33550][1])
    origin_x, origin_y = 0.0, 0.0
    if 33922 in tags and len(tags[33922]) >= 5:
        origin_x = float(tags[33922][3])
        origin_y = float(tags[33922][4])
    crs = ""
    if 34735 in tags and isinstance(tags[34735], list) and len(tags[34735]) >= 4:
        gk = tags[34735]
        n_keys = int(gk[3])
        for j in range(n_keys):
            idx = 4 + j * 4
            if idx + 3 < len(gk) and gk[idx] in (2048, 3072):
                code = int(gk[idx + 3])
                if code > 0:
                    crs = f"EPSG:{code}"
                    break
    nodata = None
    if 42113 in tags:
        try:
            nodata = float(str(tags[42113]).strip())
        except ValueError:
            nodata = None

    return {
        "format": "geotiff",
        "path": str(path),
        "data": arr,
        "shape": arr.shape,
        "crs": crs,
        "res_m": res_x,
        "res_y_m": res_y,
        "origin_x": origin_x,
        "origin_y": origin_y,
        "nodata": nodata,
    }
