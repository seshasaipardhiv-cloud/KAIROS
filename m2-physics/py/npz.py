"""Small standard-library NumPy .npz codec for contract numeric arrays."""

from __future__ import annotations

import ast
import math
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_DTYPE_FORMATS = {
    "<f4": ("f", 4),
    "<f8": ("d", 8),
    "<i1": ("b", 1),
    "|i1": ("b", 1),
    "<i2": ("h", 2),
    "<i4": ("i", 4),
    "<i8": ("q", 8),
    "|u1": ("B", 1),
    "<u1": ("B", 1),
    "<u8": ("Q", 8),
}
_MAGIC = b"\x93NUMPY"


@dataclass(frozen=True)
class NpyArray:
    dtype: str
    shape: tuple[int, ...]
    data: bytes

    def __post_init__(self) -> None:
        if self.dtype not in _DTYPE_FORMATS:
            raise ValueError(f"unsupported NPY dtype: {self.dtype}")
        if any(isinstance(size, bool) or not isinstance(size, int) or size < 0 for size in self.shape):
            raise ValueError("array shape must contain nonnegative integers")
        expected = math.prod(self.shape) * _DTYPE_FORMATS[self.dtype][1]
        if len(self.data) != expected:
            raise ValueError(f"array data has {len(self.data)} bytes; expected {expected}")

    @classmethod
    def from_values(
        cls, dtype: str, shape: tuple[int, ...], values: Iterable[int | float]
    ) -> NpyArray:
        if dtype not in _DTYPE_FORMATS:
            raise ValueError(f"unsupported NPY dtype: {dtype}")
        format_code, _ = _DTYPE_FORMATS[dtype]
        materialized = tuple(values)
        if len(materialized) != math.prod(shape):
            raise ValueError("value count does not match array shape")
        data = struct.pack("<" + format_code * len(materialized), *materialized)
        return cls(dtype=dtype, shape=shape, data=data)

    def values(self) -> list[int | float]:
        if not self.data:
            return []
        format_code, _ = _DTYPE_FORMATS[self.dtype]
        return [item[0] for item in struct.iter_unpack("<" + format_code, self.data)]

    def to_npy(self) -> bytes:
        header_text = repr(
            {
                "descr": self.dtype,
                "fortran_order": False,
                "shape": self.shape,
            }
        )
        header = header_text.encode("latin1")
        padding = (-(10 + len(header) + 1)) % 16
        header += b" " * padding + b"\n"
        if len(header) > 0xFFFF:
            raise ValueError("NPY v1 header is too large")
        return _MAGIC + b"\x01\x00" + struct.pack("<H", len(header)) + header + self.data

    @classmethod
    def from_npy(cls, content: bytes) -> NpyArray:
        if content[:6] != _MAGIC or len(content) < 10:
            raise ValueError("invalid NPY magic or truncated header")
        major, minor = content[6], content[7]
        if (major, minor) == (1, 0):
            header_length = struct.unpack_from("<H", content, 8)[0]
            header_start = 10
            encoding = "latin1"
        elif (major, minor) in ((2, 0), (3, 0)):
            if len(content) < 12:
                raise ValueError("truncated NPY v2/v3 header")
            header_length = struct.unpack_from("<I", content, 8)[0]
            header_start = 12
            encoding = "utf-8" if major == 3 else "latin1"
        else:
            raise ValueError(f"unsupported NPY version: {major}.{minor}")

        header_end = header_start + header_length
        if header_end > len(content):
            raise ValueError("truncated NPY header")
        header = ast.literal_eval(content[header_start:header_end].decode(encoding).strip())
        if not isinstance(header, dict) or header.get("fortran_order") is not False:
            raise ValueError("NPY array must be C-contiguous")
        shape = header.get("shape")
        if isinstance(shape, int):
            shape = (shape,)
        if not isinstance(shape, tuple):
            raise ValueError("invalid NPY shape")
        return cls(
            dtype=header.get("descr"),
            shape=shape,
            data=content[header_end:],
        )


def read_npz(path: str | Path) -> dict[str, NpyArray]:
    arrays: dict[str, NpyArray] = {}
    with zipfile.ZipFile(path, "r") as archive:
        for member in archive.infolist():
            if not member.filename.endswith(".npy"):
                continue
            name = member.filename[:-4]
            if not name or "/" in name or name in arrays:
                raise ValueError(f"invalid or duplicate NPZ array name: {name!r}")
            arrays[name] = NpyArray.from_npy(archive.read(member))
    if not arrays:
        raise ValueError(f"NPZ archive contains no arrays: {path}")
    return arrays


def write_npz(
    path: str | Path,
    arrays: dict[str, NpyArray],
    extra_members: dict[str, bytes] | None = None,
) -> None:
    if not arrays:
        raise ValueError("cannot write an empty NPZ archive")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, array in sorted(arrays.items()):
            if not name or "/" in name or name.endswith(".npy"):
                raise ValueError(f"invalid NPZ array name: {name!r}")
            _write_member(archive, f"{name}.npy", array.to_npy())
        for name, content in sorted((extra_members or {}).items()):
            if not name or "/" in name or name.endswith(".npy"):
                raise ValueError(f"invalid NPZ extra member name: {name!r}")
            _write_member(archive, name, content)


def _write_member(archive: zipfile.ZipFile, name: str, content: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    info.create_system = 3
    info.external_attr = 0o600 << 16
    archive.writestr(info, content)
