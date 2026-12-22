"""Loader registry dispatching by magic bytes first, then file extension (S3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .csv_loader import read_csv_file
from .geotiff import read_geotiff
from .json_loader import read_json_file
from .netcdf_loader import read_netcdf
from .npy_loader import read_npy_file, read_npz_file

LoaderFn = Callable[[Path], dict[str, Any]]

MAGIC_SIGNATURES: list[tuple[bytes, str]] = [
    (b"II*\x00", "geotiff"),
    (b"MM\x00*", "geotiff"),
    (b"II+\x00", "geotiff"),
    (b"MM\x00+", "geotiff"),
    (b"\x89HDF\r\n\x1a\n", "netcdf"),
    (b"CDF\x01", "netcdf"),
    (b"CDF\x02", "netcdf"),
    (b"\x93NUMPY", "npy"),
]

EXT_MAP: dict[str, str] = {
    ".tif": "geotiff",
    ".tiff": "geotiff",
    ".csv": "csv",
    ".nc": "netcdf",
    ".json": "json",
    ".npy": "npy",
    ".npz": "npz",
}

LOADER_REGISTRY: dict[str, LoaderFn] = {}


def register_loader(fmt: str, fn: LoaderFn) -> None:
    LOADER_REGISTRY[fmt.lower()] = fn


def _register_defaults() -> None:
    register_loader("geotiff", read_geotiff)
    register_loader("csv", read_csv_file)
    register_loader("netcdf", read_netcdf)
    register_loader("json", read_json_file)
    register_loader("npy", read_npy_file)
    register_loader("npz", read_npz_file)


_register_defaults()


def sniff_format(path: str | Path) -> str:
    """Detect format using magic bytes first, then falling back to extension."""
    fp = Path(path)
    with fp.open("rb") as f:
        header = f.read(16)
    for sig, fmt in MAGIC_SIGNATURES:
        if header.startswith(sig):
            return fmt
    if header.startswith(b"PK\x03\x04"):
        if fp.suffix.lower() == ".npz":
            return "npz"
        import zipfile
        try:
            with zipfile.ZipFile(fp, "r") as zf:
                if any(name.endswith(".npy") for name in zf.namelist()):
                    return "npz"
        except (zipfile.BadZipFile, OSError):
            pass
    ext = fp.suffix.lower()
    if ext in EXT_MAP:
        return EXT_MAP[ext]
    raise ValueError(f"Unsupported file format for {fp} (magic={header[:8]!r}, ext='{ext}')")


def load_file(path: str | Path, fmt: str | None = None) -> dict[str, Any]:
    fp = Path(path)
    if not fp.is_file():
        raise FileNotFoundError(f"Data file not found: {fp}")
    resolved = fmt.lower() if fmt is not None else sniff_format(fp)
    if resolved not in LOADER_REGISTRY:
        raise ValueError(f"No loader registered for format '{resolved}'")
    return LOADER_REGISTRY[resolved](fp)
