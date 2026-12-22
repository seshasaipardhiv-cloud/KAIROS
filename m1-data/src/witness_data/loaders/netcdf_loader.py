"""NetCDF reader and writer supporting NetCDF-3 classic (scipy) and NetCDF-4/HDF5 (optional)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import netcdf_file


def write_netcdf(
    path: str | Path,
    variables: dict[str, np.ndarray],
    attrs: dict[str, Any] | None = None,
) -> Path:
    """Write a NetCDF file (uses NetCDF-4 via h5netcdf if h5py is available, else NetCDF-3 via scipy)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(attrs or {})

    import importlib.util

    if importlib.util.find_spec("h5py") and importlib.util.find_spec("xarray") and importlib.util.find_spec("h5netcdf"):
        import xarray as xr

        data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
        for name, arr in variables.items():
            c = np.ascontiguousarray(arr)
            dims = tuple(("row", "col")[i] if c.ndim == 2 else f"dim_{name}_{i}" for i in range(c.ndim))
            data_vars[name] = (dims, c)
        ds = xr.Dataset(data_vars=data_vars, attrs=meta)
        ds.to_netcdf(out, engine="h5netcdf")
        return out

    # Fallback: real NetCDF-3 classic (CDF\x01) via scipy.io.netcdf_file
    with netcdf_file(str(out), mode="w", version=1) as nc:
        for k, v in meta.items():
            if isinstance(v, (str, bytes, int, float, np.number)):
                setattr(nc, k, v)
            else:
                setattr(nc, k, json.dumps(v, sort_keys=True))
        created_dims: dict[str, int] = {}
        for name, arr in sorted(variables.items()):
            c = np.ascontiguousarray(arr)
            # NetCDF-3 supports float64/float32/int32/int16/int8/uint8->int16 (preserve orig dtype attr)
            orig_dtype = str(c.dtype)
            if c.dtype == np.uint8:
                c = c.astype(np.int16)
            elif c.dtype == np.bool_:
                c = c.astype(np.int8)
            elif c.dtype == np.uint16:
                c = c.astype(np.int32)
            elif c.dtype in (np.int64, np.uint32, np.uint64):
                raise ValueError(f"NetCDF-3 classic cannot losslessly store dtype {c.dtype} for variable '{name}'; install h5py/netCDF4 or cast explicitly")
            elif c.dtype not in (np.float64, np.float32, np.int32, np.int16, np.int8):
                c = c.astype(np.float32)
            dims: list[str] = []
            for i, sz in enumerate(c.shape):
                dname = ("row", "col")[i] if c.ndim == 2 else f"dim_{name}_{i}"
                if dname not in created_dims:
                    nc.createDimension(dname, int(sz))
                    created_dims[dname] = int(sz)
                elif created_dims[dname] != int(sz):
                    dname = f"dim_{name}_{i}"
                    nc.createDimension(dname, int(sz))
                    created_dims[dname] = int(sz)
                dims.append(dname)
            var = nc.createVariable(name, c.dtype.char, tuple(dims))
            var[:] = c
            if orig_dtype in ("uint8", "bool", "uint16"):
                var._orig_dtype = orig_dtype
    return out


def _decode_attr(val: Any) -> Any:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.generic):
        return val.item()
    return val


def read_netcdf(path: str | Path) -> dict[str, Any]:
    """Read NetCDF-3 classic (scipy) or NetCDF-4/HDF5 (xarray+h5netcdf/netCDF4)."""
    fp = Path(path)
    with fp.open("rb") as f:
        magic = f.read(8)

    if magic.startswith((b"CDF\x01", b"CDF\x02")):
        with netcdf_file(str(fp), mode="r", mmap=False) as nc:
            variables: dict[str, np.ndarray] = {}
            for name, var in nc.variables.items():
                data = var.data.copy()
                orig_dt = _decode_attr(var._attributes.get("_orig_dtype", ""))
                if orig_dt == "uint8":
                    data = data.astype(np.uint8)
                elif orig_dt == "bool":
                    data = data.astype(np.bool_)
                elif orig_dt == "uint16":
                    data = data.astype(np.uint16)
                fill_val = var._attributes.get("_FillValue", None)
                missing_val = var._attributes.get("missing_value", None)
                valid_min = var._attributes.get("valid_min", None)
                valid_max = var._attributes.get("valid_max", None)
                scale_f = var._attributes.get("scale_factor", None)
                add_off = var._attributes.get("add_offset", None)
                if any(v is not None for v in (fill_val, missing_val, valid_min, valid_max, scale_f, add_off)):
                    data_f = data.astype(np.float64)
                    for fv in (fill_val, missing_val):
                        if fv is not None:
                            data_f = np.where(np.isclose(data_f, float(fv), rtol=0.0, atol=1e-6), np.nan, data_f)
                    if valid_min is not None:
                        data_f = np.where(data_f < float(valid_min), np.nan, data_f)
                    if valid_max is not None:
                        data_f = np.where(data_f > float(valid_max), np.nan, data_f)
                    if scale_f is not None:
                        data_f = data_f * float(scale_f)
                    if add_off is not None:
                        data_f = data_f + float(add_off)
                    data = data_f.astype(np.float32 if data.dtype == np.float32 else np.float64)
                variables[name] = np.ascontiguousarray(data)
            meta = {k: _decode_attr(v) for k, v in nc._attributes.items()}
        return {
            "format": "netcdf",
            "path": str(fp),
            "variables": variables,
            "meta": meta,
        }

    import xarray as xr

    engine = "h5netcdf"
    try:
        import netCDF4  # noqa: F401
        engine = "netcdf4"
    except ImportError:
        pass
    with xr.open_dataset(fp, engine=engine) as ds:
        variables = {name: np.ascontiguousarray(ds[name].values) for name in ds.data_vars}
        meta = {k: _decode_attr(v) for k, v in ds.attrs.items()}
    return {
        "format": "netcdf",
        "path": str(fp),
        "variables": variables,
        "meta": meta,
    }
