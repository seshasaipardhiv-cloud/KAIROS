"""Stream a bounded prefix of eo4wildfires.tar.gz and extract complete real .nc events.

Because eo4wildfires.tar.gz (25.47 GB, CC BY-SA 4.0) is sequential gzip and HuggingFace
does not host individual .nc files separately, we stream only the first --max-bytes
(e.g., 40-80 MB) through zlib.decompressobj + incremental tar header parsing, writing
complete NetCDF4/HDF5 event cubes directly into official split subdirectories
(train/val/test) verified against files_{train,val,test}.csv.gz.

We NEVER store a partial tarball or fabricate missing data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import zlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

URL = "https://huggingface.co/datasets/AUA-Informatics-Lab/eo4wildfires/resolve/main/eo4wildfires.tar.gz"


def load_official_splits(raw_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(raw_dir / f"files_{split}.csv.gz", names=["f"], dtype=str)
        for fn in df["f"]:
            mapping[fn.strip()] = split
    return mapping


def inspect_nc(path: Path) -> dict:
    with h5py.File(path, "r") as h:
        mask = np.asarray(h["burned_mask"], dtype=np.float32)
        ba = float(np.asarray(h["BURNED_AREA"]).item()) if "BURNED_AREA" in h else float("nan")
        s2 = np.asarray(h["S2A"], dtype=np.float32)
        s1a = np.asarray(h["S1_GRD_A"], dtype=np.float32)
        s1d = np.asarray(h["S1_GRD_D"], dtype=np.float32)
        return {
            "h": int(mask.shape[0]),
            "w": int(mask.shape[1]),
            "burned_area": round(ba, 2) if np.isfinite(ba) else None,
            "pos_px": int((np.isfinite(mask) & (mask > 0.5)).sum()),
            "valid_px": int(np.isfinite(mask).sum()),
            "total_px": int(mask.size),
            "s2_finite_frac": round(float(np.isfinite(s2).mean()), 4),
            "s1a_finite_frac": round(float(np.isfinite(s1a).mean()), 4),
            "s1d_finite_frac": round(float(np.isfinite(s1d).mean()), 4),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/public/raw/eo4wildfires")
    ap.add_argument("--out-dir", default="data/public/raw/eo4wildfires/events")
    ap.add_argument("--manifest", default="data/public/raw/eo4wildfires/streamed_events_manifest.json")
    ap.add_argument("--max-mb", type=float, default=60.0)
    ap.add_argument("--max-seconds", type=int, default=900)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    for s in ("train", "val", "test", "unknown"):
        (out_dir / s).mkdir(parents=True, exist_ok=True)
    split_of = load_official_splits(raw_dir)

    max_bytes = int(args.max_mb * 1024 * 1024)
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = bytearray()
    raw_bytes = 0
    dec_bytes = 0
    cur_name = None
    cur_size = 0
    cur_padded = 0
    cur_type = None
    events = []
    t0 = time.time()

    proc = subprocess.Popen(
        ["curl.exe", "-sSL", "--max-time", str(args.max_seconds + 30), URL],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    try:
        while raw_bytes < max_bytes and (time.time() - t0) < args.max_seconds:
            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            raw_bytes += len(chunk)
            dec = decomp.decompress(chunk)
            if not dec:
                continue
            dec_bytes += len(dec)
            buf.extend(dec)

            while True:
                if cur_name is None:
                    if len(buf) < 512:
                        break
                    hdr = bytes(buf[:512])
                    del buf[:512]
                    if hdr == b"\x00" * 512:
                        cur_name = "__EOF__"
                        break
                    cur_name = hdr[0:100].split(b"\x00", 1)[0].decode("utf-8", "replace")
                    sz_s = hdr[124:136].split(b"\x00", 1)[0].strip().decode("ascii", "replace")
                    cur_size = int(sz_s, 8) if sz_s else 0
                    cur_padded = ((cur_size + 511) // 512) * 512
                    cur_type = hdr[156:157].decode("ascii", "replace")
                if cur_name == "__EOF__":
                    break
                if len(buf) < cur_padded:
                    break
                payload = bytes(buf[:cur_size])
                del buf[:cur_padded]
                name = cur_name
                tp = cur_type
                cur_name = None
                if tp in ("0", "\x00", "") and name.endswith(".nc") and cur_size > 0:
                    bn = name.split("/")[-1]
                    split = split_of.get(bn, "unknown")
                    dest = out_dir / split / bn
                    if not dest.exists() or dest.stat().st_size != len(payload):
                        dest.write_bytes(payload)
                    try:
                        info = inspect_nc(dest)
                        info["file"] = bn
                        info["split"] = split
                        info["bytes"] = len(payload)
                        events.append(info)
                        if len(events) % 10 == 0 or len(events) <= 5:
                            dt = time.time() - t0
                            sc = {s: sum(1 for e in events if e["split"] == s) for s in ("train", "val", "test")}
                            print(
                                f"[{len(events):3d}] {bn} ({split}, {info['h']}x{info['w']}, pos={info['pos_px']}) | "
                                f"splits={sc} | raw={raw_bytes/1e6:.2f}MB ({raw_bytes/max(dt,1e-3)/1024:.1f} KB/s)",
                                flush=True,
                            )
                    except Exception as exc:
                        print(f"[WARN] corrupt {bn}: {exc}", flush=True)
            if cur_name == "__EOF__":
                break
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    dt = time.time() - t0
    counts = {s: sum(1 for e in events if e["split"] == s) for s in ("train", "val", "test", "unknown")}
    pos_events = sum(1 for e in events if e["pos_px"] > 0)
    manifest = {
        "dataset_id": "eo4wildfires_streamed_prefix_pilot",
        "source_url": URL,
        "license": "CC BY-SA 4.0",
        "method": "Sequential HTTP streaming prefix of eo4wildfires.tar.gz via zlib+tar, official split verification",
        "raw_mb_streamed": round(raw_bytes / 1e6, 2),
        "decompressed_mb": round(dec_bytes / 1e6, 2),
        "elapsed_s": round(dt, 1),
        "avg_kbps": round(raw_bytes / max(dt, 1e-3) / 1024.0, 1),
        "total_complete_events": len(events),
        "positive_mask_events": pos_events,
        "split_counts": counts,
        "note": "Exact complete .nc event cubes only; partial trailing entry discarded. Not the full 31,730-event archive.",
        "events": events,
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE EO4W stream: events={len(events)} pos_events={pos_events} splits={counts} raw={raw_bytes/1e6:.2f}MB dt={dt:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
