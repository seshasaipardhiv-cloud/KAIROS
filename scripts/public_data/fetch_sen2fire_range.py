"""Selectively extract genuine Sen2Fire .npz patches via HTTP Range from Zenodo.

Source: https://zenodo.org/records/10881058 (CC BY 4.0)
Uses the ZIP64 central directory index (already fetched into
data/public/raw/sen2fire/meta/sen2fire_index.json) to download individual
deflated .npz entries via HTTP 206 Range requests, verifies CRC32, and writes
them to data/public/raw/sen2fire/patches/<scene>/<patch>.npz preserving the
official scene1/scene2 (train), scene3 (val), scene4 (test) study-area splits.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import struct
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np

URL = "https://zenodo.org/api/records/10881058/files/Sen2Fire.zip/content"


def fetch_one(entry: dict, out_root: Path, timeout: int = 180, retries: int = 3) -> dict:
    name = entry["name"]
    dest = out_root / name
    if dest.exists() and dest.stat().st_size == entry["uncomp_size"]:
        # Verify existing file is valid npz and quickly summarize
        with np.load(dest, allow_pickle=False) as d:
            lbl = d["label"]
            pos = int((lbl > 0.5).sum())
            tot = int(lbl.size)
        return {"name": name, "status": "cached", "pos_px": pos, "total_px": tot, "bytes": dest.stat().st_size}

    dest.parent.mkdir(parents=True, exist_ok=True)
    start = entry["local_offset"]
    # Local header is 30 + fname_len + extra_len (generous +1024 padding)
    end = start + 30 + len(name) + 1024 + entry["comp_size"] - 1

    last_err = None
    for attempt in range(1, retries + 1):
        t0 = time.time()
        try:
            r = subprocess.run(
                ["curl.exe", "-sSL", "--max-time", str(timeout), "-r", f"{start}-{end}", URL],
                capture_output=True,
            )
            dt = max(time.time() - t0, 1e-3)
            if r.returncode != 0 or len(r.stdout) < 30 + entry["comp_size"]:
                last_err = f"rc={r.returncode} got={len(r.stdout)} need>={30 + entry['comp_size']}"
                time.sleep(2 * attempt)
                continue
            raw = r.stdout
            sig, ver, flag, method, mt, md, crc, csz, usz, flen, elen = struct.unpack_from("<4sHHHHHIIIHH", raw, 0)
            if sig != b"PK\x03\x04":
                last_err = f"bad local sig {sig!r}"
                time.sleep(2 * attempt)
                continue
            data_off = 30 + flen + elen
            comp = raw[data_off : data_off + entry["comp_size"]]
            if method == 8:
                decomp = zlib.decompress(comp, -15)
            elif method == 0:
                decomp = comp
            else:
                raise ValueError(f"Unsupported ZIP method {method} for {name}")
            got_crc = zlib.crc32(decomp) & 0xFFFFFFFF
            if got_crc != entry["crc32"]:
                last_err = f"CRC mismatch {got_crc:#x} != {entry['crc32']:#x}"
                time.sleep(2 * attempt)
                continue
            tmp = dest.with_suffix(".npz.tmp")
            tmp.write_bytes(decomp)
            tmp.replace(dest)
            with np.load(dest, allow_pickle=False) as d:
                lbl = d["label"]
                pos = int((lbl > 0.5).sum())
                tot = int(lbl.size)
                keys = list(d.files)
            return {
                "name": name,
                "status": "downloaded",
                "pos_px": pos,
                "total_px": tot,
                "bytes": len(decomp),
                "comp_bytes": entry["comp_size"],
                "dt_s": round(dt, 2),
                "kbps": round(len(raw) / dt / 1024.0, 1),
                "keys": keys,
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2 * attempt)
    return {"name": name, "status": "failed", "error": last_err}


def select_stratified_grid(entries: list[dict], n_pick: int, seed: int) -> list[dict]:
    """Deterministically sample evenly across the scene's patch list (spatial spread)."""
    rng = random.Random(seed)
    es = sorted(entries, key=lambda x: x["name"])
    if n_pick >= len(es):
        return es
    # Stratified blocks across sorted patch names + jitter inside each block
    step = len(es) / n_pick
    chosen = []
    for i in range(n_pick):
        lo = int(i * step)
        hi = max(lo + 1, int((i + 1) * step))
        chosen.append(es[rng.randrange(lo, min(hi, len(es)))])
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/public/raw/sen2fire/meta/sen2fire_index.json")
    ap.add_argument("--out-dir", default="data/public/raw/sen2fire/patches")
    ap.add_argument("--manifest", default="data/public/raw/sen2fire/meta/selected_patches_manifest.json")
    ap.add_argument("--n-scene1", type=int, default=40)
    ap.add_argument("--n-scene2", type=int, default=40)
    ap.add_argument("--n-scene3", type=int, default=24)
    ap.add_argument("--n-scene4", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    index = json.loads(Path(args.index).read_text())
    by_scene: dict[str, list[dict]] = {"scene1": [], "scene2": [], "scene3": [], "scene4": []}
    for e in index:
        sc = e["name"].split("/")[0]
        if sc in by_scene:
            by_scene[sc].append(e)

    selected: list[dict] = []
    for sc, n, s_off in [
        ("scene1", args.n_scene1, 1),
        ("scene2", args.n_scene2, 2),
        ("scene3", args.n_scene3, 3),
        ("scene4", args.n_scene4, 4),
    ]:
        selected.extend(select_stratified_grid(by_scene[sc], n, args.seed + s_off))

    print(f"Selected {len(selected)} patches: s1={args.n_scene1}, s2={args.n_scene2}, s3={args.n_scene3}, s4={args.n_scene4}", flush=True)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    results = []
    t_start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, e, out_root, args.timeout) for e in selected]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            if res["status"] == "downloaded":
                print(
                    f"[{i}/{len(selected)}] OK {res['name']} pos={res['pos_px']} "
                    f"({res['kbps']} KB/s, {res['dt_s']}s)",
                    flush=True,
                )
            elif res["status"] == "cached":
                print(f"[{i}/{len(selected)}] CACHED {res['name']} pos={res['pos_px']}", flush=True)
            else:
                print(f"[{i}/{len(selected)}] FAIL {res['name']}: {res.get('error')}", flush=True)

    dt_all = time.time() - t_start
    ok = [r for r in results if r["status"] in ("downloaded", "cached")]
    fail = [r for r in results if r["status"] == "failed"]
    pos_patches = sum(1 for r in ok if r["pos_px"] > 0)
    tot_pos_px = sum(r["pos_px"] for r in ok)
    tot_px = sum(r["total_px"] for r in ok)
    tot_mb = sum(r["bytes"] for r in ok) / 1e6
    summary = {
        "source_url": URL,
        "license": "CC BY 4.0",
        "method": "HTTP 206 Range selective extraction via ZIP64 central directory with CRC32 verification",
        "seed": args.seed,
        "requested": len(selected),
        "ok": len(ok),
        "failed": len(fail),
        "positive_patches": pos_patches,
        "total_pos_px": tot_pos_px,
        "total_px": tot_px,
        "pos_pixel_fraction": round(tot_pos_px / max(tot_px, 1), 6),
        "total_mb": round(tot_mb, 2),
        "elapsed_s": round(dt_all, 1),
        "results": sorted(results, key=lambda x: x["name"]),
    }
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(summary, indent=2))
    print(
        f"DONE: ok={len(ok)}/{len(selected)} fail={len(fail)} pos_patches={pos_patches} "
        f"pos_frac={summary['pos_pixel_fraction']:.5f} MB={tot_mb:.1f} elapsed={dt_all:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
