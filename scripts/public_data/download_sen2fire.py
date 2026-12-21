"""Resumable downloader for Sen2Fire (Zenodo record 10881058, CC BY 4.0).

Source: https://zenodo.org/records/10881058
Files:
  - Sen2Fire.zip (~6.35 GB): 2,466 patches, 512x512, 13 channels (S2 B1-B12 + S5P aerosol),
    official study-area-separated splits (1,458 train / 504 val / 504 test).
  - Baseline_code.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

RECORD_URL = "https://zenodo.org/api/records/10881058"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_resumable(url: str, dest: Path, expected_size: int, chunk_size: int = 4 << 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = dest.stat().st_size if dest.exists() else 0
    if done == expected_size and expected_size > 0:
        print(f"[SKIP] {dest.name} already complete ({done/1e6:.1f} MB)", flush=True)
        return

    mode = "ab" if done > 0 else "wb"
    headers = {"User-Agent": "KAIROS-research/1.0"}
    if done > 0:
        headers["Range"] = f"bytes={done}-"
        print(f"[RESUME] {dest.name} from {done/1e6:.1f} / {expected_size/1e6:.1f} MB", flush=True)
    else:
        print(f"[START] {dest.name} ({expected_size/1e6:.1f} MB)", flush=True)

    t0 = time.perf_counter()
    bytes_this = 0
    last_log = t0
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, mode) as f:
        if done > 0 and r.status == 200:
            # Server ignored Range; restart cleanly
            f.close()
            done = 0
            f = open(dest, "wb")
        while True:
            buf = r.read(chunk_size)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            bytes_this += len(buf)
            now = time.perf_counter()
            if now - last_log >= 15.0 or (expected_size > 0 and done >= expected_size):
                rate = (bytes_this / 1e6) / max(now - t0, 1e-6)
                pct = 100.0 * done / max(expected_size, 1)
                print(f"  {dest.name}: {done/1e6:.1f}/{expected_size/1e6:.1f} MB ({pct:.1f}%) @ {rate:.2f} MB/s", flush=True)
                last_log = now


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/public/raw/sen2fire")
    ap.add_argument("--metadata-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = json.loads(urllib.request.urlopen(urllib.request.Request(RECORD_URL, headers={"User-Agent": "KAIROS/1.0"}), timeout=30).read())
    (out / "zenodo_record_10881058.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")

    files = rec.get("files", [])
    print(f"Sen2Fire record files: {[(f['key'], round(f['size']/1e6, 2)) for f in files]}", flush=True)
    if args.metadata_only:
        return 0

    for f in files:
        key = f["key"]
        url = f["links"]["self"]
        sz = int(f["size"])
        dest = out / key
        for attempt in range(4):
            try:
                download_resumable(url, dest, sz)
                break
            except Exception as e:
                print(f"  attempt {attempt+1} error for {key}: {e}", flush=True)
                if attempt == 3:
                    raise
                time.sleep(5.0)
        actual_sz = dest.stat().st_size
        md5_expected = f.get("checksum", "")
        print(f"  DONE {key}: {actual_sz:,} bytes (zenodo checksum={md5_expected})", flush=True)
        if actual_sz != sz:
            print(f"  WARNING size mismatch: {actual_sz} != {sz}", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
