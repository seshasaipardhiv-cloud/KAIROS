"""Resumable, checksum-verified downloader & extractor for Phase 5.2 real wildfire datasets.

Downloads (if not already present & checksum-valid) strictly into Git-ignored `data/real_progression/`:
  1. PT-FireSprd v2.0 — Zenodo 16279793 (DOI 10.5281/zenodo.16279793, CC BY 4.0)
  2. NW Europe Wildfire Perimeter Polygons — Zenodo 7019770 (DOI 10.5281/zenodo.7019770, CC BY 4.0)

Writes acquisition metadata & SHA-256 + MD5 checksums to:
  experiments/phase5_2/manifests/real_dataset_acquisition_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "data" / "real_progression" / "raw"
EXT_ROOT = ROOT / "data" / "real_progression" / "extracted"
MAN_OUT = ROOT / "experiments" / "phase5_2" / "manifests" / "real_dataset_acquisition_manifest.json"

TARGETS = [
    {"zenodo_id": 16279793, "subdir": "pt_firesprd_v2", "label": "PT-FireSprd v2.0"},
    {"zenodo_id": 7019770, "subdir": "nwe_fire_perimeters", "label": "NW Europe Wildfire Perimeter Polygons"},
]


def _hashes(path: Path) -> tuple[str, str]:
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest().upper(), md5.hexdigest().lower()


def _download_resumable(url: str, dest: Path, expected_bytes: int, expected_md5: str | None) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_bytes:
        sha, md5 = _hashes(dest)
        if expected_md5 is None or md5 == expected_md5:
            print(f"  [CACHE HIT] {dest.name} ({expected_bytes/1e6:.2f} MB, md5 OK)")
            return {"status": "cached_verified", "bytes": expected_bytes, "sha256": sha, "md5": md5, "elapsed_sec": 0.0}

    t0 = time.perf_counter()
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    if existing > expected_bytes:
        part.unlink()
        existing = 0

    headers = {"User-Agent": "KAIROS-research/5.2"}
    mode = "wb"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        print(f"  [RESUME] {dest.name} from {existing/1e6:.2f} MB / {expected_bytes/1e6:.2f} MB")
    else:
        print(f"  [DOWNLOAD] {dest.name} ({expected_bytes/1e6:.2f} MB)...")

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        if mode == "ab" and resp.status != 206:
            # Server ignored Range header; restart cleanly
            mode = "wb"
            existing = 0
        downloaded = existing
        last_log = time.perf_counter()
        with part.open(mode) as out_f:
            while True:
                chunk = resp.read(1 << 19)  # 512 KB
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                now = time.perf_counter()
                if now - last_log >= 5.0:
                    pct = 100.0 * downloaded / max(1, expected_bytes)
                    rate = (downloaded - existing) / max(0.01, now - t0) / 1e6
                    print(f"    {dest.name}: {downloaded/1e6:.1f}/{expected_bytes/1e6:.1f} MB ({pct:.1f}%) @ {rate:.2f} MB/s")
                    last_log = now

    if part.stat().st_size != expected_bytes:
        raise RuntimeError(f"Size mismatch for {dest.name}: got {part.stat().st_size}, expected {expected_bytes}")
    part.replace(dest)
    sha, md5 = _hashes(dest)
    if expected_md5 is not None and md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch for {dest.name}: got {md5}, expected {expected_md5}")
    el = time.perf_counter() - t0
    print(f"  [OK] {dest.name} md5={md5} sha256={sha[:16]}... ({el:.1f}s)")
    return {"status": "downloaded_verified", "bytes": expected_bytes, "sha256": sha, "md5": md5, "elapsed_sec": round(el, 2)}


def _extract_safe(zip_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        total_uncomp = sum(i.file_size for i in infos)
        # Zip-slip path traversal guard
        root_resolved = out_dir.resolve()
        for info in infos:
            target = (root_resolved / info.filename).resolve()
            if not str(target).startswith(str(root_resolved)):
                raise RuntimeError(f"Unsafe ZIP path detected: {info.filename}")
        zf.extractall(out_dir)
    # Inventory extracted files
    ext_files = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            ext_files.append({"rel_path": str(p.relative_to(out_dir)).replace("\\", "/"), "bytes": p.stat().st_size})
    return {
        "zip_entries": len(infos),
        "uncompressed_bytes": total_uncomp,
        "extracted_file_count": len(ext_files),
        "sample_files": ext_files[:40],
        "extensions": sorted({Path(x["rel_path"]).suffix.lower() for x in ext_files}),
    }


def main() -> None:
    MAN_OUT.parent.mkdir(parents=True, exist_ok=True)
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    EXT_ROOT.mkdir(parents=True, exist_ok=True)

    disk_before = shutil.disk_usage(ROOT)
    print(f"Disk free on workspace drive: {disk_before.free / (1024**3):.2f} GiB")

    records = []
    for tgt in TARGETS:
        zid = tgt["zenodo_id"]
        print(f"\n=== {tgt['label']} (Zenodo {zid}) ===")
        api_url = f"https://zenodo.org/api/records/{zid}"
        req = urllib.request.Request(api_url, headers={"User-Agent": "KAIROS-research/5.2"})
        with urllib.request.urlopen(req, timeout=30) as r:
            meta = json.loads(r.read().decode("utf-8"))
        md = meta.get("metadata", {})
        files_meta = meta.get("files", [])
        total_bytes = sum(int(f["size"]) for f in files_meta)
        if disk_before.free < total_bytes * 6 + 2 * 1024**3:
            raise RuntimeError(f"Insufficient disk space for {tgt['label']}: need ~{total_bytes*6/1e9:.2f} GB")

        file_results = []
        for fm in files_meta:
            key = fm["key"]
            sz = int(fm["size"])
            chk = fm.get("checksum", "")
            exp_md5 = chk.split(":", 1)[1].lower() if chk.startswith("md5:") else None
            dl_url = fm["links"]["self"]
            dest = RAW_ROOT / tgt["subdir"] / key
            res_dl = _download_resumable(dl_url, dest, sz, exp_md5)
            ext_info = None
            if key.lower().endswith(".zip"):
                ext_dir = EXT_ROOT / tgt["subdir"] / Path(key).stem.replace(" ", "_")
                print(f"  [EXTRACT] {key} -> {ext_dir.relative_to(ROOT)}")
                ext_info = _extract_safe(dest, ext_dir)
                print(f"    Extracted {ext_info['extracted_file_count']} files ({ext_info['uncompressed_bytes']/1e6:.2f} MB), exts={ext_info['extensions']}")
            file_results.append({
                "key": key,
                "url": dl_url,
                "expected_checksum": chk,
                "download": res_dl,
                "extracted": ext_info,
            })

        records.append({
            "zenodo_id": zid,
            "label": tgt["label"],
            "title": md.get("title"),
            "doi": meta.get("doi"),
            "version": md.get("version"),
            "license": md.get("license", {}).get("id"),
            "publication_date": md.get("publication_date"),
            "creators": [c.get("name") for c in md.get("creators", [])[:20]],
            "total_archive_bytes": total_bytes,
            "raw_subdir": f"data/real_progression/raw/{tgt['subdir']}",
            "extracted_subdir": f"data/real_progression/extracted/{tgt['subdir']}",
            "description_excerpt": (md.get("description") or "").replace("\n", " ")[:1800],
            "files": file_results,
        })

    disk_after = shutil.disk_usage(ROOT)
    manifest = {
        "schema": "kairos_phase5_2_real_acquisition_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "disk_free_before_gib": round(disk_before.free / (1024**3), 2),
        "disk_free_after_gib": round(disk_after.free / (1024**3), 2),
        "raw_data_gitignored": True,
        "datasets": records,
    }
    MAN_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved manifest -> {MAN_OUT}")


if __name__ == "__main__":
    main()
