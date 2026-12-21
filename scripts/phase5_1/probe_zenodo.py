"""Probe public Zenodo wildfire progression dataset metadata (read-only)."""
import json
import urllib.request
from pathlib import Path

OUT = Path("experiments/phase5_1/metrics/real_world_dataset_probe.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

results = []
for zid, label in [
    (8006177, "WildfireSpreadTS (reference blocked)"),
    (16279793, "PT-FireSprd"),
    (11046212, "Day of burning dataset"),
    (7019770, "Northwestern Europe Wildfire Perimeter Polygons"),
]:
    url = f"https://zenodo.org/api/records/{zid}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "KAIROS-research/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        md = d.get("metadata", {})
        files = d.get("files", [])
        total_mb = round(sum(f.get("size", 0) for f in files) / (1024 * 1024), 2)
        entry = {
            "zenodo_id": zid,
            "label": label,
            "title": md.get("title"),
            "doi": d.get("doi"),
            "license": md.get("license", {}).get("id"),
            "publication_date": md.get("publication_date"),
            "n_files": len(files),
            "total_mb": total_mb,
            "files": [{"key": f["key"], "mb": round(f["size"] / (1024 * 1024), 2), "checksum": f.get("checksum")} for f in files[:25]],
            "description_excerpt": (md.get("description") or "").replace("\n", " ")[:1200],
            "url": f"https://zenodo.org/records/{zid}",
        }
        results.append(entry)
        print(f"=== {zid} | {label} | {entry['license']} | {total_mb} MB | {len(files)} files ===")
        for f in entry["files"][:10]:
            print(f"   - {f['key']} ({f['mb']} MB)")
    except Exception as exc:
        results.append({"zenodo_id": zid, "label": label, "error": str(exc)})
        print(f"=== {zid} ERROR: {exc}")

OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"Saved {OUT}")
