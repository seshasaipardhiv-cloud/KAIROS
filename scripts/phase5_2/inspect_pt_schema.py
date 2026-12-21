"""Inspect exact PT-FireSprd v2.0 L1, L2, L3 and Metadata schemas."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kairos_phase5_2.geo_io import read_shapefile

pt = ROOT / "data" / "real_progression" / "extracted" / "pt_firesprd_v2" / "ZENODO_PT-FireSprd_v2.0"
l1_shps = sorted((pt / "L1_FireProgressions").rglob("*.shp"))
years = Counter(s.relative_to(pt / "L1_FireProgressions").parts[0] for s in l1_shps)
tifs = list(pt.rglob("*.tif")) + list(pt.rglob("*.tiff"))
zips = list(pt.rglob("*.zip"))
kmls = list(pt.rglob("*.kml")) + list(pt.rglob("*.kmz"))
print(f"L1 SHPs={len(l1_shps)}, years={dict(sorted(years.items()))}")
print(f"Extra files: tifs={len(tifs)}, zips={len(zips)}, kml/kmz={len(kmls)}")
if tifs:
    print("  sample tifs:", [str(x.relative_to(pt)) for x in tifs[:5]])

# Inspect ALL L1 column sets
col_sets = Counter()
crs_sets = Counter()
sample_by_yr = {}
for s in l1_shps:
    yr = s.relative_to(pt / "L1_FireProgressions").parts[0]
    crs, feats = read_shapefile(s)
    crs_sets[crs] += 1
    if feats:
        col_sets[tuple(sorted(feats[0]["props"].keys()))] += 1
        if yr not in sample_by_yr:
            sample_by_yr[yr] = {"file": str(s.relative_to(pt)), "crs": crs, "n_feats": len(feats), "sample_props": feats[0]["props"], "sample_props_2": feats[1]["props"] if len(feats) > 1 else None}
print("L1 CRS counts:", dict(crs_sets))
print("L1 column schemas (top 8):")
for cols, cnt in col_sets.most_common(8):
    print(f"  {cnt:3d}x : {list(cols)}")
for yr in sorted(sample_by_yr.keys()):
    print(f"  [{yr}] {sample_by_yr[yr]['file']} ({sample_by_yr[yr]['n_feats']} feats) -> {sample_by_yr[yr]['sample_props']}")

print("\n=== L2 ===")
crs2, f2 = read_shapefile(pt / "L2_FireBehavior" / "PT-FireProg_v2.0_L2.shp")
print(f"L2 crs={crs2} n_feats={len(f2)} cols={list(f2[0]['props'].keys())}")
print("L2[0]:", f2[0]["props"])
print("L2[1]:", f2[1]["props"])
uniq_l2_id = set()
for f in f2:
    for k in ("id", "ID", "event_id", "fire_id", "fname", "Name", "name", "fid"):
        if k in f["props"] and f["props"][k] is not None:
            uniq_l2_id.add((k, f["props"][k]))
            break
print("L2 unique ID count (first match):", len(uniq_l2_id), "sample:", sorted(list(uniq_l2_id))[:6])
l2_yrs = Counter(str(f["props"].get("year", f["props"].get("Year", ""))) for f in f2)
print("L2 years:", dict(sorted(l2_yrs.items())))

print("\n=== L3 ===")
crs3, f3 = read_shapefile(pt / "L3_Simplied_FireBehavior" / "PT-FireProg_v2.0_L3.shp")
print(f"L3 crs={crs3} n_feats={len(f3)} cols={list(f3[0]['props'].keys())}")
print("L3[0]:", f3[0]["props"])
uniq_l3_id = set()
for f in f3:
    for k in ("id", "ID", "event_id", "fire_id", "fname", "Name", "name", "fid"):
        if k in f["props"] and f["props"][k] is not None:
            uniq_l3_id.add((k, f["props"][k]))
            break
print("L3 unique ID count:", len(uniq_l3_id))
out_p = ROOT / "experiments" / "phase5_2" / "manifests" / "pt_raw_schema_preview.json"
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps({
    "l1_shp_count": len(l1_shps), "l1_years": dict(sorted(years.items())),
    "l1_crs": dict(crs_sets), "l1_col_schemas": [{"count": c, "cols": list(cs)} for cs, c in col_sets.most_common()],
    "sample_by_yr": sample_by_yr,
    "l2_crs": crs2, "l2_n_feats": len(f2), "l2_cols": list(f2[0]["props"].keys()), "l2_sample": f2[0]["props"],
    "l3_crs": crs3, "l3_n_feats": len(f3), "l3_cols": list(f3[0]["props"].keys()), "l3_sample": f3[0]["props"],
}, indent=2, default=str), encoding="utf-8")
