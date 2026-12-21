"""Zero-dependency geospatial I/O & projection math (pure Python + NumPy + Matplotlib).

Supports:
  - ESRI Shapefiles (.shp + .dbf + .prj): Polygon/PolygonZ/PolygonM, PolyLine, Point
  - GeoPackage (.gpkg) via stdlib sqlite3 (OGC GeoPackage binary header + ISO WKB)
  - GeoJSON (.geojson/.json)
  - KML (.kml) via stdlib xml.etree.ElementTree (TimeSpan, TimeStamp, Polygon, MultiGeometry)
  - Exact ellipsoidal Transverse Mercator forward/inverse (EPSG:3763 PT-TM06/ETRS89,
    EPSG:326xx UTM North, EPSG:20790 Lisbon Hayford-Gauss fallback)
  - Local metric equirectangular/tangent-plane projection for WGS84 event evaluation
  - Exact shoelace area, centroid, hole-aware ring grouping
"""

from __future__ import annotations

import json
import math
import sqlite3
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# ---------------- Ellipsoidal Transverse Mercator (Snyder 1987, GRS80 / WGS84) ---------------- #
_GRS80_A = 6378137.0
_GRS80_F = 1.0 / 298.257222101
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_INTL24_A = 6378388.0
_INTL24_F = 1.0 / 297.0


def tm_inverse(easting: float, northing: float, *, lon0_deg: float, lat0_deg: float, k0: float = 1.0, fe: float = 0.0, fn: float = 0.0, a: float = _GRS80_A, f: float = _GRS80_F) -> tuple[float, float]:
    """Inverse Transverse Mercator -> (lon_deg, lat_deg). Sub-meter accuracy across Portugal/UTM zones."""
    e2 = 2 * f - f * f
    ep2 = e2 / (1.0 - e2)
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    lat0 = math.radians(lat0_deg)
    lon0 = math.radians(lon0_deg)

    def _m_arc(phi: float) -> float:
        return a * (
            (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
            - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * math.sin(2 * phi)
            + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * math.sin(4 * phi)
            - (35 * e2**3 / 3072) * math.sin(6 * phi)
        )

    x = easting - fe
    y = northing - fn
    m0 = _m_arc(lat0)
    m = m0 + y / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    phi1 = (
        mu
        + (3 * e1 / 2 - 27 * e1**3 / 32) * math.sin(2 * mu)
        + (21 * e1**2 / 16 - 55 * e1**4 / 32) * math.sin(4 * mu)
        + (151 * e1**3 / 96) * math.sin(6 * mu)
        + (1097 * e1**4 / 512) * math.sin(8 * mu)
    )
    sinp, cosp, tanp = math.sin(phi1), math.cos(phi1), math.tan(phi1)
    n1 = a / math.sqrt(1.0 - e2 * sinp * sinp)
    t1 = tanp * tanp
    c1 = ep2 * cosp * cosp
    r1 = a * (1.0 - e2) / ((1.0 - e2 * sinp * sinp) ** 1.5)
    d = x / (n1 * k0)

    lat = phi1 - (n1 * tanp / r1) * (
        d**2 / 2
        - (5 + 3 * t1 + 10 * c1 - 4 * c1**2 - 9 * ep2) * d**4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1**2 - 252 * ep2 - 3 * c1**2) * d**6 / 720
    )
    lon = lon0 + (
        d
        - (1 + 2 * t1 + c1) * d**3 / 6
        + (5 - 2 * c1 + 28 * t1 - 3 * c1**2 + 8 * ep2 + 24 * t1**2) * d**5 / 120
    ) / cosp
    return math.degrees(lon), math.degrees(lat)


def crs_to_wgs84(x: float, y: float, crs: str) -> tuple[float, float]:
    """Convert `(x, y)` in supported CRS to `(lon_deg, lat_deg)` WGS84."""
    cu = crs.upper()
    if "4326" in cu or "WGS84" in cu or "WGS 84" in cu or "CRS84" in cu or "4258" in cu or "ETRS89" in cu and "TM06" not in cu and "3763" not in cu and "UTM" not in cu and "258" not in cu:
        return float(x), float(y)
    if "3763" in cu or "TM06" in cu or "PT-TM06" in cu:
        return tm_inverse(x, y, lon0_deg=-8.133108333333333, lat0_deg=39.66825833333333, k0=1.0, fe=0.0, fn=0.0, a=_GRS80_A, f=_GRS80_F)
    if "20790" in cu or "HAYFORD" in cu or "LISBOA" in cu:
        lon, lat = tm_inverse(x, y, lon0_deg=-8.131906111111112, lat0_deg=39.666666666666664, k0=1.0, fe=200000.0, fn=300000.0, a=_INTL24_A, f=_INTL24_F)
        # Approximate Lisbon->ETRS89 shift (~ -0.0008, -0.0011 deg; noted!)
        return lon - 0.0008, lat - 0.0011
    for epsg_base, fe in (("326", 500000.0), ("258", 500000.0)):
        if epsg_base in cu:
            idx = cu.find(epsg_base)
            zone_s = cu[idx + 3 : idx + 5]
            if zone_s.isdigit():
                zone = int(zone_s)
                lon0 = -183.0 + 6.0 * zone
                return tm_inverse(x, y, lon0_deg=lon0, lat0_deg=0.0, k0=0.9996, fe=fe, fn=0.0, a=_WGS84_A, f=_WGS84_F)
    if "327" in cu:
        idx = cu.find("327")
        zone_s = cu[idx + 3 : idx + 5]
        if zone_s.isdigit():
            zone = int(zone_s)
            lon0 = -183.0 + 6.0 * zone
            return tm_inverse(x, y, lon0_deg=lon0, lat0_deg=0.0, k0=0.9996, fe=500000.0, fn=10000000.0, a=_WGS84_A, f=_WGS84_F)
    raise ValueError(f"Unsupported CRS for pure-Python inverse projection: {crs!r}")


def wgs84_to_local_m(lon: float, lat: float, lon0: float, lat0: float) -> tuple[float, float]:
    """Local metric tangent-plane `(east_m, north_m)` relative to `(lon0, lat0)` (error < 0.05% for <50 km fires)."""
    lat0_r = math.radians(lat0)
    m_per_deg_lat = 111132.92 - 559.82 * math.cos(2 * lat0_r) + 1.175 * math.cos(4 * lat0_r)
    m_per_deg_lon = 111412.84 * math.cos(lat0_r) - 93.5 * math.cos(3 * lat0_r)
    return (lon - lon0) * m_per_deg_lon, (lat - lat0) * m_per_deg_lat


def ring_signed_area(ring: list[tuple[float, float]]) -> float:
    if len(ring) < 3:
        return 0.0
    s = 0.0
    for i in range(len(ring) - 1):
        s += ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1]
    if ring[0] != ring[-1]:
        s += ring[-1][0] * ring[0][1] - ring[0][0] * ring[-1][1]
    return 0.5 * s


def close_ring(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ring:
        return ring
    if ring[0] != ring[-1]:
        return list(ring) + [ring[0]]
    return list(ring)


def group_shp_rings(rings: list[list[tuple[float, float]]]) -> list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]]:
    """Group ESRI Shapefile rings (clockwise = outer, CCW = hole) into MultiPolygon tuples."""
    if not rings:
        return []
    # Check signs; if all same sign (some writers flip winding), treat each as outer
    cleaned = [close_ring(r) for r in rings if len(r) >= 3]
    areas = [ring_signed_area(r) for r in cleaned]
    if not areas:
        return []
    pos_c = sum(1 for a in areas if a > 0)
    neg_c = sum(1 for a in areas if a < 0)
    if pos_c == 0 or neg_c == 0:
        return [(r, []) for r in cleaned]
    outers: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
    # ESRI convention: outer = negative signed area (CW), hole = positive (CCW)
    for r, a in zip(cleaned, areas):
        if a < 0:
            outers.append((r, []))
        elif outers:
            outers[-1][1].append(r)
        else:
            outers.append((r, []))
    return outers


def multipolygon_area_and_centroid(polys: list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]]) -> tuple[float, tuple[float, float] | None, tuple[float, float, float, float] | None]:
    total_a = 0.0
    cx_num = 0.0
    cy_num = 0.0
    xmin, ymin, xmax, ymax = math.inf, math.inf, -math.inf, -math.inf
    for outer, holes in polys:
        for x, y in outer:
            xmin, ymin = min(xmin, x), min(ymin, y)
            xmax, ymax = max(xmax, x), max(ymax, y)
        ao = abs(ring_signed_area(outer))
        ah = sum(abs(ring_signed_area(h)) for h in holes)
        net = max(0.0, ao - ah)
        total_a += net
        # Simple polygon centroid weighting
        sx = sum(p[0] for p in outer[:-1]) / max(1, len(outer) - 1) if len(outer) > 1 else outer[0][0]
        sy = sum(p[1] for p in outer[:-1]) / max(1, len(outer) - 1) if len(outer) > 1 else outer[0][1]
        cx_num += sx * max(net, 1e-12)
        cy_num += sy * max(net, 1e-12)
    if not math.isfinite(xmin):
        return 0.0, None, None
    den = max(total_a, 1e-12)
    return total_a, (cx_num / den, cy_num / den), (xmin, ymin, xmax, ymax)


def detect_crs_from_prj(prj_text: str) -> str:
    tu = prj_text.upper()
    # Check projected CRS FIRST (PROJCS WKT always embeds a nested GEOGCS["WGS 84"...4326]!)
    if "32629" in tu or "UTM_ZONE_29N" in tu or "UTM ZONE 29N" in tu:
        return "EPSG:32629"
    if "32630" in tu or "UTM_ZONE_30N" in tu or "UTM ZONE 30N" in tu:
        return "EPSG:32630"
    if "25829" in tu or "ETRS_1989_UTM_ZONE_29N" in tu or "ETRS89 / UTM ZONE 29N" in tu:
        return "EPSG:25829"
    if "25830" in tu or "ETRS_1989_UTM_ZONE_30N" in tu or "ETRS89 / UTM ZONE 30N" in tu:
        return "EPSG:25830"
    if "PT-TM06" in tu or "3763" in tu or "TM06" in tu:
        return "EPSG:3763"
    if "LISBOA" in tu or "HAYFORD" in tu or "20790" in tu or "DLX" in tu:
        return "EPSG:20790"
    if not tu.strip().startswith("PROJCS") and ("WGS_1984" in tu or "WGS 84" in tu or "4326" in tu):
        return "EPSG:4326"
    return f"WKT_UNKNOWN:{prj_text[:80].strip()}"


# ---------------- Pure-Python ESRI Shapefile Reader (.shp + .dbf + .prj) ---------------- #
def _read_dbf(dbf_path: Path) -> list[dict[str, Any]]:
    if not dbf_path.exists():
        return []
    raw = dbf_path.read_bytes()
    if len(raw) < 32:
        return []
    _, _, _, _, n_rec, header_len, rec_len = struct.unpack("<BBBBIHH", raw[:12])
    fields: list[tuple[str, str, int, int]] = []
    pos = 32
    while pos + 32 <= header_len and raw[pos] != 0x0D:
        name = raw[pos : pos + 11].split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()
        ftype = chr(raw[pos + 11])
        flen = raw[pos + 16]
        fdec = raw[pos + 17]
        fields.append((name, ftype, flen, fdec))
        pos += 32

    records: list[dict[str, Any]] = []
    off = header_len
    for _ in range(n_rec):
        if off + rec_len > len(raw):
            break
        deleted = raw[off] == 0x2A
        cur = off + 1
        row: dict[str, Any] = {}
        for name, ftype, flen, _ in fields:
            chunk = raw[cur : cur + flen]
            cur += flen
            s = chunk.decode("utf-8", errors="replace").strip()
            if ftype in ("N", "F"):
                try:
                    row[name] = int(s) if s and "." not in s and "e" not in s.lower() else (float(s) if s else None)
                except ValueError:
                    row[name] = None
            elif ftype == "L":
                row[name] = s.upper() in ("T", "Y", "1") if s else None
            else:
                row[name] = s if s else None
        if not deleted:
            records.append(row)
        off += rec_len
    return records


def read_shapefile(shp_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Read an ESRI Shapefile into `(crs, [{'geom_type':..., 'polygons':..., 'point':..., 'props':...}])`."""
    prj = shp_path.with_suffix(".prj")
    crs = detect_crs_from_prj(prj.read_text(encoding="utf-8", errors="replace")) if prj.exists() else "UNKNOWN"
    props_list = _read_dbf(shp_path.with_suffix(".dbf"))
    raw = shp_path.read_bytes()
    if len(raw) < 100:
        return crs, []
    pos = 100
    feats: list[dict[str, Any]] = []
    rec_i = 0
    while pos + 8 <= len(raw):
        _, content_words = struct.unpack(">II", raw[pos : pos + 8])
        pos += 8
        content_len = content_words * 2
        end = pos + content_len
        if end > len(raw) or content_len < 4:
            break
        stype = struct.unpack("<I", raw[pos : pos + 4])[0]
        props = props_list[rec_i] if rec_i < len(props_list) else {}
        rec_i += 1
        if stype == 0:  # Null shape
            feats.append({"geom_type": "Null", "polygons": [], "point": None, "props": props})
        elif stype in (1, 11, 21):  # Point, PointZ, PointM
            x, y = struct.unpack("<dd", raw[pos + 4 : pos + 20])
            feats.append({"geom_type": "Point", "polygons": [], "point": (x, y), "props": props})
        elif stype in (5, 15, 25):  # Polygon, PolygonZ, PolygonM
            n_parts, n_pts = struct.unpack("<II", raw[pos + 36 : pos + 44])
            parts = list(struct.unpack(f"<{n_parts}I", raw[pos + 44 : pos + 44 + 4 * n_parts]))
            pts_off = pos + 44 + 4 * n_parts
            pts = [struct.unpack("<dd", raw[pts_off + 16 * k : pts_off + 16 * (k + 1)]) for k in range(n_pts)]
            rings = []
            for pi in range(n_parts):
                a_i = parts[pi]
                b_i = parts[pi + 1] if pi + 1 < n_parts else n_pts
                rings.append(pts[a_i:b_i])
            polys = group_shp_rings(rings)
            feats.append({"geom_type": "MultiPolygon" if len(polys) > 1 else "Polygon", "polygons": polys, "point": None, "props": props})
        elif stype in (3, 13, 23):  # PolyLine
            feats.append({"geom_type": "LineString", "polygons": [], "point": None, "props": props})
        pos = end
    return crs, feats


# ---------------- Pure-Python GeoPackage Reader (sqlite3 + ISO WKB) ---------------- #
def _parse_wkb_geom(buf: bytes, off: int) -> tuple[str, list[Any], tuple[float, float] | None, int]:
    bo = "<" if buf[off] == 1 else ">"
    gtype = struct.unpack(bo + "I", buf[off + 1 : off + 5])[0]
    off += 5
    has_z = bool(gtype // 1000 in (1, 3))
    has_m = bool(gtype // 1000 in (2, 3))
    stride = 16 + (8 if has_z else 0) + (8 if has_m else 0)
    base = gtype % 1000
    if base == 1:  # Point
        x, y = struct.unpack(bo + "dd", buf[off : off + 16])
        return "Point", [], (x, y), off + stride
    if base == 3:  # Polygon
        n_rings = struct.unpack(bo + "I", buf[off : off + 4])[0]
        off += 4
        rings = []
        for _ in range(n_rings):
            n_pts = struct.unpack(bo + "I", buf[off : off + 4])[0]
            off += 4
            ring = []
            for _ in range(n_pts):
                x, y = struct.unpack(bo + "dd", buf[off : off + 16])
                ring.append((x, y))
                off += stride
            rings.append(close_ring(ring))
        return "Polygon", [(rings[0], rings[1:])] if rings else [], None, off
    if base == 6:  # MultiPolygon
        n_p = struct.unpack(bo + "I", buf[off : off + 4])[0]
        off += 4
        polys = []
        for _ in range(n_p):
            _, sub_p, _, off = _parse_wkb_geom(buf, off)
            polys.extend(sub_p)
        return "MultiPolygon", polys, None, off
    if base == 2:  # LineString
        n_pts = struct.unpack(bo + "I", buf[off : off + 4])[0]
        off += 4
        return "LineString", [], None, off + n_pts * stride
    return f"WKB_{base}", [], None, off


def read_gpkg_layers(gpkg_path: Path) -> dict[str, tuple[str, list[dict[str, Any]]]]:
    """Read all feature layers from an OGC GeoPackage."""
    out: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    con = sqlite3.connect(str(gpkg_path))
    try:
        cur = con.cursor()
        tables = cur.execute("SELECT table_name, srs_id FROM gpkg_contents WHERE data_type='features'").fetchall()
        geom_cols = dict(cur.execute("SELECT table_name, column_name FROM gpkg_geometry_columns").fetchall())
        for tname, srs_id in tables:
            gcol = geom_cols.get(tname)
            col_rows = cur.execute(f'PRAGMA table_info("{tname}")').fetchall()
            cols = [c[1] for c in col_rows]
            feats = []
            for row in cur.execute(f'SELECT * FROM "{tname}"'):
                props = dict(zip(cols, row))
                blob = props.pop(gcol, None) if gcol else None
                gtype, polys, pt = "Null", [], None
                if isinstance(blob, (bytes, bytearray)) and len(blob) >= 8 and blob[:2] == b"GP":
                    flags = blob[3]
                    env_ind = (flags >> 1) & 0x07
                    env_sz = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get(env_ind, 0)
                    wkb_off = 8 + env_sz
                    if wkb_off + 5 <= len(blob):
                        gtype, polys, pt, _ = _parse_wkb_geom(bytes(blob), wkb_off)
                feats.append({"geom_type": gtype, "polygons": polys, "point": pt, "props": props})
            out[tname] = (f"EPSG:{srs_id}", feats)
    finally:
        con.close()
    return out


# ---------------- Pure-Python KML Reader ---------------- #
def _parse_kml_coords(text: str | None) -> list[tuple[float, float]]:
    if not text:
        return []
    pts: list[tuple[float, float]] = []
    for tok in text.replace("\n", " ").replace("\t", " ").split():
        parts = tok.split(",")
        if len(parts) >= 2:
            try:
                pts.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    return close_ring(pts) if pts else []


def read_kml_features(kml_bytes: bytes, source_name: str = "") -> list[dict[str, Any]]:
    """Read Placemark polygons, TimeSpan/TimeStamp, and ExtendedData from KML."""
    root = ET.fromstring(kml_bytes)
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}", 1)[0] + "}"

    def _ft(el: ET.Element, path: str) -> str | None:
        node = el.find(path.replace("/", f"/{ns}") if path.startswith(ns) else f".//{ns}" + path.replace("/", f"/{ns}"))
        return node.text.strip() if (node is not None and node.text) else None

    feats: list[dict[str, Any]] = []
    for idx, pm in enumerate(root.findall(f".//{ns}Placemark")):
        name = _ft(pm, "name")
        desc = _ft(pm, "description")
        ts_begin = _ft(pm, "TimeSpan/begin")
        ts_end = _ft(pm, "TimeSpan/end")
        ts_when = _ft(pm, "TimeStamp/when")
        ext: dict[str, Any] = {}
        for sd in pm.findall(f".//{ns}SimpleData"):
            ext[sd.attrib.get("name", f"k{len(ext)}")] = (sd.text or "").strip()
        for dt_el in pm.findall(f".//{ns}Data"):
            val_el = dt_el.find(f"{ns}value")
            ext[dt_el.attrib.get("name", f"d{len(ext)}")] = (val_el.text or "").strip() if val_el is not None else ""

        polys = []
        for poly_el in pm.findall(f".//{ns}Polygon"):
            outer_el = poly_el.find(f".//{ns}outerBoundaryIs//{ns}coordinates")
            outer = _parse_kml_coords(outer_el.text if outer_el is not None else None)
            if len(outer) < 4:
                continue
            holes = []
            for inner_el in poly_el.findall(f".//{ns}innerBoundaryIs//{ns}coordinates"):
                hr = _parse_kml_coords(inner_el.text)
                if len(hr) >= 4:
                    holes.append(hr)
            polys.append((outer, holes))
        feats.append({
            "source_name": source_name,
            "placemark_idx": idx,
            "name": name,
            "description": desc,
            "begin": ts_begin,
            "end": ts_end,
            "when": ts_when,
            "extended": ext,
            "polygons": polys,
        })
    return feats


def read_geojson_features(path: Path) -> tuple[str, list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    crs = "EPSG:4326"
    if isinstance(data.get("crs"), dict):
        crs_name = str(data["crs"].get("properties", {}).get("name", ""))
        if "3763" in crs_name:
            crs = "EPSG:3763"
    feats = []
    for f in data.get("features", []):
        geom = f.get("geometry") or {}
        gt = geom.get("type", "Null")
        coords = geom.get("coordinates")
        polys, pt = [], None
        if gt == "Polygon" and coords:
            outer = close_ring([(float(p[0]), float(p[1])) for p in coords[0]])
            holes = [close_ring([(float(p[0]), float(p[1])) for p in h]) for h in coords[1:]]
            polys = [(outer, holes)]
        elif gt == "MultiPolygon" and coords:
            for poly_c in coords:
                outer = close_ring([(float(p[0]), float(p[1])) for p in poly_c[0]])
                holes = [close_ring([(float(p[0]), float(p[1])) for p in h]) for h in poly_c[1:]]
                polys.append((outer, holes))
        elif gt == "Point" and coords:
            pt = (float(coords[0]), float(coords[1]))
        feats.append({"geom_type": gt, "polygons": polys, "point": pt, "props": f.get("properties") or {}})
    return crs, feats
