"""DuckDB provenance store with layer, lineage, and cell_lineage tables + SQL views (S5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from . import VALID_TAGS
from .hashing import get_code_version, sha256_bytes

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS layers (
    layer_name VARCHAR PRIMARY KEY,
    source VARCHAR NOT NULL,
    native_res_m DOUBLE NOT NULL,
    native_crs VARCHAR NOT NULL,
    timestamp VARCHAR NOT NULL,
    quality VARCHAR NOT NULL,
    tag VARCHAR NOT NULL CHECK (tag IN ('observed', 'derived', 'forecast', 'simulated')),
    code_version VARCHAR NOT NULL,
    checksum VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS lineage (
    edge_id VARCHAR PRIMARY KEY,
    output_layer VARCHAR NOT NULL,
    input_layer VARCHAR NOT NULL,
    operation VARCHAR NOT NULL,
    parameters_json VARCHAR NOT NULL,
    code_version VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS cell_lineage (
    layer_name VARCHAR NOT NULL,
    row_idx INTEGER NOT NULL,
    col_idx INTEGER NOT NULL,
    source_layer VARCHAR NOT NULL,
    source_ref VARCHAR NOT NULL,
    value DOUBLE,
    method VARCHAR NOT NULL,
    quality_flag VARCHAR NOT NULL,
    tag VARCHAR NOT NULL CHECK (tag IN ('observed', 'derived', 'forecast', 'simulated')),
    checksum VARCHAR NOT NULL,
    PRIMARY KEY (layer_name, row_idx, col_idx)
);

CREATE OR REPLACE VIEW v_cell_lineage AS
SELECT
    c.layer_name,
    c.row_idx,
    c.col_idx,
    c.value,
    c.method,
    c.quality_flag,
    c.tag,
    c.checksum,
    c.source_layer,
    l.source AS source,
    l.native_res_m,
    l.native_crs,
    l.timestamp,
    l.quality AS layer_quality,
    l.code_version,
    src.source AS raw_source,
    src.native_res_m AS raw_native_res_m,
    src.tag AS raw_tag,
    src.checksum AS raw_checksum
FROM cell_lineage c
LEFT JOIN layers l ON c.layer_name = l.layer_name
LEFT JOIN layers src ON c.source_layer = src.layer_name;

CREATE OR REPLACE VIEW v_layer_summary AS
SELECT
    l.layer_name,
    l.source,
    l.native_res_m,
    l.native_crs,
    l.timestamp,
    l.quality,
    l.tag,
    l.code_version,
    l.checksum,
    COUNT(DISTINCT e.input_layer) AS upstream_count,
    COUNT(DISTINCT c.row_idx || ':' || c.col_idx) AS tracked_cells
FROM layers l
LEFT JOIN lineage e ON l.layer_name = e.output_layer
LEFT JOIN cell_lineage c ON l.layer_name = c.layer_name
GROUP BY
    l.layer_name,
    l.source,
    l.native_res_m,
    l.native_crs,
    l.timestamp,
    l.quality,
    l.tag,
    l.code_version,
    l.checksum
ORDER BY l.layer_name;
"""


class ProvenanceStore:
    """Offline DuckDB provenance database tracking layers, transforms, and cell lineage."""

    def __init__(self, db_path: str | Path = ":memory:", read_only: bool = False) -> None:
        self.db_path = str(db_path)
        self.read_only = bool(read_only)
        if self.db_path != ":memory:" and not self.read_only:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(self.db_path, read_only=self.read_only)
        if not self.read_only:
            self.conn.execute(SCHEMA_SQL)

    def __enter__(self) -> "ProvenanceStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    def _validate_tag(self, tag: str) -> None:
        if tag not in VALID_TAGS:
            raise ValueError(f"Invalid provenance tag '{tag}'; must be one of {VALID_TAGS}")

    def register_layer(
        self,
        layer_name: str,
        source: str,
        native_res_m: float,
        native_crs: str,
        timestamp: str,
        quality: str,
        tag: str,
        checksum: str,
        code_version: str | None = None,
    ) -> None:
        self._validate_tag(tag)
        cv = code_version or get_code_version()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO layers
                (layer_name, source, native_res_m, native_crs, timestamp, quality, tag, code_version, checksum)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [layer_name, source, float(native_res_m), native_crs, timestamp, quality, tag, cv, checksum],
        )

    def record_lineage(
        self,
        output_layer: str,
        input_layer: str,
        operation: str,
        parameters: dict[str, Any] | None = None,
        code_version: str | None = None,
    ) -> str:
        cv = code_version or get_code_version()
        params_json = json.dumps(parameters or {}, sort_keys=True, ensure_ascii=True)
        edge_id = sha256_bytes(f"{output_layer}|{input_layer}|{operation}|{params_json}|{cv}".encode("utf-8"))[:24]
        self.conn.execute(
            """
            INSERT OR REPLACE INTO lineage
                (edge_id, output_layer, input_layer, operation, parameters_json, code_version)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [edge_id, output_layer, input_layer, operation, params_json, cv],
        )
        return edge_id

    def register_grid_cell_lineage(
        self,
        layer_name: str,
        values: np.ndarray,
        source_layer: str,
        source_ref: str,
        method: str,
        quality_flag: str,
        tag: str,
        checksum: str,
        overrides: dict[tuple[int, int], tuple[str, str]] | None = None,
    ) -> int:
        """Bulk-insert per-cell lineage rows for a 2D layer via DataFrame registration."""
        self._validate_tag(tag)
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array for cell lineage, got {arr.ndim}D")
        rows, cols = arr.shape
        rr, cc = np.indices((rows, cols))
        methods = np.full(rows * cols, method, dtype=object)
        qflags = np.full(rows * cols, quality_flag, dtype=object)
        if overrides:
            for (r, c), (ov_method, ov_flag) in overrides.items():
                if isinstance(r, bool) or isinstance(c, bool):
                    raise TypeError(f"Override coordinate ({r!r}, {c!r}) cannot be bool")
                ri, ci = int(r), int(c)
                if not (0 <= ri < rows and 0 <= ci < cols):
                    raise IndexError(f"Override coordinate ({ri}, {ci}) out of bounds for shape ({rows}, {cols})")
                idx = ri * cols + ci
                methods[idx] = ov_method
                qflags[idx] = ov_flag

        df = pd.DataFrame(
            {
                "layer_name": np.full(rows * cols, layer_name, dtype=object),
                "row_idx": rr.ravel().astype(np.int32),
                "col_idx": cc.ravel().astype(np.int32),
                "source_layer": np.full(rows * cols, source_layer, dtype=object),
                "source_ref": np.full(rows * cols, source_ref, dtype=object),
                "value": arr.ravel(),
                "method": methods,
                "quality_flag": qflags,
                "tag": np.full(rows * cols, tag, dtype=object),
                "checksum": np.full(rows * cols, checksum, dtype=object),
            }
        )
        self.conn.register("_tmp_cell_lineage", df)
        try:
            self.conn.execute("DELETE FROM cell_lineage WHERE layer_name = ?", [layer_name])
            self.conn.execute("INSERT INTO cell_lineage SELECT * FROM _tmp_cell_lineage")
        finally:
            self.conn.unregister("_tmp_cell_lineage")
        return int(rows * cols)

    def where_did_cell_come_from(
        self, layer_name: str, row_idx: int, col_idx: int
    ) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT * FROM v_cell_lineage
            WHERE layer_name = ? AND row_idx = ? AND col_idx = ?
            """,
            [layer_name, int(row_idx), int(col_idx)],
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def layer_summary(self) -> list[dict[str, Any]]:
        cur = self.conn.execute("SELECT * FROM v_layer_summary")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def lineage_edges(self, output_layer: str | None = None) -> list[dict[str, Any]]:
        if output_layer is not None:
            cur = self.conn.execute("SELECT * FROM lineage WHERE output_layer = ? ORDER BY edge_id", [output_layer])
        else:
            cur = self.conn.execute("SELECT * FROM lineage ORDER BY output_layer, edge_id")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]
