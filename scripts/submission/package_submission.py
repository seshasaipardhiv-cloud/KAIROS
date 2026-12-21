"""Build KAIROS_FINAL_SUBMISSION.zip and KAIROS_FINAL_SUBMISSION_MANIFEST.csv.

Includes clean source code, contracts, rigor, docs, submission package (paper, deck,
diagrams, model cards, manifests, results), and lightweight experiment summaries.
Strictly excludes secrets, .env, .git, .venv*, caches, raw/processed third-party data,
data/external_user_dataset/, m4-platform/work/, and large/binary model checkpoints
(.pt/.pth/.onnx/.grib2/.nc).
"""

from __future__ import annotations

import csv
import hashlib
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_ZIP = ROOT / "KAIROS_FINAL_SUBMISSION.zip"
OUT_CSV = ROOT / "KAIROS_FINAL_SUBMISSION_MANIFEST.csv"

EXCLUDE_DIRS = {
    ".git", ".venv", ".venv-kairos-train", "__pycache__", ".pytest_cache",
    "node_modules", ".mypy_cache", ".ruff_cache",
}
EXCLUDE_REL_PREFIXES = (
    "data/public/raw/",
    "data/public/processed/",
    "data/external_user_dataset/",
    "m4-platform/work/",
    "m3-decision/ml/work/",
    "m1-data/ml/work/",
    "m2-physics/ml/work/",
)
EXCLUDE_SUFFIXES = {".pt", ".pth", ".onnx", ".grib2", ".nc", ".bin", ".tar", ".gz", ".zip", ".pyc", ".pyo", ".exe", ".dll", ".pyd"}
SECRET_RE = re.compile(r"(AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{32,}|-----BEGIN [A-Z ]+PRIVATE KEY-----)")


def classify_purpose(rel: str) -> str:
    if rel.startswith("submission/paper/"):
        return "research_manuscript"
    if rel.startswith("submission/presentation/"):
        return "final_presentation"
    if rel.startswith("submission/architecture/"):
        return "architecture_diagram"
    if rel.startswith("submission/model_cards/"):
        return "model_card"
    if rel.startswith("submission/manifests/"):
        return "manifest"
    if rel.startswith("submission/results/"):
        return "results_summary_or_plot"
    if rel.startswith("submission/demo/"):
        return "demo_walkthrough"
    if rel.startswith("submission/"):
        return "submission_doc"
    if rel.startswith("contracts/"):
        return "frozen_contract"
    if rel.startswith("rigor/"):
        return "rigor_module"
    if rel.startswith("docs/"):
        return "documentation"
    if rel.startswith("scripts/"):
        return "pipeline_or_build_script"
    if rel.startswith("experiments/"):
        return "experiment_summary_artifact"
    if rel.startswith("m1-data/"):
        return "m1_data_and_core_ml"
    if rel.startswith("m2-physics/"):
        return "m2_physics_and_inference"
    if rel.startswith("m3-decision/"):
        return "m3_planning_and_dispatch"
    if rel.startswith("m4-platform/"):
        return "m4_platform_and_replay"
    if rel.startswith("data/public/manifests/"):
        return "public_dataset_catalog"
    return "root_repo_file"


def should_include(p: Path) -> bool:
    rel = p.relative_to(ROOT).as_posix()
    if rel in ("KAIROS_FINAL_SUBMISSION.zip", "KAIROS_FINAL_SUBMISSION_MANIFEST.csv"):
        return False
    if p.name.startswith(".env"):
        return False
    if any(part in EXCLUDE_DIRS for part in p.parts):
        return False
    if any(rel.startswith(pref) for pref in EXCLUDE_REL_PREFIXES):
        return False
    if rel.startswith("data/") and not rel.startswith("data/public/manifests/"):
        return False
    # Allow PPTX inside submission/presentation/ (even though zip-based, it's NOT .zip)
    if p.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    # Skip large binaries > 5 MB (e.g. giant parquet/npz) while keeping small fixtures
    if p.stat().st_size > 5 * 1024 * 1024:
        return False
    return True


def main() -> int:
    included: list[Path] = []
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and should_include(p):
            included.append(p)

    # Secret scan across text files being packaged
    secret_hits = []
    for p in included:
        if p.suffix.lower() in (".py", ".md", ".json", ".yaml", ".yml", ".toml", ".txt", ".ps1", ".sh", ".csv", ".ts", ".js", ".html"):
            if p.stat().st_size < 1_000_000:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if SECRET_RE.search(txt):
                    secret_hits.append(p.relative_to(ROOT).as_posix())
    if secret_hits:
        raise RuntimeError(f"ABORT: secret pattern hit in {secret_hits}")

    rows = []
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in included:
            rel = p.relative_to(ROOT).as_posix()
            data = p.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            zf.writestr(rel, data)
            rows.append({
                "path": rel,
                "purpose": classify_purpose(rel),
                "bytes": len(data),
                "sha256": sha,
            })

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "purpose", "bytes", "sha256"])
        w.writeheader()
        w.writerows(rows)

    zip_sz = OUT_ZIP.stat().st_size
    zip_sha = hashlib.sha256(OUT_ZIP.read_bytes()).hexdigest()
    print(f"PACKAGED: {OUT_ZIP.name} | files={len(rows)} | size={zip_sz:,} bytes ({zip_sz / 1e6:.2f} MB) | sha256={zip_sha}")
    print(f"MANIFEST: {OUT_CSV.name} | rows={len(rows)} | secret_hits=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
