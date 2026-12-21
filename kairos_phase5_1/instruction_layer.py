"""Safe provenance-preserving instruction-data support layer (Phase 5.1).

Strictly separates `INSTRUCTIONAL TEXT` (unverified LLM-style explanatory excerpts)
from `OBSERVED`, `DERIVED`, `FORECAST`, and `SIMULATED` KAIROS evidence.

Hard invariants:
  - Never returns `verified_evidence = True` for any instructional excerpt.
  - Never supplies numerical fire states, spread forecasts, or calibration targets.
  - Clearly tags every answer with `evidence_class = "INSTRUCTIONAL TEXT (UNVERIFIED)"`.
  - Strips/rejects any query result that would masquerade as real-world field validation.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "experiments" / "phase5_1" / "instruction_corpus" / "filtered_instruction_corpus.jsonl"

_TOKEN_RE = re.compile(r"[a-z0-9_]{3,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "not", "but", "can", "will", "how", "what", "why", "when",
    "where", "into", "over", "using", "use", "used", "about", "which", "would",
    "could", "should", "their", "there", "then", "than", "also", "more", "some",
})


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


class SafeInstructionRetriever:
    """Offline lexical retriever over audited, filtered instructional excerpts."""

    def __init__(self, corpus_path: Path | None = None) -> None:
        self.corpus_path = Path(corpus_path) if corpus_path is not None else DEFAULT_CORPUS
        self.records: list[dict[str, Any]] = []
        self._tokens: list[set[str]] = []
        if self.corpus_path.exists():
            with self.corpus_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    # Enforce hard provenance guard at load time
                    if rec.get("provenance_tag") != "instructional_text" or rec.get("verified_evidence") is not False:
                        raise ValueError(
                            f"Refusing record {rec.get('source_id')}#{rec.get('row_id')}: "
                            "must carry provenance_tag='instructional_text' and verified_evidence=False"
                        )
                    self.records.append(rec)
                    txt = f"{rec.get('topic', '')} {rec.get('prompt_excerpt', '')} {rec.get('completion_excerpt', '')}"
                    self._tokens.append(_tokenize(txt))

    def query(self, question: str, *, top_k: int = 3, topic: str | None = None) -> dict[str, Any]:
        """Return unverified instructional excerpts alongside explicit non-evidence disclaimer."""
        q_toks = _tokenize(question)
        scored: list[tuple[float, dict[str, Any]]] = []
        for rec, r_toks in zip(self.records, self._tokens):
            if topic is not None and rec.get("topic") != topic:
                continue
            if not q_toks or not r_toks:
                continue
            inter = len(q_toks & r_toks)
            if inter == 0:
                continue
            jac = inter / max(1.0, float(len(q_toks)))
            score = jac * (0.7 + 0.3 * float(rec.get("quality_score", 0.0)))
            scored.append((score, rec))
        scored.sort(key=lambda kv: (-kv[0], kv[1].get("source_id", ""), int(kv[1].get("row_id", 0))))
        hits = []
        for sc, rec in scored[: max(0, top_k)]:
            hits.append({
                "match_score": round(float(sc), 4),
                "evidence_class": "INSTRUCTIONAL TEXT (UNVERIFIED)",
                "verified_evidence": False,
                "numeric_training_allowed": False,
                "source_id": rec["source_id"],
                "source_sha256": rec["source_sha256"],
                "row_id": rec["row_id"],
                "topic": rec["topic"],
                "quality_score": rec["quality_score"],
                "status": rec["status"],
                "filter_notes": rec.get("filter_notes", []),
                "prompt_excerpt": rec["prompt_excerpt"],
                "completion_excerpt": rec["completion_excerpt"],
                "warning": (
                    "Unverified instructional text only. Not a measurement, not a KAIROS simulation output, "
                    "and NOT field-validated evidence. Do not use embedded numbers as ground truth."
                ),
            })
        return {
            "query": question,
            "evidence_class": "INSTRUCTIONAL TEXT (UNVERIFIED)",
            "verified_kairos_output": False,
            "numeric_evidence_returned": False,
            "n_corpus_records": len(self.records),
            "hits": hits,
            "disclaimer": (
                "Instructional support excerpts are strictly segregated from OBSERVED, DERIVED, FORECAST, "
                "and SIMULATED KAIROS outputs. For authoritative predictions, query KAIROS model artifacts."
            ),
        }

    def format_with_kairos_separation(
        self,
        question: str,
        verified_kairos_summary: dict[str, Any] | None = None,
        *,
        top_k: int = 2,
    ) -> dict[str, Any]:
        """Keep authoritative KAIROS outputs and instructional excerpts in disjoint top-level keys."""
        return {
            "kairos_outputs_section": {
                "present": verified_kairos_summary is not None,
                "note": "Carry explicit OBSERVED/DERIVED/FORECAST/SIMULATED tags per field.",
                "payload": verified_kairos_summary,
            },
            "instructional_support_section": self.query(question, top_k=top_k),
        }
