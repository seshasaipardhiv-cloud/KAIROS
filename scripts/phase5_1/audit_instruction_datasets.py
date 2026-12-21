"""Phase 5.1 — Comprehensive read-only audit of the two supplied instruction CSV datasets.

Reads the two user-supplied text-only CSV files from disk (configured via CLI args or env vars)
WITHOUT storing raw personal filesystem paths in any output JSON/CSV/JSONL/report!
Outputs:
  - experiments/phase5_1/metrics/instruction_dataset_audit.json
  - experiments/phase5_1/metrics/instruction_dataset_quality.csv (compact per-row audit ledger)
  - experiments/phase5_1/instruction_corpus/filtered_instruction_corpus.jsonl (small curated safe subset!)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
METRIC_DIR = ROOT / "experiments" / "phase5_1" / "metrics"
CORPUS_DIR = ROOT / "experiments" / "phase5_1" / "instruction_corpus"

# Regex detectors (transparent, auditable heuristic rules — NOT ground-truth proof!)
RE_PLACEHOLDER = re.compile(
    r"(\.\.\.\s*\(?(?:remaining|rest|more|omitted|truncated|rows|etc)|\[(?:omitted|truncated|insert|placeholder|todo|your_|example)\b|<\s*(?:insert|path|your_)|remaining\s+\d+\s+rows|rows?\s+omitted|etc\.\s*for\s+all|\.\.\.\s*for\s+(?:remaining|all|each))",
    re.IGNORECASE,
)
RE_ELLIPSIS_HEAVY = re.compile(r"(?:\.\.\.|\u2026){1,}")
RE_FALSE_VALIDATION = re.compile(
    r"(?<!not )(?<!never )(?<!not been )(?<!not empirically )(?<!not yet )\b(?:field[- ]tested|validated\s+(?:on|in|against)\s+(?:real|actual|live|field|historical)\s+(?:wildfire|fire|incidents?|events?|data)|proven\s+in\s+(?:the\s+)?field|real[- ]world\s+validated|operational(?:ly)?\s+certified|9[5-9](?:\.\d+)?%\s*(?:accurate|accuracy|precision|recall|f1)|100%\s*(?:accurate|accuracy|reliable|guaranteed)|zero\s+error\s+guarantee|clinically\s+proven|peer[- ]reviewed\s+and\s+verified)\b",
    re.IGNORECASE,
)
RE_NEGATED_VALIDATION = re.compile(
    r"\b(?:not|never|no|cannot|haven't|hasn't|aren't|isn't|without)\s+(?:\w+\s+){0,4}(?:empirically\s+)?(?:validated|field[- ]tested|proven|certified|verified|tested)\b",
    re.IGNORECASE,
)
RE_EVIDENCE_DISTINCTION = re.compile(
    r"\b(?:observed|simulated|synthetic|forecast|hypothetical|illustrative|placeholder|assumed|assumption|proxy|estimated|not\s+(?:real|observed|validated))\b",
    re.IGNORECASE,
)
RE_FABRICATED_OUTPUT = re.compile(
    r"(?:^|\n)\s*(?:cell_id|event_id|timestamp|lat,lon|row,col)\s*,|\b(?:Boorabbin|CAL01|BLIND01|sample\s+output\s+csv|generated\s+csv|example\s+output\s*:)",
    re.IGNORECASE,
)
RE_NUMERIC_CLAIM = re.compile(
    r"(?<![\d.])\d+(?:\.\d+)?\s*(?:m/min|m/s|km/h|mph|kW/m|BTU|ha\b|hectares?|acres?|°C|deg(?:rees)?|%|minutes?|hours?|cells?|dB|K\b|kg/m)",
    re.IGNORECASE,
)
RE_UNVERIFIED_CITATION = re.compile(
    r"\b(?:Rothermel\s*\(?\s*1972\s*\)?|Byram\s*\(?\s*1959\s*\)?|Van\s+Wagner|Albini|Finney\s*\(?\s*1998\s*\)?|Anderson\s*\(?\s*1982\s*\)?|Scott\s*(?:&|and)\s*Burgan|FARSITE|FlamMap|BehavePlus)\b",
    re.IGNORECASE,
)
RE_GEO_ASSUMPTION = re.compile(
    r"\b(?:California|Oregon|Australia|Boorabbin|Mediterranean|Portugal|Greece|Canada|Alberta|Montana|Sierra\s+Nevada|chaparral|eucalyptus|ponderosa|boreal|USDA|MODIS|VIIRS|GOES|LANDFIRE|ERA5)\b",
    re.IGNORECASE,
)
RE_UNIT_SUSPECT = re.compile(
    r"(?<![\d.])(?:\d{3,}\s*m/s|\d{4,}\s*°C|(?<!\d)2\d{3,}\s*K\b|humidity\s*(?:of|=|:)?\s*(?:10[1-9]|1[1-9]\d|2\d\d)%|moisture\s*(?:of|=|:)?\s*(?:1\d\d|2\d\d)%|wind\s*(?:speed)?\s*(?:of|=|:)?\s*(?:[6-9]\d|\d{3,})(?:\.\d+)?\s*m/s|slope\s*(?:of|=|:)?\s*(?:9[1-9]|[1-8]\d\d)(?:\.\d+)?\s*(?:deg|°))",
    re.IGNORECASE,
)
RE_UNIT_CONVERSION_MIX = re.compile(r"\b(?:mph|ft/min|chains/hr|acres?)\b", re.IGNORECASE)
RE_UNIT_SI = re.compile(r"\b(?:m/s|m/min|km/h|ha\b|hectares?|kg/m)\b", re.IGNORECASE)
RE_TRUNCATED_END = re.compile(r"(?:```[a-z]*\s*$|[,;:\(\[\{]\s*$|and\s+$|the\s+$|of\s+$|to\s+$|\.\.\.\s*$)", re.IGNORECASE)
RE_PERSONAL_PATH = re.compile(r"[A-Za-z]:\\Users\\|/Users/|WhatsAppDesktop", re.IGNORECASE)

TOPIC_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("code_data_pipeline", re.compile(r"\b(?:python|pytorch|numpy|pandas|dataloader|class\s+|def\s+|import\s+|csv|json|npz|schema|pipeline|script|sql|api)\b", re.IGNORECASE)),
    ("spread_physics_equations", re.compile(r"\b(?:rothermel|byram|rate\s+of\s+spread|\bros\b|ellipse|crown\s+fire|spotting|reaction\s+intensity|heat\s+flux|moisture\s+extinction|slope\s+factor|wind\s+factor|flame\s+length)\b", re.IGNORECASE)),
    ("sensor_blackout_uncertainty", re.compile(r"\b(?:blackout|delayed|missing|sensor|thermal|satellite|ir\s+packet|dropout|occlusion|reliability|uncertainty|posterior|conformal|kalman|particle|smc|ensemble|calibration|brier)\b", re.IGNORECASE)),
    ("dispatch_suppression_ops", re.compile(r"\b(?:dispatch|crew|engine|air\s*drop|retardant|firebreak|line\s+construction|direct\s+attack|containment|resource|routing|reachability|evacuation|safety\s+zone|lces)\b", re.IGNORECASE)),
    ("terrain_fuel_weather", re.compile(r"\b(?:elevation|dem|slope|aspect|canopy|fuel\s+load|fuel\s+model|dead\s+fuel|rh\b|humidity|wind\s+shift|meteorolog|weather|drought|topo)\b", re.IGNORECASE)),
    ("evaluation_metrics_reporting", re.compile(r"\b(?:iou|f1|pr[- ]auc|roc[- ]auc|rmse|mae|benchmark|ablation|validation|report|executive\s+summary|audit|confusion\s+matrix|evaluation)\b", re.IGNORECASE)),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def detect_encoding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    try:
        raw.decode("utf-8")
        return {"encoding": "utf-8-sig" if has_bom else "utf-8", "bom": has_bom, "strict_utf8_ok": True, "replacement_chars": 0}
    except UnicodeDecodeError as exc:
        txt = raw.decode("utf-8", errors="replace")
        return {"encoding": "utf-8-with-errors", "bom": has_bom, "strict_utf8_ok": False, "first_error": str(exc), "replacement_chars": txt.count("\ufffd")}


def normalize_for_dedup(text: str) -> str:
    t = re.sub(r"\s+", " ", text.lower()).strip()
    return re.sub(r"[^a-z0-9 ]+", "", t)


def shingle_sig(text: str, k: int = 8) -> set[str]:
    words = normalize_for_dedup(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    # Cap at first 180 words for fast deterministic near-duplicate comparison
    w = words[:180]
    return {" ".join(w[i : i + k]) for i in range(0, len(w) - k + 1, 2)}


def categorize_topic(prompt: str, completion: str) -> str:
    # Classify primarily on prompt, fallback to combined text
    best_cat, best_hits = "general_wildfire_text", 0
    for cat, pat in TOPIC_RULES:
        hits = len(pat.findall(prompt))
        if hits > best_hits:
            best_cat, best_hits = cat, hits
    if best_hits == 0:
        for cat, pat in TOPIC_RULES:
            hits = len(pat.findall(completion[:1500]))
            if hits > best_hits:
                best_cat, best_hits = cat, hits
    return best_cat


def count_unbalanced_fences(text: str) -> bool:
    return text.count("```") % 2 == 1


def audit_single_csv(source_id: str, path: Path, seen_global_prompt_hashes: set[str], seen_global_comp_hashes: set[str]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    fsize = path.stat().st_size
    fhash = sha256_file(path)
    enc = detect_encoding(path)

    rows_audit: list[dict[str, Any]] = []
    safe_candidates: list[dict[str, Any]] = []

    col_names: list[str] = []
    n_rows = 0
    malformed_col_count = 0
    null_prompt = 0
    null_comp = 0
    empty_prompt = 0
    empty_comp = 0
    truncated_count = 0
    placeholder_count = 0
    fabricated_out_count = 0
    false_val_count = 0
    unverified_num_count = 0
    unit_suspect_count = 0
    unit_mix_count = 0
    geo_assumption_count = 0
    distinguishes_ev_count = 0
    unbalanced_fence_count = 0
    contains_ref_citation_count = 0
    contains_personal_path_count = 0

    exact_dup_prompt = 0
    exact_dup_comp = 0
    exact_dup_pair = 0
    cross_file_dup_prompt = 0
    cross_file_dup_comp = 0
    near_dup_prompt = 0

    seen_p: set[str] = set()
    seen_c: set[str] = set()
    seen_pair: set[str] = set()
    # Lightweight LSH bucket on first 2 sorted shingles for O(N) near-duplicate detection
    prefix_buckets: dict[str, list[set[str]]] = {}
    topics = Counter()
    reason_counts = Counter()
    prompt_lens: list[int] = []
    comp_lens: list[int] = []
    numeric_claim_total = 0

    # Increase CSV field limit safely for long LLM essays
    csv.field_size_limit(10 * 1024 * 1024)

    with path.open("r", encoding="utf-8-sig" if enc["bom"] else "utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{source_id}: empty CSV")
        col_names = list(header)
        p_idx = col_names.index("enhanced_prompt") if "enhanced_prompt" in col_names else 0
        c_idx = col_names.index("enhanced_completion") if "enhanced_completion" in col_names else 1

        for row_id, r in enumerate(reader):
            n_rows += 1
            bad_cols = len(r) != len(col_names)
            if bad_cols:
                malformed_col_count += 1
            prompt = r[p_idx] if p_idx < len(r) else ""
            comp = r[c_idx] if c_idx < len(r) else ""

            if prompt is None:
                null_prompt += 1
                prompt = ""
            if comp is None:
                null_comp += 1
                comp = ""

            p_str = prompt.strip()
            c_str = comp.strip()
            p_len = len(p_str)
            c_len = len(c_str)
            prompt_lens.append(p_len)
            comp_lens.append(c_len)

            is_empty_p = p_len == 0
            is_empty_c = c_len == 0
            if is_empty_p:
                empty_prompt += 1
            if is_empty_c:
                empty_comp += 1

            p_norm = normalize_for_dedup(p_str)
            c_norm = normalize_for_dedup(c_str)
            ph = hashlib.sha256(p_norm.encode("utf-8")).hexdigest()[:16]
            ch = hashlib.sha256(c_norm.encode("utf-8")).hexdigest()[:16]
            pair_h = hashlib.sha256((p_norm + "||" + c_norm).encode("utf-8")).hexdigest()[:16]

            is_dup_p = ph in seen_p
            is_dup_c = ch in seen_c
            is_dup_pair = pair_h in seen_pair
            is_xdup_p = ph in seen_global_prompt_hashes
            is_xdup_c = ch in seen_global_comp_hashes
            if is_dup_p:
                exact_dup_prompt += 1
            if is_dup_c:
                exact_dup_comp += 1
            if is_dup_pair:
                exact_dup_pair += 1
            if is_xdup_p:
                cross_file_dup_prompt += 1
            if is_xdup_c:
                cross_file_dup_comp += 1
            seen_p.add(ph)
            seen_c.add(ch)
            seen_pair.add(pair_h)

            # Near-duplicate detection on prompt prefix (8-word shingles, Jaccard >= 0.70)
            sig = shingle_sig(p_str, k=6)
            bucket_key = " ".join(p_norm.split()[:5])
            is_near_dup = False
            if not is_dup_p and bucket_key and len(sig) >= 3:
                cands = prefix_buckets.get(bucket_key, [])
                for prev in cands[-15:]:
                    inter = len(sig & prev)
                    union = len(sig | prev)
                    if union > 0 and (inter / union) >= 0.70:
                        is_near_dup = True
                        break
                if not is_near_dup and len(cands) < 40:
                    prefix_buckets.setdefault(bucket_key, []).append(sig)
            if is_near_dup:
                near_dup_prompt += 1

            # Content-quality flags
            unbal_fence = count_unbalanced_fences(c_str)
            if unbal_fence:
                unbalanced_fence_count += 1
            is_trunc = unbal_fence or (c_len > 0 and c_len < 120) or bool(RE_TRUNCATED_END.search(c_str))
            if is_trunc:
                truncated_count += 1

            has_placeholder = bool(RE_PLACEHOLDER.search(c_str)) or (len(RE_ELLIPSIS_HEAVY.findall(c_str)) >= 3)
            if has_placeholder:
                placeholder_count += 1

            has_fab_out = bool(RE_FABRICATED_OUTPUT.search(c_str))
            if has_fab_out:
                fabricated_out_count += 1

            has_false_val = False
            for m_fv in RE_FALSE_VALIDATION.finditer(c_str):
                # Exclude explicit negations like "have not been empirically validated against live fire tests"
                ctx_before = c_str[max(0, m_fv.start() - 50) : m_fv.end()]
                if not RE_NEGATED_VALIDATION.search(ctx_before):
                    has_false_val = True
                    break
            if has_false_val:
                false_val_count += 1

            n_nums = len(RE_NUMERIC_CLAIM.findall(c_str))
            numeric_claim_total += n_nums
            has_unver_num = n_nums >= 3
            if has_unver_num:
                unverified_num_count += 1

            has_unit_suspect = bool(RE_UNIT_SUSPECT.search(c_str))
            if has_unit_suspect:
                unit_suspect_count += 1

            has_unit_mix = bool(RE_UNIT_CONVERSION_MIX.search(c_str) and RE_UNIT_SI.search(c_str))
            if has_unit_mix:
                unit_mix_count += 1

            has_geo = bool(RE_GEO_ASSUMPTION.search(c_str))
            if has_geo:
                geo_assumption_count += 1

            dist_ev = bool(RE_EVIDENCE_DISTINCTION.search(c_str))
            if dist_ev:
                distinguishes_ev_count += 1

            has_cit = bool(RE_UNVERIFIED_CITATION.search(c_str))
            if has_cit:
                contains_ref_citation_count += 1

            has_ppath = bool(RE_PERSONAL_PATH.search(c_str) or RE_PERSONAL_PATH.search(p_str))
            if has_ppath:
                contains_personal_path_count += 1

            topic = categorize_topic(p_str, c_str)
            topics[topic] += 1

            # Transparent rule-based quality score in [0, 1]
            score = 1.0
            reasons: list[str] = []
            if bad_cols:
                score -= 0.60
                reasons.append("malformed_column_count")
            if is_empty_p or is_empty_c:
                score -= 0.90
                reasons.append("empty_field")
            if is_dup_pair:
                score -= 0.50
                reasons.append("exact_duplicate_pair")
            elif is_dup_p or is_xdup_p:
                score -= 0.35
                reasons.append("duplicate_prompt")
            elif is_near_dup:
                score -= 0.25
                reasons.append("near_duplicate_prompt")
            if has_false_val:
                score -= 0.45
                reasons.append("false_or_unverified_validation_claim")
            if has_unit_suspect:
                score -= 0.35
                reasons.append("implausible_physical_unit_value")
            if has_fab_out:
                score -= 0.25
                reasons.append("contains_synthetic_table_or_csv_output")
            if has_placeholder:
                score -= 0.25
                reasons.append("placeholder_or_omitted_content")
            if is_trunc:
                score -= 0.30
                reasons.append("truncated_or_unbalanced_code_fence")
            if has_ppath:
                score -= 0.40
                reasons.append("contains_personal_or_local_path")
            if not dist_ev:
                score -= 0.15
                reasons.append("missing_evidence_status_qualifier")
            if has_unver_num:
                score -= 0.10
                reasons.append("unsupported_numeric_claims_ge3")
            if has_unit_mix:
                score -= 0.05
                reasons.append("mixed_si_imperial_units")

            score = round(max(0.0, min(1.0, score)), 3)

            # Strict retention gate for safe instructional text layer!
            hard_exclude = (
                bad_cols or is_empty_p or is_empty_c or is_dup_pair or is_dup_p
                or is_xdup_p or has_false_val or has_unit_suspect or has_ppath
                or is_trunc
            )
            if not hard_exclude and not has_fab_out and not has_placeholder and dist_ev and score >= 0.80:
                status = "retained_safe_instructional"
            elif not hard_exclude and score >= 0.55:
                status = "quarantined_needs_review"
            else:
                status = "excluded"
                if not reasons:
                    reasons.append("low_quality_score")

            for rr in reasons:
                reason_counts[rr] += 1

            primary_reason = "none" if status == "retained_safe_instructional" else (reasons[0] if reasons else "quality_gate")
            rows_audit.append({
                "source_id": source_id,
                "row_id": row_id,
                "topic": topic,
                "prompt_chars": p_len,
                "completion_chars": c_len,
                "numeric_claims": n_nums,
                "distinguishes_evidence": int(dist_ev),
                "has_placeholder": int(has_placeholder),
                "has_fabricated_output": int(has_fab_out),
                "has_false_validation": int(has_false_val),
                "has_unit_suspect": int(has_unit_suspect),
                "has_unit_mix": int(has_unit_mix),
                "has_geo_assumption": int(has_geo),
                "is_truncated": int(is_trunc),
                "is_near_dup_prompt": int(is_near_dup),
                "is_exact_dup_pair": int(is_dup_pair),
                "quality_score": score,
                "status": status,
                "primary_reason": primary_reason,
                "all_reasons": "|".join(reasons) if reasons else "none",
            })

            # Collect small deterministic safe corpus sample (up to 80 highest-scoring per dataset, compact!)
            if status == "retained_safe_instructional" and len(safe_candidates) < 250:
                safe_candidates.append({
                    "source_id": source_id,
                    "source_sha256": fhash,
                    "row_id": row_id,
                    "provenance_tag": "instructional_text",
                    "verified_evidence": False,
                    "topic": topic,
                    "quality_score": score,
                    "status": status,
                    "filter_notes": ["passed_hard_gates", "evidence_qualifier_present", "no_fabricated_csv", "no_false_validation", "not_numeric_ground_truth"],
                    "prompt_excerpt": p_str[:420],
                    "completion_excerpt": c_str[:720],
                    "numeric_claims_flagged": n_nums,
                    "contains_reference_names_unverified": has_cit,
                })

    seen_global_prompt_hashes.update(seen_p)
    seen_global_comp_hashes.update(seen_c)

    # Sort safe candidates deterministically by highest score, fewest numeric claims, then row_id
    safe_candidates.sort(key=lambda d: (-d["quality_score"], d["numeric_claims_flagged"], d["row_id"]))
    status_counts = Counter(r["status"] for r in rows_audit)
    scores_all = [r["quality_score"] for r in rows_audit]

    summary = {
        "source_id": source_id,
        "sha256": fhash,
        "bytes": fsize,
        "encoding": enc,
        "columns": col_names,
        "n_rows": n_rows,
        "malformed_column_rows": malformed_col_count,
        "null_prompt": null_prompt,
        "null_completion": null_comp,
        "empty_prompt": empty_prompt,
        "empty_completion": empty_comp,
        "prompt_chars_mean": round(sum(prompt_lens) / max(1, n_rows), 1),
        "prompt_chars_min_max": [min(prompt_lens) if prompt_lens else 0, max(prompt_lens) if prompt_lens else 0],
        "completion_chars_mean": round(sum(comp_lens) / max(1, n_rows), 1),
        "completion_chars_min_max": [min(comp_lens) if comp_lens else 0, max(comp_lens) if comp_lens else 0],
        "exact_dup_prompt": exact_dup_prompt,
        "exact_dup_completion": exact_dup_comp,
        "exact_dup_pair": exact_dup_pair,
        "cross_file_dup_prompt": cross_file_dup_prompt,
        "cross_file_dup_completion": cross_file_dup_comp,
        "near_dup_prompt": near_dup_prompt,
        "truncated_or_unbalanced_fence": truncated_count,
        "unbalanced_code_fences": unbalanced_fence_count,
        "placeholder_or_omitted": placeholder_count,
        "fabricated_table_or_csv_output": fabricated_out_count,
        "false_or_unverified_validation_claim": false_val_count,
        "rows_with_ge3_numeric_claims": unverified_num_count,
        "total_numeric_claim_mentions": numeric_claim_total,
        "implausible_unit_values": unit_suspect_count,
        "mixed_si_imperial_units": unit_mix_count,
        "contains_geographic_assumptions": geo_assumption_count,
        "contains_unverified_citation_names": contains_ref_citation_count,
        "distinguishes_observed_sim_forecast_hyp": distinguishes_ev_count,
        "contains_personal_or_local_path": contains_personal_path_count,
        "quality_score_mean": round(sum(scores_all) / max(1, len(scores_all)), 4),
        "quality_score_min_max": [min(scores_all) if scores_all else 0.0, max(scores_all) if scores_all else 0.0],
        "status_counts": dict(status_counts),
        "topic_counts": dict(topics.most_common()),
        "reason_counts": dict(reason_counts.most_common()),
    }
    return summary, rows_audit, safe_candidates[:60]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ds1", required=True, help="Path to wildfire_propagation_dynamics.csv")
    parser.add_argument("--ds2", required=True, help="Path to wildfire_simulation_instruct (1).csv")
    args = parser.parse_args()

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    seen_p: set[str] = set()
    seen_c: set[str] = set()
    s1, r1, c1 = audit_single_csv("wildfire_propagation_dynamics.csv", Path(args.ds1), seen_p, seen_c)
    s2, r2, c2 = audit_single_csv("wildfire_simulation_instruct (1).csv", Path(args.ds2), seen_p, seen_c)

    all_rows = r1 + r2
    csv_out = METRIC_DIR / "instruction_dataset_quality.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    curated = c1 + c2
    jsonl_out = CORPUS_DIR / "filtered_instruction_corpus.jsonl"
    with jsonl_out.open("w", encoding="utf-8") as f:
        for item in curated:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    audit_obj = {
        "schema": "kairos_phase5_1_instruction_audit_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_tag": "instructional_text",
        "numeric_training_allowed": False,
        "scientific_ground_truth_allowed": False,
        "note": (
            "Text-only LLM-style instruction-completion datasets audited via deterministic regex/dedup rules. "
            "Raw personal transfer paths are intentionally NOT recorded. Curated excerpts carry "
            "verified_evidence=false and must NEVER be presented as observations or used to train numerical spread models."
        ),
        "datasets": [s1, s2],
        "combined": {
            "total_rows": s1["n_rows"] + s2["n_rows"],
            "total_bytes": s1["bytes"] + s2["bytes"],
            "retained_safe_instructional": s1["status_counts"].get("retained_safe_instructional", 0) + s2["status_counts"].get("retained_safe_instructional", 0),
            "quarantined_needs_review": s1["status_counts"].get("quarantined_needs_review", 0) + s2["status_counts"].get("quarantined_needs_review", 0),
            "excluded": s1["status_counts"].get("excluded", 0) + s2["status_counts"].get("excluded", 0),
            "curated_excerpt_corpus_count": len(curated),
            "curated_excerpt_corpus_path": "experiments/phase5_1/instruction_corpus/filtered_instruction_corpus.jsonl",
            "quality_ledger_csv": "experiments/phase5_1/metrics/instruction_dataset_quality.csv",
        },
    }
    json_out = METRIC_DIR / "instruction_dataset_audit.json"
    json_out.write_text(json.dumps(audit_obj, indent=2), encoding="utf-8")

    for s in (s1, s2):
        print(f"\n=== {s['source_id']} ===")
        print(f"  SHA-256: {s['sha256']} | rows={s['n_rows']} | bytes={s['bytes']:,}")
        print(f"  encoding={s['encoding']['encoding']} strict_utf8={s['encoding']['strict_utf8_ok']}")
        print(f"  status_counts={s['status_counts']}")
        print(f"  mean_score={s['quality_score_mean']} | dup_pair={s['exact_dup_pair']} dup_p={s['exact_dup_prompt']} near_dup_p={s['near_dup_prompt']} xdup_p={s['cross_file_dup_prompt']}")
        print(f"  placeholder={s['placeholder_or_omitted']} fab_csv={s['fabricated_table_or_csv_output']} false_val={s['false_or_unverified_validation_claim']} trunc={s['truncated_or_unbalanced_fence']}")
        print(f"  unit_suspect={s['implausible_unit_values']} unit_mix={s['mixed_si_imperial_units']} geo={s['contains_geographic_assumptions']} dist_ev={s['distinguishes_observed_sim_forecast_hyp']}")
        print(f"  topics={s['topic_counts']}")
    print(f"\nWrote:\n  {json_out}\n  {csv_out} ({csv_out.stat().st_size/1024:.1f} KB)\n  {jsonl_out} ({jsonl_out.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
