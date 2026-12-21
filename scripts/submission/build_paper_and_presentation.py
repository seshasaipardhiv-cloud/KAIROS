"""Generate:
  1. submission/paper/KAIROS_RESEARCH_PAPER.pdf (clean multi-page academic PDF via matplotlib PdfPages)
  2. submission/presentation/KAIROS_FINAL_PRESENTATION.pptx (valid OOXML 18-slide editable PowerPoint)
  3. submission/presentation/KAIROS_FINAL_PRESENTATION.pdf (crisp 18-page 16:9 PDF export)

Uses ONLY stdlib zipfile/xml + matplotlib + Pillow (already installed, 100% offline).
Embeds ONLY authentic diagrams and experimental plots from submission/.
"""

from __future__ import annotations

import html
import re
import textwrap
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[2]
SUB = ROOT / "submission"
PLOTS = SUB / "results" / "plots"
ARCH = SUB / "architecture"


# ---------------------------------------------------------------------------
# 1. Research Paper PDF (typeset from KAIROS_RESEARCH_PAPER.md + embedded figures)
# ---------------------------------------------------------------------------

def build_paper_pdf() -> Path:
    md_path = SUB / "paper" / "KAIROS_RESEARCH_PAPER.md"
    out_pdf = SUB / "paper" / "KAIROS_RESEARCH_PAPER.pdf"
    text = md_path.read_text(encoding="utf-8")

    # Strip simple markdown markers for clean print layout
    lines_raw = text.splitlines()
    blocks: list[tuple[str, str]] = []
    for ln in lines_raw:
        s = ln.rstrip()
        if not s:
            blocks.append(("gap", ""))
        elif s.startswith("# "):
            blocks.append(("h1", s[2:].strip()))
        elif s.startswith("## "):
            blocks.append(("h2", s[3:].strip()))
        elif s.startswith("### "):
            blocks.append(("h3", s[4:].strip()))
        elif s.startswith("---"):
            blocks.append(("rule", ""))
        elif s.startswith("|"):
            # Skip markdown alignment separator rows
            if re.match(r"^\|[\s:\-\|]+\|$", s.strip()):
                continue
            clean = "  |  ".join(c.strip() for c in s.strip().strip("|").split("|"))
            clean = clean.replace("**", "").replace("`", "")
            blocks.append(("table", clean))
        else:
            clean = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
            clean = re.sub(r"\*(.*?)\*", r"\1", clean)
            clean = clean.replace("`", "")
            if clean.startswith("> "):
                blocks.append(("quote", clean[2:]))
            else:
                blocks.append(("p", clean))

    with PdfPages(out_pdf) as pdf:
        fig_w, fig_h = 8.5, 11.0
        left, right, top, bottom = 0.08, 0.92, 0.93, 0.06
        y = top
        page_num = 1
        fig = plt.figure(figsize=(fig_w, fig_h))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")

        def finish_page() -> None:
            nonlocal page_num
            ax.text(0.5, 0.03, f"KAIROS Research Manuscript  •  Page {page_num}", ha="center", va="center", fontsize=7.5, color="#64748b")
            pdf.savefig(fig)
            plt.close(fig)
            page_num += 1

        def new_page() -> None:
            nonlocal fig, ax, y
            fig = plt.figure(figsize=(fig_w, fig_h))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            ax.text(left, 0.965, "KAIROS: Evidence-Scoped Wildfire Digital Twin", fontsize=7.5, color="#64748b")
            ax.plot([left, right], [0.955, 0.955], color="#cbd5e1", lw=0.6)
            y = top

        def ensure(dy: float) -> None:
            nonlocal y
            if y - dy < bottom:
                finish_page()
                new_page()

        for kind, content in blocks:
            if kind == "gap":
                y -= 0.008
            elif kind == "rule":
                ensure(0.015)
                ax.plot([left, right], [y, y], color="#94a3b8", lw=0.7)
                y -= 0.012
            elif kind == "h1":
                wrapped = textwrap.wrap(content, 58)
                ensure(0.032 * len(wrapped) + 0.02)
                for wl in wrapped:
                    ax.text(left, y, wl, fontsize=14.5, fontweight="bold", color="#0f172a", va="top")
                    y -= 0.028
                y -= 0.008
            elif kind == "h2":
                ensure(0.045)
                y -= 0.006
                ax.text(left, y, content, fontsize=11.0, fontweight="bold", color="#1e3a8a", va="top")
                y -= 0.020
            elif kind == "h3":
                ensure(0.032)
                ax.text(left, y, content, fontsize=9.3, fontweight="bold", color="#334155", va="top")
                y -= 0.017
            elif kind == "table":
                wrapped = textwrap.wrap(content, 118)
                for wl in wrapped:
                    ensure(0.014)
                    ax.text(left, y, wl, fontsize=6.4, family="monospace", color="#0f172a", va="top")
                    y -= 0.0125
            elif kind == "quote":
                wrapped = textwrap.wrap(content, 98)
                for wl in wrapped:
                    ensure(0.016)
                    ax.text(left + 0.015, y, wl, fontsize=7.9, color="#334155", style="italic", va="top")
                    y -= 0.0145
            else:
                wrapped = textwrap.wrap(content, 102)
                for wl in wrapped:
                    ensure(0.0155)
                    ax.text(left, y, wl, fontsize=8.0, color="#1e293b", va="top")
                    y -= 0.0142

        finish_page()

        # Append Appendix Figure Pages with authentic diagrams & experimental plots
        figs = [
            ("Appendix Figure 1: KAIROS 7-Layer Evidence-Scoped Architecture", ARCH / "kairos_7layer_architecture.png"),
            ("Appendix Figure 2: Contract Data, Inference & Decision Flow", ARCH / "kairos_data_inference_flow.png"),
            ("Appendix Figure 3: Sen2Fire Phase 4 Architecture Comparison (127 Patches)", PLOTS / "p2_sen2fire_arch_comparison.png"),
            ("Appendix Figure 4: EO4Wildfires Phase 4 Multimodal Fusion & Robustness (327 Events)", PLOTS / "p1_eo4w_fusion_robustness.png"),
            ("Appendix Figure 5: NOAA GEFS v12 5-Member Rank Histograms (361 Cases)", PLOTS / "gefs_rank_histograms.png"),
            ("Appendix Figure 6: P6 Weather v2 Diagnostics & Rigor Sensitivity Tornado", PLOTS / "p6_weather_v2_diagnostics.png"),
        ]
        for title, img_p in figs:
            if not img_p.is_file():
                continue
            fig = plt.figure(figsize=(11.0, 8.5))
            ax = fig.add_axes([0.04, 0.08, 0.92, 0.80])
            ax.imshow(mpimg.imread(img_p))
            ax.axis("off")
            fig.text(0.5, 0.93, title, ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0f172a")
            fig.text(0.5, 0.03, f"KAIROS Research Manuscript  •  Page {page_num} (Authentic Generated Artifact)", ha="center", va="center", fontsize=7.5, color="#64748b")
            pdf.savefig(fig)
            plt.close(fig)
            page_num += 1

    print(f"Built {out_pdf} ({page_num - 1} pages, {out_pdf.stat().st_size:,} bytes)")
    return out_pdf


# ---------------------------------------------------------------------------
# 2. 18-Slide Final Presentation Content
# ---------------------------------------------------------------------------

SLIDES: list[dict] = [
    {
        "title": "KAIROS: An Evidence-Scoped Wildfire Digital Twin",
        "subtitle": "Uncertainty-Aware Fire-State Inference, Audited Physics Propagation & Risk-Aware Response Planning",
        "bullets": [
            "Frozen Snapshot: kairos/rigor-gap-gates  |  Base Commit: 4ef412866947eb9f3f42ffb592c08b6ca7c7f0d2",
            "Frozen Interface Contract: contracts/CONTRACT_v0.1.md  (100% Offline, Deterministic, Provenance-Tagged)",
            "Final Submission Package  •  Research Prototype (Not Operationally Certified)",
        ],
        "img": None,
        "footer": "Title & Overview  •  1 / 18",
    },
    {
        "title": "The Wildfire Decision-Making Problem",
        "subtitle": "Operational decisions happen under severe partial observability",
        "bullets": [
            "Responders must place firelines, deploy crews, and task reconnaissance BEFORE containment.",
            "Hidden fine-grid state: active fire front, arrival time, intensity, remaining fuel, suppression state.",
            "Objective J balances burned area, containment time, asset loss, and resource/travel cost.",
            "Key failure mode: treating a single deterministic map or uncalibrated forecast as ground truth.",
        ],
        "img": None,
        "footer": "Problem Statement  •  2 / 18",
    },
    {
        "title": "Why Existing Observations Are Insufficient",
        "subtitle": "Real satellite and weather streams are incomplete, delayed, noisy, and mismatched",
        "bullets": [
            "Coarse resolution & latency: satellite footprints blur active flanks and arrive minutes to hours late.",
            "Smoke, haze & clouds occlude optical visible bands (Sen2Fire RGB F1 = 0.016 on UNet!).",
            "Missing sensor passes: 40 / 327 (12.2%) real EO4Wildfires events naturally lack Sentinel-1 SAR.",
            "NWP mismatch: 0.5° GEFS grids smooth local terrain winds and show 0.13–0.35 spread/skill vs stations.",
            "CONTRACT_v0.1 invariant: unobserved or cloud-masked cells (mask == 0) are NEVER no-fire labels.",
        ],
        "img": None,
        "footer": "Observation Challenge  •  3 / 18",
    },
    {
        "title": "Research Gap and Motivation (Pre-Registered N1–N5)",
        "subtitle": "Gap-gate auditing BEFORE launching unnecessary deep learning",
        "bullets": [
            "N1 (Residual spread forecaster): BLOCKED — no real perimeter progression sequences exist yet.",
            "N2 (Fast posterior sampler distillation): KILL — real PosteriorGen + SMC P95 = 19.97 ms <= 40.0 ms!",
            "N3 (Forecast-error ensemble): Advanced from BLOCKED -> Validated Det. Pilot (41.5k pairs) + GEFS (361 cases).",
            "N4 (Suppression deconfounding): BLOCKED — zero real suppression logs; never invent causal labels.",
            "N5 (Deployment fallback): Audited — pure-stdlib physics engine runs with zero ML weights (19/19 tests).",
        ],
        "img": None,
        "footer": "Research Gap  •  4 / 18",
    },
    {
        "title": "The KAIROS Concept: Evidence Scoping",
        "subtitle": "Four strict invariants separating evidence, inference, physics, and decisions",
        "bullets": [
            "1. Explicit Provenance: every array tagged observed | derived | forecast | simulated.",
            "2. Preserved Uncertainty: posterior distributions (p20/p50/p80_min, burn_prob), never point illusions.",
            "3. No Physics Bypass: ML proposes, screens, or guides — audited physics enforces feasibility & invariants.",
            "4. Accountable Evaluation: CRN paired comparisons, group-level CIs, exact Shapley credit, failure taxonomy.",
        ],
        "img": None,
        "footer": "Core Concept  •  5 / 18",
    },
    {
        "title": "Complete 7-Layer KAIROS Architecture",
        "subtitle": "Unified monorepo governed by frozen contracts/CONTRACT_v0.1.md",
        "bullets": [],
        "img": ARCH / "kairos_7layer_architecture.png",
        "footer": "System Architecture  •  6 / 18",
    },
    {
        "title": "Evidence Provenance & Contract Data Flow",
        "subtitle": "From multi-resolution observations to auditable run_hash replays",
        "bullets": [],
        "img": ARCH / "kairos_data_inference_flow.png",
        "footer": "Data & Inference Flow  •  7 / 18",
    },
    {
        "title": "Hidden-State Inference & Posterior Uncertainty",
        "subtitle": "Scale-bridge defensive SMC particle filter + Model 7 PosteriorGenerator",
        "bullets": [
            "PosteriorGenerator (15,653 params, rectified flow): guides particles using observed cells ONLY.",
            "Fair-prior audit vs spatially interpolated PF: IoU 0.6809 -> 0.8092, MAE 0.1636 -> 0.0677, cov90 = 0.8965.",
            "FireNP (26,882 params): zero-gradient ROS multiplier adaptation, task-level conformal cov90 = 0.8950.",
            "Core ML status: FireMAE v2 KEPT (MSE 0.0231 vs 0.2318); FireMAE v1 DROPPED (0.2093 > 0.1991).",
        ],
        "img": None,
        "footer": "Hidden-State Inference  •  8 / 18",
    },
    {
        "title": "Audited Physics-Based Fire Propagation",
        "subtitle": "Deterministic reference engine + differentiable calibration + screening surrogate",
        "bullets": [
            "m2-physics/py/engine.py: pure-stdlib reference (spec/physics.md + SplitMix64 rng.md, 1,024/1,024 match).",
            "Cross-module fix: aligned M3 RNG stub identically with M2 authoritative SplitMix64 sequence.",
            "DiffEikonal (VALIDATED): autograd grad rel err = 6.0e-05; 196-param field cal 12.877 -> 1.426 m.",
            "EikonalOperatorV2 (PARTIAL): residual relu(T_base + dT), 3.657 m MAE (-58.7% vs v1), 32.05x Dijkstra.",
            "Operational boundary: EikonalV2 is for fast screening ONLY — exact Dijkstra governs dispatch.",
        ],
        "img": None,
        "footer": "Physics Propagation  •  9 / 18",
    },
    {
        "title": "Risk-Aware Bottleneck Planning",
        "subtitle": "Min-cut firelines against arrival-time uncertainty & reachability",
        "bullets": [
            "m3-decision/ converts CONTRACT_v0.1 minutes to internal seconds cleanly (contract_v01.py).",
            "Min-cut & bottleneck placement respecting intensity limits and time-feasible line construction.",
            "Optimizes under arrival-time uncertainty (p20/p50/p80_min) and CVaR-aware risk penalties.",
            "rigor/reachability.py: fire-arrival safety margin, exact Bellman-Ford parity, JSON UI overlays.",
        ],
        "img": None,
        "footer": "Risk-Aware Planning  •  10 / 18",
    },
    {
        "title": "Information-Aware Dispatch & Action Primitives",
        "subtitle": "Balancing suppression, construction, travel, and reconnaissance",
        "bullets": [
            "Contract actions: move | build_line | drop | direct_attack | observe | hold.",
            "rigor/voi.py: decision-unit Value of Information (blocks future leakage t_avail > t_dec).",
            "Simulated-trained dispatch ML: AlphaFire (J=0.274), WorldModel (0.503), Adversarial -> SURVIVE.",
            "Honest negative results: MAPPO (47.29) & Distilled Policy (25.01) -> KILL/MARGINAL.",
        ],
        "img": None,
        "footer": "Information-Aware Dispatch  •  11 / 18",
    },
    {
        "title": "Real-Data Deep Learning & Multimodal Fusion (Phases 3–4)",
        "subtitle": "53 new Phase 4 checkpoints trained offline on CPU (0 synthetic substitutes)",
        "bullets": [
            "Sen2Fire (CC BY 4.0): 127 unique CRC32-verified patches (4 + 52 + 72 - 1 overlap = 127; 78/25/24).",
            "EO4Wildfires (CC BY-SA 4.0): 327 complete .nc events (206/55/66; 40 naturally missing S1 SAR).",
            "Architectures: UNetBaseline (484K), SegFormerMiT (824K), SwinSegNet (1.05M), ConvNeXtSeg (1.01M).",
            "MultimodalFusionNet (118K–288K): 6 fusion modes + explicit modality masks + moddrop + weather FiLM.",
            "Dedicated SpectralStem preserves ALL physical bands; pretrained_weights=False for exact fairness.",
        ],
        "img": None,
        "footer": "Real-Data DL Experiments  •  12 / 18",
    },
    {
        "title": "Results: Sen2Fire Architecture Benchmark (127 Patches)",
        "subtitle": "SegFormerMiT 13ch leads (PR-AUC 0.2308 = 4.08x prev, F1 0.3383 = 2.22x UNet)",
        "bullets": [],
        "img": PLOTS / "p2_sen2fire_arch_comparison.png",
        "footer": "Sen2Fire Results (scene4 test, 3 seeds)  •  13 / 18",
    },
    {
        "title": "Results: EO4Wildfires Fusion & Occlusion Robustness",
        "subtitle": "Cross-attention #1 clean (0.7443 ± 0.0038); moddrop recovers +0.0208 under optical drop",
        "bullets": [],
        "img": PLOTS / "p1_eo4w_fusion_robustness.png",
        "footer": "EO4Wildfires Results (66 test events, 3 seeds)  •  14 / 18",
    },
    {
        "title": "Results: Weather Error (P6 v2) & GEFS v12 Rank Histograms",
        "subtitle": "2t shows cold-bias right-skew + underdispersion; 2r & wind show symmetric U-shaped underdispersion",
        "bullets": [],
        "img": PLOTS / "gefs_rank_histograms.png",
        "footer": "GEFS v12 (361 cases) & P6 v2 (41,515 pairs)  •  15 / 18",
    },
    {
        "title": "Scientific Rigor, Accountability & FPA-FOD Bias Audit",
        "subtitle": "All 8 rigor modules active (10/10 tests); FPA-FOD v2 fixed 90% Jan–Feb bias",
        "bullets": [
            "8 rigor modules: PPC, Exact Shapley/LOO credit, Conformal, Sensitivity, VOI, Scenario Grammar, Reachability, Failure Taxonomy.",
            "P5 FPA-FOD v2 (33,600 unbiased rows, 1992–2024): temporal log1p R²=0.114 (XGB) / 0.112 (LGB), PR-AUC 4x prev.",
            "Negative results preserved: median beats L2 GBDT on MAE; MW+SW geo holdout collapses XGB (R²=-0.188).",
            "P6 v2 24-station LOSO: GP cuts rh_pct RMSE 12.77% -> 10.27% (-19.5%); wind cov90=0.899, PIT KS=0.016.",
        ],
        "img": None,
        "footer": "Rigor & Tabular Audit  •  16 / 18",
    },
    {
        "title": "Demonstration, Limitations & Deployment Boundaries",
        "subtitle": "Clear separation between simulated digital twin replay and research components",
        "bullets": [
            "Offline Demo: open m4-platform/dist/replay.html (zero network, Canvas 2D, ghost fronts, unit credit).",
            "Validate contracts: python m4-platform/tools/witness_validate.py m2-physics/fixtures/calm-circle/trace.npz",
            "Key limitations: NO real dynamic fire-spread validation; small subsets (5.15% S2Fire, 1.03% EO4W, 5/31 GEFS).",
            "CPU-only scratch training; uncalibrated pos_weight segmentation probs; NOT operationally certified.",
        ],
        "img": None,
        "footer": "Demo & Limitations  •  17 / 18",
    },
    {
        "title": "Summary of Contributions & Future Directions",
        "subtitle": "Complete, reproducible, honest research submission",
        "bullets": [
            "Delivered: 7-layer contract architecture, 8 rigor modules, 89 hashed checkpoints, 17 model cards, full paper & deck.",
            "Key empirical takeaways: SegFormerMiT excels at low-data multispectral detection; cross-attention + moddrop strengthens SAR+optical fusion; GP calibration fixes underdispersed NWP error.",
            "Future work: full-archive GPU training, pretrained multispectral backbones, post-hoc calibration, 31-member GEFS archive, and real perimeter/suppression datasets (unblocking N1 & N4).",
            "Data credits: Sen2Fire (CC BY 4.0), EO4WildFires (CC BY-SA 4.0), Open-Meteo (CC BY 4.0), USDA/NOAA (US Gov PD).",
        ],
        "img": None,
        "footer": "Conclusion & Acknowledgements  •  18 / 18",
    },
]


def build_presentation_pdf() -> Path:
    out_pdf = SUB / "presentation" / "KAIROS_FINAL_PRESENTATION.pdf"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        for i, sl in enumerate(SLIDES):
            fig = plt.figure(figsize=(13.333, 7.5))
            fig.patch.set_facecolor("#0f172a" if i == 0 else "#f8fafc")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")

            if i == 0:
                ax.text(0.07, 0.72, sl["title"], fontsize=28, fontweight="bold", color="#ffffff", va="top")
                ax.text(0.07, 0.59, sl["subtitle"], fontsize=14.5, color="#93c5fd", va="top")
                ax.plot([0.07, 0.35], [0.51, 0.51], color="#38bdf8", lw=3.0)
                y = 0.43
                for b in sl["bullets"]:
                    ax.text(0.07, y, b, fontsize=11.5, color="#cbd5e1", va="top")
                    y -= 0.065
                ax.text(0.07, 0.06, sl["footer"], fontsize=9, color="#64748b")
            else:
                # Top accent bar
                ax.add_patch(plt.Rectangle((0, 0.90), 1, 0.10, facecolor="#1e3a8a", edgecolor="none"))
                ax.text(0.04, 0.955, sl["title"], fontsize=19, fontweight="bold", color="#ffffff", va="center")
                ax.text(0.04, 0.865, sl["subtitle"], fontsize=11.5, color="#334155", va="center", style="italic")
                if sl["img"] is not None and Path(sl["img"]).is_file():
                    iax = fig.add_axes([0.04, 0.08, 0.92, 0.74])
                    iax.imshow(mpimg.imread(sl["img"]))
                    iax.axis("off")
                else:
                    y = 0.76
                    for b in sl["bullets"]:
                        wrapped = textwrap.wrap(b, 96)
                        for j, wl in enumerate(wrapped):
                            prefix = "•  " if j == 0 else "    "
                            ax.text(0.06, y, prefix + wl, fontsize=13.0, color="#0f172a", va="top")
                            y -= 0.048
                        y -= 0.032
                ax.text(0.04, 0.032, "KAIROS — Evidence-Scoped Wildfire Digital Twin", fontsize=8.5, color="#64748b")
                ax.text(0.96, 0.032, sl["footer"], fontsize=8.5, color="#64748b", ha="right")
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Built {out_pdf} ({len(SLIDES)} slides, {out_pdf.stat().st_size:,} bytes)")
    return out_pdf


def _xe(s: str) -> str:
    return html.escape(s, quote=True)


def build_presentation_pptx() -> Path:
    """Build a valid, editable 16:9 OOXML PowerPoint (.pptx) using Python stdlib zipfile."""
    out_pptx = SUB / "presentation" / "KAIROS_FINAL_PRESENTATION.pptx"
    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    # Widescreen 16:9 in EMUs (13.333 in x 7.5 in)
    SW, SH = 12192000, 6858000

    media_files: dict[int, tuple[str, bytes]] = {}
    media_counter = 1
    slide_xmls: list[str] = []
    slide_rels: list[str] = []

    def text_box(shape_id: int, x: int, y: int, cx: int, cy: int, paragraphs: list[tuple[str, int, bool, str]], fill: str | None = None) -> str:
        sppr = f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        if fill:
            sppr += f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
        else:
            sppr += "<a:noFill/>"
        sppr += "<a:ln><a:noFill/></a:ln></p:spPr>"
        ps = []
        for txt, pt_sz, bold, color in paragraphs:
            b_attr = ' b="1"' if bold else ""
            ps.append(
                f'<a:p><a:pPr spcAft="120000"/><a:r><a:rPr lang="en-US" sz="{pt_sz * 100}"{b_attr}>'
                f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
                f'<a:latin typeface="Calibri"/></a:rPr><a:t>{_xe(txt)}</a:t></a:r></a:p>'
            )
        return (
            f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="Shape{shape_id}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'{sppr}<p:txBody><a:bodyPr wrap="square" anchor="t"/><a:lstStyle/>{"".join(ps)}</p:txBody></p:sp>'
        )

    for idx, sl in enumerate(SLIDES, 1):
        shapes = []
        rel_items = []
        if idx == 1:
            bg = "0F172A"
            shapes.append(text_box(2, 700000, 1400000, 10800000, 1100000, [(sl["title"], 30, True, "FFFFFF")]))
            shapes.append(text_box(3, 700000, 2600000, 10800000, 700000, [(sl["subtitle"], 16, False, "93C5FD")]))
            shapes.append(text_box(4, 700000, 3800000, 10800000, 1800000, [(b, 13, False, "CBD5E1") for b in sl["bullets"]]))
            shapes.append(text_box(5, 700000, 6200000, 10800000, 400000, [(sl["footer"], 10, False, "64748B")]))
        else:
            bg = "F8FAFC"
            shapes.append(text_box(2, 0, 0, SW, 720000, [(sl["title"], 20, True, "FFFFFF")], fill="1E3A8A"))
            shapes.append(text_box(3, 450000, 780000, 11300000, 420000, [(sl["subtitle"], 12, False, "334155")]))
            if sl["img"] is not None and Path(sl["img"]).is_file():
                from PIL import Image
                img_p = Path(sl["img"])
                with Image.open(img_p) as im:
                    iw, ih = im.size
                box_x, box_y, box_w, box_h = 450000, 1280000, 11292000, 4950000
                scale = min(box_w / iw, box_h / ih)
                dw, dh = int(iw * scale), int(ih * scale)
                dx = box_x + (box_w - dw) // 2
                dy = box_y + (box_h - dh) // 2
                m_id = media_counter
                media_counter += 1
                m_name = f"image{m_id}.png"
                media_files[m_id] = (m_name, img_p.read_bytes())
                rid = "rId1"
                rel_items.append(
                    f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{m_name}"/>'
                )
                shapes.append(
                    f'<p:pic><p:nvPicPr><p:cNvPr id="4" name="Pic{m_id}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
                    f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
                    f'<p:spPr><a:xfrm><a:off x="{dx}" y="{dy}"/><a:ext cx="{dw}" cy="{dh}"/></a:xfrm>'
                    f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
                )
            else:
                shapes.append(
                    text_box(4, 650000, 1450000, 10892000, 4600000, [("•  " + b, 15, False, "0F172A") for b in sl["bullets"]])
                )
            shapes.append(text_box(5, 450000, 6380000, 7000000, 320000, [("KAIROS — Evidence-Scoped Wildfire Digital Twin", 9, False, "64748B")]))
            shapes.append(text_box(6, 7500000, 6380000, 4242000, 320000, [(sl["footer"], 9, False, "64748B")]))

        sxml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            f'<p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="{bg}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
            '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            f'{"".join(shapes)}</p:spTree></p:cSld>'
            '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
        )
        slide_xmls.append(sxml)
        slide_rels.append(
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId99" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
            f'{"".join(rel_items)}</Relationships>'
        )

    n = len(SLIDES)
    sld_ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i + 1}"/>' for i in range(1, n + 1))
    pres_rels = "".join(
        f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        for i in range(1, n + 1)
    )
    ct_slides = "".join(
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, n + 1)
    )

    with zipfile.ZipFile(out_pptx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
            '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>'
            '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
            '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'
            f"{ct_slides}</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "ppt/presentation.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
            f'<p:sldIdLst>{sld_ids}</p:sldIdLst>'
            f'<p:sldSz cx="{SW}" cy="{SH}" type="screen16x9"/>'
            '<p:notesSz cx="6858000" cy="9144000"/></p:presentation>',
        )
        zf.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
            f'{pres_rels}<Relationship Id="rId999" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/></Relationships>',
        )
        zf.writestr(
            "ppt/slideMasters/slideMaster1.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>'
            '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
            '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>',
        )
        zf.writestr(
            "ppt/slideMasters/_rels/slideMaster1.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/></Relationships>',
        )
        zf.writestr(
            "ppt/slideLayouts/slideLayout1.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">'
            '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld></p:sldLayout>',
        )
        zf.writestr(
            "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/></Relationships>',
        )
        zf.writestr(
            "ppt/theme/theme1.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="KAIROS">'
            '<a:themeElements><a:clrScheme name="KAIROS">'
            '<a:dk1><a:srgbClr val="0F172A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
            '<a:dk2><a:srgbClr val="1E3A8A"/></a:dk2><a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>'
            '<a:accent1><a:srgbClr val="2563EB"/></a:accent1><a:accent2><a:srgbClr val="0F766E"/></a:accent2>'
            '<a:accent3><a:srgbClr val="6D28D9"/></a:accent3><a:accent4><a:srgbClr val="B45309"/></a:accent4>'
            '<a:accent5><a:srgbClr val="BE123C"/></a:accent5><a:accent6><a:srgbClr val="0369A1"/></a:accent6>'
            '<a:hlink><a:srgbClr val="2563EB"/></a:hlink><a:folHlink><a:srgbClr val="6D28D9"/></a:folHlink>'
            '</a:clrScheme><a:fontScheme name="KAIROS"><a:majorFont><a:latin typeface="Calibri"/></a:majorFont>'
            '<a:minorFont><a:latin typeface="Calibri"/></a:minorFont></a:fontScheme>'
            '<a:fmtScheme name="KAIROS"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
            '<a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
            '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
            '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme>'
            '</a:themeElements></a:theme>',
        )
        for i, (sxml, srel) in enumerate(zip(slide_xmls, slide_rels), 1):
            zf.writestr(f"ppt/slides/slide{i}.xml", sxml)
            zf.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", srel)
        for m_name, data in media_files.values():
            zf.writestr(f"ppt/media/{m_name}", data)

    print(f"Built {out_pptx} ({n} slides, {len(media_files)} embedded PNGs, {out_pptx.stat().st_size:,} bytes)")
    return out_pptx


if __name__ == "__main__":
    build_paper_pdf()
    build_presentation_pdf()
    build_presentation_pptx()
