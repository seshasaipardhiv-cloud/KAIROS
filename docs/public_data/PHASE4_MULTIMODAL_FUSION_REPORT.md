# KAIROS Phase 4 — Multimodal Fusion & Missing-Modality Robustness Report

> **Task & Claim Boundary:** Static post-fire burned-area segmentation (`EFFIS burned_mask`, `NaN = 0.0` unburned background per official `eo4wildfires.py`). This evaluates **observation extraction & sensor fusion**, NOT dynamic fine-grid fire-spread forecasting.

## 1. Expanded Real Dataset (`EO4Wildfires`, Official Disjoint Events)

- **Source:** `https://huggingface.co/datasets/AUA-Informatics-Lab/eo4wildfires` (`CC BY-SA 4.0`).
- **Acquisition:** Streamed first `188.74 MB` of `eo4wildfires.tar.gz` (`126.9 s`, `~1.46 MB/s`) through `zlib.decompressobj` + tar parser + `h5py` (retaining Phase 3 NaN mask fix).
- **Verified counts (16× Phase 3):** **`327` complete event cubes** (`0` unknown, `0` cross-split overlap, `327/327` positive masks):
  - **Train:** `206` events (`26` naturally missing Sentinel-1 SAR)
  - **Val:** `55` events (`6` naturally missing S1)
  - **Test:** `66` events (`8` naturally missing S1; `pos_frac = 0.49807`, const-prev `Brier = 0.25000`)
- **Total naturally missing Sentinel-1 SAR:** **`40 / 327` (`12.2%`)** — making explicit missing-modality masks scientifically essential.
- **Note on sampling:** Sequential archive prefix (events appear in shuffled/hash order inside `eo4wildfires.tar.gz`, NOT ordered by size/region), verified against `files_{train,val,test}.csv.gz`. Not the full 31,730-event archive (`1.03%`).

## 2. Full 33-Model Benchmark (`64×64` CPU, 20 Epochs, 3 Seeds `[42, 101, 202]`, Val-Only Thresholds)

| Model / Fusion Mode | Params | Clean PR-AUC (mean ± std) | Clean ROC-AUC | Clean F1 (mean ± std) | Event Macro F1 | Optical Dropped PR-AUC | SAR Dropped PR-AUC | Mean Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cross_attention`** | **255,457** | **`0.74426 ± 0.00376`** | **`0.75801`** | **`0.72079 ± 0.00419`** | `0.69720` | `0.68109` | `0.70436` | `57.6s` |
| `late_fusion` | 235,586 | `0.73962 ± 0.00614` | `0.75359` | `0.71710 ± 0.00106` | `0.69609` | `0.68956` | `0.68860` | `98.0s` |
| `cross_attn_wx_film` | 270,881 | `0.73167 ± 0.00402` | `0.75116` | `0.71598 ± 0.00129` | `0.69548` | `0.68911` | `0.70560` | `56.2s` |
| `cross_attn_moddrop` | 255,457 | `0.72719 ± 0.00347` | `0.74797` | `0.71527 ± 0.00129` | `0.69475` | **`0.70186`** | `0.70557` | `54.0s` |
| `segformer_mit_b0` (12ch) | 824,137 | `0.72661 ± 0.00472` | `0.74911` | `0.71808 ± 0.00226` | **`0.70041`** | **`0.70913`** | `0.71783` | `40.4s` |
| `early_concat` (12ch) | 118,657 | `0.72554 ± 0.00425` | `0.74719` | `0.71532 ± 0.00092` | `0.69471` | `0.70269` | `0.71705` | `30.2s` |
| `swin_tiny_seg` (12ch) | 1,048,965 | `0.72319 ± 0.01112` | `0.74637` | `0.71575 ± 0.00109` | `0.69773` | `0.68603` | `0.71770` | `50.4s` |
| `convnext_tiny_seg` (12ch) | 1,005,921 | `0.72138 ± 0.01001` | `0.74230` | `0.71325 ± 0.00326` | `0.69474` | `0.69484` | **`0.72092`** | `44.8s` |
| `gated_fusion` | 287,521 | `0.72033 ± 0.01912` | `0.74144` | `0.71253 ± 0.00079` | `0.69046` | `0.68169` | `0.68620` | `54.7s` |
| `optical_only` (S2 6ch) | 117,793 | `0.71668 ± 0.00657` | `0.74526` | `0.71603 ± 0.00149` | `0.69734` | `0.71668`* | `0.71668`* | `23.2s` |
| `sar_only` (S1 6ch) | 117,793 | `0.69846 ± 0.00776` | `0.73857` | `0.71248 ± 0.00074` | `0.69140` | `0.69846`* | `0.69846`* | `30.1s` |

*\*Unimodal baselines (`optical_only`, `sar_only`) only consume their own sensor; their repeated columns reflect invariance to dropping the unused sensor.*

## 3. Formal Hypothesis Outcomes (EO4Wildfires)

- **H2 (SAR complements optical / works when optical is degraded):** **SUPPORTED (moderate, consistent across seeds).**
  - On clean data, adding S1 SAR to S2 optical improves PR-AUC across every fusion design (`0.7167 → 0.7255–0.7443`).
  - Under simulated complete optical occlusion (`mask_opt = 0`), SAR-enabled models retain **`PR-AUC = 0.681–0.709`** (well above random `0.498`), nearly matching standalone `sar_only` (`0.6985`).
- **H3 (Cross-attention/gated fusion beats simple early concatenation):** **PARTIAL / DIRECTIONALLY SUPPORTED (cross-attention YES; gated NO).**
  - **`cross_attention`** beats `early_concat` by **`+0.01872` PR-AUC** (`0.7443 ± 0.0038` vs `0.7255 ± 0.0043`) and **`+0.01082` ROC-AUC** (`0.7580` vs `0.7472`) across **all 3 seeds**, with `late_fusion` second (`0.7396`).
  - Event-level bootstrap 95% CIs on `n=66` test events overlap (`~[0.69, 0.79]` vs `[0.68, 0.78]`), so statistical significance at `α=0.05` across events is **not** claimed.
  - **`gated_fusion`** (`0.7203 ± 0.0191`) **failed** to beat `early_concat` (`0.7255`) — reported honestly as a negative finding.
- **H5 (Modality dropout improves missing-sensor robustness):** **SUPPORTED (clear clean-vs-robustness trade-off).**
  - Adding `mod_drop_p=0.25` to `cross_attention` sacrifices **`-0.0171`** clean PR-AUC (`0.7443 → 0.7272`), but recovers **`+0.0208` PR-AUC under optical occlusion** (`0.6811 → 0.7019`), bringing it right back up to standalone `sar_only` (`0.6985`).
  - Adding **NASA POWER 31-day temporal weather FiLM** (`cross_attn_wx_film`) slightly lifts clean PR-AUC over `cross_attn_moddrop` (`0.7272 → 0.7317`), showing mild benefit from compact FiLM conditioning (unlike Phase 3's spatial broadcast which overfit).
- **H6 (Larger scratch transformers beat compact fusion/U-Net on EO4W):** **MIXED / INCONCLUSIVE.**
  - Single-stream **`segformer_mit_b0`** (`824K`, `0.7266`) achieved the **highest event-macro F1 (`0.7004`)**, slightly beating `early_concat` (`0.7255`, `0.6947`), while `swin_tiny_seg` (`0.7232`) and `convnext_tiny_seg` (`0.7214`) trailed compact `cross_attention` (`255K`, `0.7443`) on `n=206` training events trained from scratch.

## 4. Artifacts & Reproduction

- Checkpoints (33 `.pt` files with SHA-256) + `metrics.json` + `split_manifest.json` + `fusion_and_robustness.png` under `experiments/public_multimodal/phase4_eo4w_fusion/`.
- Reproduction:
  ```powershell
  python scripts/public_data/stream_eo4wildfires_prefix.py --max-mb 180 --max-seconds 360
  python scripts/public_data/train_phase4_eo4w_fusion.py --size 64 --epochs 20 --seeds 42,101,202
  ```
