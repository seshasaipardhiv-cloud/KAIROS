# PRIOR_ART — `m1-data/ml` (Verified Published Methods)

> **Rule:** Every citation below was checked via web search and verified against its arXiv record. No citations are invented. Novelty claims are stated strictly as **"not found in reviewed sources"**, never "first".

## Model 1 — `FireMAE` (Spatiotemporal Masked Autoencoder)

Closest published methods reviewed:
1. **Masked Autoencoders Are Scalable Vision Learners** — Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, Ross Girshick (2021/2022, CVPR 2022). https://arxiv.org/abs/2111.06377
   - *What differs:* FireMAE tokenizes **3D spatiotemporal wildfire state tensors** `(T, r, c)` combining landscape layers, weather summaries, discrete fire states, and explicit observation masks, adding sensor-style coarse-footprint/unobserved masking and a light weather-perturbation contrastive term.
2. **U-Net: Convolutional Networks for Biomedical Image Segmentation** — Olaf Ronneberger, Philipp Fischer, Thomas Brox (2015, MICCAI 2015). https://arxiv.org/abs/1505.04597
   - *What differs:* Used here as an inductive reference for dense spatial encoder-decoder reconstruction; FireMAE uses patch-tokenized transformer blocks with asymmetric masked encoding.
3. **TS2Vec: Towards Universal Representation of Time Series** — Zhihan Yue, Yujing Wang, Juanyong Duan, Tianmeng Yang, Congrui Huang, Yunhai Tong, Bixiong Xu (2021/2022, AAAI 2022). https://arxiv.org/abs/2106.10466
   - *What differs:* TS2Vec models pure 1D temporal sequences contrastively; FireMAE combines 3D spatiotemporal masked reconstruction with cross-view weather-perturbation alignment.

*Novelty note:* Exact combination of masked 3D wildfire tensors with sensor-footprint + unobserved-region masking and contract-v0.1 provenance tags was **not found in reviewed sources**.

## Model 2 — `DataDefectModel` (Corruption-Aware Detector & Inpainter)

Closest published methods reviewed:
1. **U-Net: Convolutional Networks for Biomedical Image Segmentation** — Olaf Ronneberger, Philipp Fischer, Thomas Brox (2015, MICCAI 2015). https://arxiv.org/abs/1505.04597
   - *What differs:* Adapted here as a compact multi-head U-Net producing both per-cell `defect_prob (r,c)`, defect `kind_logits`, and masked-gap inpainting strictly to modulate the contract `trust` map without deleting data (K3 rule).
2. **Masked Autoencoders Are Scalable Vision Learners** — Kaiming He et al. (2021/2022). https://arxiv.org/abs/2111.06377
   - *What differs:* Rather than self-supervised pretraining alone, `DataDefectModel` supervises explicit physical/schema corruptions (unit swaps, sentinel runs, duplicated rows, spatial shifts, resolution mismatches, wind-convention flips).
3. **TS2Vec** — Zhihan Yue et al. (2021/2022). https://arxiv.org/abs/2106.10466
   - *What differs:* Inspires awareness of temporal gap anomalies; our model operates jointly on 2D raster fields and synthetic sensor anomalies.

*Novelty note:* Coupling synthetic contract-level corruption classification (incl. wind-convention flips) with trust-map modulation under a non-deletion invariant was **not found in reviewed sources**.

## Model 3 — `RegimeEncoder` (Contrastive Weather-Window Encoder)

Closest published methods reviewed:
1. **TS2Vec: Towards Universal Representation of Time Series** — Zhihan Yue et al. (2021/2022, AAAI 2022). https://arxiv.org/abs/2106.10466
   - *What differs:* Lightweight 1D dilated-conv encoder over contract `Weather.npz` windows (`wind_speed_ms`, `wind_to_deg` as sin/cos, `temp_c`, `rh_pct`, `precip_mm`) with regime-preserving augmentations (noise, small shifts, amplitude jitter) mapped to a discrete `RegimeTable`.
2. **Masked Autoencoders Are Scalable Vision Learners** — Kaiming He et al. (2021/2022). https://arxiv.org/abs/2111.06377
   - *What differs:* Uses InfoNCE contrastive separation across weather regimes rather than patch reconstruction.
3. **Attentive Neural Processes** — Hyunjik Kim et al. (2019). https://arxiv.org/abs/1901.05761
   - *What differs:* Encodes global weather context embeddings for regime clustering rather than conditional spatial function regression.

## Model 4 — `FireNP` (Attentive Conditional Neural Process)

Closest published methods reviewed:
1. **Attentive Neural Processes** — Hyunjik Kim, Andriy Mnih, Jonathan Schwarz, Marta Garnelo, S. M. Ali Eslami, Dan Rosenbaum, Oriol Vinyals, Yee Whye Teh (2019, ICLR 2019). https://arxiv.org/abs/1901.05761
   - *What differs:* Applied to spatial wildfire ROS multiplier adaptation from sparse context observations `{cell_features, observed_arrival_residual}` with zero test-time gradient steps, outputting `(mult_mean, mult_sigma)` and an explicit OOD score with constant-multiplier fallback.
2. **U-Net** — Olaf Ronneberger et al. (2015). https://arxiv.org/abs/1505.04597
   - *What differs:* Operates on irregular sparse context sets via cross-attention rather than dense fixed-grid convolutions.
3. **TS2Vec** — Zhihan Yue et al. (2021/2022). https://arxiv.org/abs/2106.10466
   - *What differs:* Performs meta-learned conditional heteroscedastic regression (`mean`, `sigma`) rather than contrastive sequence embedding.

*Novelty note:* Meta-trained attentive neural process for zero-gradient ROS multiplier adaptation under injected `x0.6`/`x1.5` forecast bias was **not found in reviewed sources**.
