# PRIOR_ART — `m2-physics/ml`

> **Rule:** Only methods actually verified/known in this repository session are cited — no invented citations or URLs. Novelty claims are stated strictly as **"not found in reviewed sources"**, never "first".

1. **Fast Marching / Minimum Travel Time wildfire spread:** Standard Dijkstra / MTT anisotropic travel-time formulation (classic fire-growth graph solver baseline implemented in `toy_planner.py`).
2. **Differentiable Physics / Soft-Min Relaxation:** Soft-min Boltzmann relaxation of Bellman-Ford / shortest-path updates to enable PyTorch autograd through anisotropic travel-time fields (`diff_eikonal.py`).
3. **Neural Operators & Conditional Flow Matching:** Compact convolutional U-Net operator with weak eikonal-residual regularization (`models/eikonal_operator.py`) and conditional rectified flow matching with observation-operator guidance on observed cells only (`models/posterior_generator.py`), coupled with a defensive-mixture Feynman-Kac particle filter (`smc.py`).

*External citation status (`[VERIFY]`):* DNS is offline in this environment, so live arXiv fetching could not be performed for new M2 citations in this session; exact arXiv IDs/URLs are omitted rather than guessed. Novelty of combining soft-min differentiable anisotropic eikonal placement, operator residual loss, and defensive-mixture flow-matching SMC under WITNESS Contract v0.1 is **not found in reviewed sources**.
