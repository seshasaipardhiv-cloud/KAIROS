# Per-Cell Trust Map Formula (`trust.py`)

> **Status:** `[ASSUMPTION]` — parameters (`scale`, penalty weights) are documented modeling choices pending multi-source empirical calibration (`QUESTIONS.md` Q8).

Given `K >= 1` co-registered independent estimates $E_1(r, c), \dots, E_K(r, c)$ on the target grid `(rows, cols)`:

1. **Median consensus** at each cell $(r, c)$:
   $$m(r, c) = \mathrm{median}_{k \in \mathcal{V}(r, c)}\, E_k(r, c)$$
   where $\mathcal{V}(r, c)$ is the set of finite estimates at $(r, c)$.

2. **Mean Absolute Disagreement (MAD-to-median)**:
   $$d(r, c) = \frac{1}{|\mathcal{V}(r, c)|} \sum_{k \in \mathcal{V}(r, c)} |E_k(r, c) - m(r, c)|$$
   For $K = 1$, $d(r, c) = 0$.

3. **Disagreement trust factor** with positive characteristic scale $s > 0$ (when `scale=None` and $K \ge 2$, defaults to `max(IQR, std, 1e-6)` over cross-source absolute deviations `|E_k - m|`; when $K = 1$, falls back to pooled value scale):
   $$T_{\mathrm{disagree}}(r, c) = \exp\!\left(-\frac{d(r, c)}{s}\right) \in (0, 1]$$
   Cells with only a single finite estimate ($|\mathcal{V}(r, c)| = 1$) lack independent cross-source verification and are capped at `0.85` (`[ASSUMPTION]`).

4. **Missing/imputation penalty** $p(r, c) \in [0, 1]$ (default `0.0`):
   $$T(r, c) = \mathrm{clip}\!\Big(T_{\mathrm{disagree}}(r, c) \cdot \big(1 - p(r, c)\big),\; 0.0,\; 1.0\Big)$$

5. **Special cases**:
   - If $|\mathcal{V}(r, c)| = 0$, $T(r, c) = 0.0$.
   - Identical estimates ($d = 0$) across $|\mathcal{V}(r, c)| \ge 2$ sources with no imputation penalty ($p = 0$) yield $T = 1.0$.
   - Single-source cells ($|\mathcal{V}(r, c)| = 1$) are capped at `0.85` (`[ASSUMPTION]`).
   - Higher cross-source disagreement or higher imputation penalty strictly reduces $T(r, c)$.

Output dtype is C-contiguous `float32`, strictly bounded in `[0, 1]`, matching `CONTRACT_v0.1.md` §2.
