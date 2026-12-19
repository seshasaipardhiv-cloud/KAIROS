# Prior-Art Notes (Written BEFORE Building — ML Rule v2 #9)

All references below were directly opened at their `arxiv.org/abs/...` pages on 2026-12-19.
No citations were invented. Novelty claims not established in reviewed sources are explicitly marked
**"not found in reviewed sources"** (never claimed as "first").

---

## Core Model 8 — AlphaFire (Policy-Value + Quantile CVaR + Progressive-Widening MCTS + Expert Iteration)

1. **Silver, D., Hubert, T., Schrittwieser, J., Antonoglou, I., Lai, M., Guez, A., Lanctot, M., Sifre, L., Kumaran, D., Graepel, T., Lillicrap, T., Simonyan, K., & Hassabis, D. (2017).** *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm* (AlphaZero). [https://arxiv.org/abs/1712.01815](https://arxiv.org/abs/1712.01815)
   - **What differs:** AlphaZero uses a scalar expected-value head over fixed board-game grids without safety-gate masking, tail-risk CVaR objectives, or variable-count entity tokens. AlphaFire uses permutation-invariant token representations of fire-front/unit/cut-segment candidates, hard feasibility/safety masks, and a distributional quantile head targeting CVaR over wildfire loss `J`.
2. **Dabney, W., Ostrovski, G., Silver, D., & Munos, R. (2018).** *Implicit Quantile Networks for Distributional Reinforcement Learning* (IQN). [https://arxiv.org/abs/1806.06923](https://arxiv.org/abs/1806.06923)
   - **What differs:** IQN learns an implicit quantile function for model-free value-based control (Atari). AlphaFire uses a fixed-quantile distributional value head paired with PUCT/progressive-widening tree search and warm-start expert iteration against a deterministic stub/physics wildfire engine.
3. **Zhang, Z., Ghosh, A., & Lan, T. (2025).** *Tail-Risk-Safe Monte Carlo Tree Search under PAC-Level Guarantees*. [https://arxiv.org/abs/2508.05441](https://arxiv.org/abs/2508.05441)
   - **What differs:** Targets PAC-level tail-risk safety bounds in MCTS. AlphaFire here is an empirical engineering prototype combining quantile CVaR evaluation with hard domain feasibility masks, progressive widening, OOD fallback, and offline ONNX CPU export without claiming formal PAC bounds under wildfire model mismatch.
- **Scope note:** A wildfire dispatcher combining Set Transformer unit/front/cut-segment tokens, quantile CVaR expert iteration, hard feasibility masking, and OOD physics fallback was **not found in reviewed sources**.

---

## Model 9 — Latent World Model + CEM MPC

1. **Hansen, N., Su, H., & Wang, X. (2023).** *TD-MPC2: Scalable, Robust World Models for Continuous Control*. [https://arxiv.org/abs/2310.16828](https://arxiv.org/abs/2310.16828)
   - **What differs:** TD-MPC2 learns an implicit decoder-free latent world model for continuous control across 104 tasks. Model 9 operates over compact wildfire state summaries (fire-front/unit/resource features) with discrete masked action sequences, explicit drift monitoring, and automatic re-sync with the stub/real physics engine.
2. **Silver, D. et al. (2017).** *AlphaZero* [https://arxiv.org/abs/1712.01815](https://arxiv.org/abs/1712.01815)
   - **What differs:** Uses exact simulator transitions in MCTS instead of learned latent dynamics with CEM trajectory optimization.
3. **Zhang, Z., Ghosh, A., & Lan, T. (2025).** *Tail-Risk-Safe Monte Carlo Tree Search* [https://arxiv.org/abs/2508.05441](https://arxiv.org/abs/2508.05441)
   - **What differs:** Plans in explicit tree space rather than learned latent summary rollouts with drift re-synchronization.
- **Scope note:** Coupling a drift-monitored latent wildfire summary world model with safety-masked CEM MPC and engine re-sync was **not found in reviewed sources**.

---

## Model 10 — Adversarial Scenario Designer (Minimax Regret + Diversity)

1. **Dennis, M., Jaques, N., Vinitsky, E., Bayen, A., Russell, S., Critch, A., & Levine, S. (2020).** *Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design* (PAIRED). [https://arxiv.org/abs/2012.02096](https://arxiv.org/abs/2012.02096)
   - **What differs:** PAIRED co-trains an adversary, protagonist, and antagonist RL policy using regret estimates. Model 10 parameterizes wildfire scenarios (ignitions, wind-shift schedules, fuel moisture, unit starts), computes minimax regret directly against a reference planner (`tuned_heuristic_planner`) and current policy, enforces contract validation on every generated scenario, and adds pairwise diversity regularization to prevent mode collapse.
2. **Silver, D. et al. (2017).** *AlphaZero* [https://arxiv.org/abs/1712.01815](https://arxiv.org/abs/1712.01815)
   - **What differs:** Self-play fixes game rules; Model 10 mutates physical wildfire scenario parameters under contract validity.
3. **Yu, C. et al. (2021).** *MAPPO* [https://arxiv.org/abs/2103.01955](https://arxiv.org/abs/2103.01955)
   - **What differs:** Optimizes multi-agent policies on given task distributions rather than generating adversarial contract-checked wildfire scenarios.
- **Scope note:** Contract-validated minimax-regret wildfire scenario design evaluated against hand-crafted stress tests (wind shift, fewer units, multi-ignition) was **not found in reviewed sources**.

---

## Model 11 — MAPPO Comparison Baseline (NOT Novelty)

1. **Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., & Wu, Y. (2021).** *The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games* (MAPPO). [https://arxiv.org/abs/2103.01955](https://arxiv.org/abs/2103.01955)
   - **What differs:** Implemented here strictly as an action-masked multi-agent PPO **comparison baseline** (shared actor with centralized value function over token representations) on identical wildfire stub scenarios, reporting update instability honestly.
2. **Dabney, W. et al. (2018).** *IQN* [https://arxiv.org/abs/1806.06923](https://arxiv.org/abs/1806.06923)
   - **What differs:** Value-based distributional RL versus on-policy actor-critic with GAE and clipped PPO objective.
3. **Dennis, M. et al. (2020).** *PAIRED / UED* [https://arxiv.org/abs/2012.02096](https://arxiv.org/abs/2012.02096)
   - **What differs:** Trains on fixed scenario distribution rather than adversarial scenario generation.
