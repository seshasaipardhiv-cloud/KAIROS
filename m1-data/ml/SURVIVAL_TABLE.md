# SURVIVAL TABLE — `m1-data/ml` (`m1-ml2-v1.0`)

> **Honest Kill-Rule Report:** Every model is graded strictly against `KILL_CRITERIA.md` on disjoint synthetic splits (`simulated-trained`).

| Model | Verdict | Evidence |
| --- | :---: | --- |
| `FireMAE` | **DROPPED** | recon MSE 0.2223 vs mean-patch 0.1858; downstream wins=0/3 at n_labeled=32. |
| `DataDefectModel` | **KEPT** | macro-F1 0.716 vs rule baseline 0.184; inpaint MAE 0.1956 vs bilinear 0.1650. |
| `RegimeEncoder` | **KEPT** | ARI 1.000 vs k-means 0.737; linear probe acc 1.000 vs k-means 0.425. |
| `FireNP` | **KEPT** | K=16 MAE 0.161 vs const 0.287 vs GBM 0.163; cov90=0.874. |
