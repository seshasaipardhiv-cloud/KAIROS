# m3-decision/ml

Member 3 (`@m3-owner`) ML v2 module: learned search, latent world model, adversarial scenario designer, MAPPO comparison baseline, distillation, and ONNX CPU export with parity tests.

- **Branch:** `m3/ml-dispatcher`
- **Milestone tag:** `m3-ml2-v1.0` (historical tag at `8d3eff9`; latest fixes live on `m3/ml-dispatcher`)
- **Docs:** [KILL_CRITERIA.md](KILL_CRITERIA.md), [PRIOR_ART.md](PRIOR_ART.md), [INTERFACE.md](INTERFACE.md), [REPORT.md](REPORT.md), [QUESTIONS.md](QUESTIONS.md)
- **Offline:** Zero network, CDN, pretrained downloads, or LLM calls at runtime.

```bash
make -C m3-decision/ml test
make -C m3-decision/ml conformance
```
