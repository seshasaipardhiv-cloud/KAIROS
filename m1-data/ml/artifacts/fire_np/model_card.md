# Model Card — `FireNP`

- **Provenance Tag:** `simulated-trained` (NEVER present as real-world operational accuracy)
- **Compute Tier:** `T0` (CPU-only verified)
- **Parameters:** `26882`
- **Wall Time (s):** `10.676`
- **Kill-Criteria Verdict:** **`KEPT`** — K=16 (200 tasks, 5 seeds): MAE 0.164 vs const 0.293 vs Ridge 0.215 vs GBM 0.169; group-conformal task-simultaneous cov90=0.895 [0.8448, 0.9303] (mean width=1.004, cell cov90=0.993); raw cell cov90=0.835 [0.8104, 0.8596]; note: GBM/Ridge beat FireNP at K=32 and x0.6 bias.
- **Export Parity (TorchScript):** size `146330` B, latency `2.59` ms, `peak_python_bytes` `1223` B *(Python heap allocations only, not total process or PyTorch tensor memory)*, max_abs_diff `0.00e+00` (ok=True), edge_ok=True
- **torch.export Feasibility:** ok=True (torch.export.export succeeded on CPU; in-memory graph check only, no `.pt2` artifact saved)
- **ONNX Export:** exported=False (onnx/onnxscript not installed in offline environment (onnxruntime only); TorchScript CPU parity verified.)

## Intended Use

Attentive conditional neural process for zero-gradient ROS multiplier adaptation. Uses group-level (task-exchangeable) split-conformal calibration; pooled-cell calibration retained strictly as a non-independent diagnostic.

## Safety & Limitations

- Learned outputs may propose, prune, or guide — they NEVER bypass physics likelihood checks, invariants, or safety gates.
- Trained strictly on synthetic/toy_sim data with disjoint scenario/seed splits.
- OOD fallback required when gating decisions (`utils.UncertaintyWrapper`).

## Metrics Summary

```json
{
  "params": 26882,
  "wall_time_s": 10.676,
  "by_context_k": {
    "4": {
      "n_tasks": 200,
      "n_points": 8800,
      "fire_np_mae": 0.1614,
      "fire_np_rmse": 0.1927,
      "constant_mae": 0.2985,
      "ridge_mae": 0.2066,
      "gbm_mae": 0.2128,
      "raw_width_90_mean": 0.5558,
      "raw_width_90_median": 0.5377,
      "group_conformal_width_90_mean": 1.2647,
      "group_conformal_width_90_median": 1.2235,
      "pooled_diag_width_90_mean": 0.6646,
      "pooled_diag_width_90_median": 0.643,
      "group_q80": 3.0046,
      "group_q90": 3.7425,
      "group_q95": 4.3157,
      "group_rank_90": 73,
      "task_simultaneous_cov80": 0.75,
      "task_simultaneous_cov80_ci95": [
        0.6857,
        0.8049
      ],
      "task_simultaneous_cov90": 0.935,
      "task_simultaneous_cov90_ci95": [
        0.892,
        0.9616
      ],
      "task_simultaneous_cov95": 0.98,
      "task_simultaneous_cov95_ci95": [
        0.9497,
        0.9922
      ],
      "group_cell_cov80": 0.9851,
      "group_cell_cov80_cluster_ci95": [
        0.9792,
        0.991
      ],
      "group_cell_cov90": 0.9972,
      "group_cell_cov90_cluster_ci95": [
        0.9952,
        0.9991
      ],
      "group_cell_cov95": 0.9995,
      "group_cell_cov95_cluster_ci95": [
        0.9991,
        1.0
      ],
      "raw_cell_cov90": 0.8268,
      "raw_cell_cov90_cluster_ci95": [
        0.8043,
        0.8493
      ],
      "pooled_diag_non_independent": {
        "note": "Historical diagnostic ONLY; pooled query cells violate i.i.d. exchangeability under within-task correlation.",
        "q90": 1.9668,
        "cell_cov90": 0.8965,
        "pooled_wilson_ci95": [
          0.8899,
          0.9027
        ],
        "task_cluster_ci95": [
          0.8788,
          0.9141
        ]
      },
      "by_seed": {
        "1585": {
          "fire_np_mae": 0.1603,
          "gbm_mae": 0.2005,
          "ridge_mae": 0.1963,
          "constant_mae": 0.3006,
          "raw_cell_cov90": 0.8318,
          "pooled_diag_cell_cov90": 0.8994,
          "group_cell_cov90": 0.996,
          "task_simul_cov90": 0.95
        },
        "2685": {
          "fire_np_mae": 0.1516,
          "gbm_mae": 0.2147,
          "ridge_mae": 0.2102,
          "constant_mae": 0.2929,
          "raw_cell_cov90": 0.8483,
          "pooled_diag_cell_cov90": 0.9062,
          "group_cell_cov90": 0.9977,
          "task_simul_cov90": 0.9
        },
        "3785": {
          "fire_np_mae": 0.1773,
          "gbm_mae": 0.2234,
          "ridge_mae": 0.2197,
          "constant_mae": 0.2595,
          "raw_cell_cov90": 0.7881,
          "pooled_diag_cell_cov90": 0.8744,
          "group_cell_cov90": 0.9966,
          "task_simul_cov90": 0.925
        },
        "4885": {
          "fire_np_mae": 0.1581,
          "gbm_mae": 0.2107,
          "ridge_mae": 0.2033,
          "constant_mae": 0.2929,
          "raw_cell_cov90": 0.8358,
          "pooled_diag_cell_cov90": 0.9131,
          "group_cell_cov90": 0.9989,
          "task_simul_cov90": 0.95
        },
        "5985": {
          "fire_np_mae": 0.16,
          "gbm_mae": 0.2146,
          "ridge_mae": 0.2036,
          "constant_mae": 0.3463,
          "raw_cell_cov90": 0.8301,
          "pooled_diag_cell_cov90": 0.8892,
          "group_cell_cov90": 0.9966,
          "task_simul_cov90": 0.95
        }
      }
    },
    "8": {
      "n_tasks": 200,
      "n_points": 8000,
      "fire_np_mae": 0.1541,
      "fire_np_rmse": 0.1817,
      "constant_mae": 0.3004,
      "ridge_mae": 0.1869,
      "gbm_mae": 0.1934,
      "raw_width_90_mean": 0.557,
      "raw_width_90_median": 0.5437,
      "group_conformal_width_90_mean": 1.064,
      "group_conformal_width_90_median": 1.0385,
      "pooled_diag_width_90_mean": 0.622,
      "pooled_diag_width_90_median": 0.6071,
      "group_q80": 2.653,
      "group_q90": 3.1418,
      "group_q95": 3.583,
      "group_rank_90": 73,
      "task_simultaneous_cov80": 0.695,
      "task_simultaneous_cov80_ci95": [
        0.628,
        0.7546
      ],
      "task_simultaneous_cov90": 0.905,
      "task_simultaneous_cov90_ci95": [
        0.8564,
        0.9383
      ],
      "task_simultaneous_cov95": 0.975,
      "task_simultaneous_cov95_ci95": [
        0.9428,
        0.9893
      ],
      "group_cell_cov80": 0.9829,
      "group_cell_cov80_cluster_ci95": [
        0.9779,
        0.9879
      ],
      "group_cell_cov90": 0.996,
      "group_cell_cov90_cluster_ci95": [
        0.9939,
        0.9981
      ],
      "group_cell_cov95": 0.9992,
      "group_cell_cov95_cluster_ci95": [
        0.9986,
        0.9999
      ],
      "raw_cell_cov90": 0.8569,
      "raw_cell_cov90_cluster_ci95": [
        0.8356,
        0.8781
      ],
      "pooled_diag_non_independent": {
        "note": "Historical diagnostic ONLY; pooled query cells violate i.i.d. exchangeability under within-task correlation.",
        "q90": 1.8367,
        "cell_cov90": 0.9002,
        "pooled_wilson_ci95": [
          0.8935,
          0.9066
        ],
        "task_cluster_ci95": [
          0.883,
          0.9175
        ]
      },
      "by_seed": {
        "1585": {
          "fire_np_mae": 0.1636,
          "gbm_mae": 0.1889,
          "ridge_mae": 0.1849,
          "constant_mae": 0.3002,
          "raw_cell_cov90": 0.8394,
          "pooled_diag_cell_cov90": 0.8844,
          "group_cell_cov90": 0.9956,
          "task_simul_cov90": 0.9
        },
        "2685": {
          "fire_np_mae": 0.1441,
          "gbm_mae": 0.2042,
          "ridge_mae": 0.1962,
          "constant_mae": 0.2952,
          "raw_cell_cov90": 0.8788,
          "pooled_diag_cell_cov90": 0.9119,
          "group_cell_cov90": 0.9938,
          "task_simul_cov90": 0.85
        },
        "3785": {
          "fire_np_mae": 0.1615,
          "gbm_mae": 0.1998,
          "ridge_mae": 0.1919,
          "constant_mae": 0.2601,
          "raw_cell_cov90": 0.8387,
          "pooled_diag_cell_cov90": 0.8881,
          "group_cell_cov90": 0.9956,
          "task_simul_cov90": 0.9
        },
        "4885": {
          "fire_np_mae": 0.1561,
          "gbm_mae": 0.1942,
          "ridge_mae": 0.1865,
          "constant_mae": 0.2962,
          "raw_cell_cov90": 0.86,
          "pooled_diag_cell_cov90": 0.91,
          "group_cell_cov90": 0.9962,
          "task_simul_cov90": 0.925
        },
        "5985": {
          "fire_np_mae": 0.1453,
          "gbm_mae": 0.1797,
          "ridge_mae": 0.1748,
          "constant_mae": 0.3502,
          "raw_cell_cov90": 0.8675,
          "pooled_diag_cell_cov90": 0.9069,
          "group_cell_cov90": 0.9988,
          "task_simul_cov90": 0.95
        }
      }
    },
    "16": {
      "n_tasks": 200,
      "n_points": 6400,
      "fire_np_mae": 0.1635,
      "fire_np_rmse": 0.1899,
      "constant_mae": 0.293,
      "ridge_mae": 0.2146,
      "gbm_mae": 0.1691,
      "raw_width_90_mean": 0.5613,
      "raw_width_90_median": 0.5567,
      "group_conformal_width_90_mean": 1.0044,
      "group_conformal_width_90_median": 0.9961,
      "pooled_diag_width_90_mean": 0.6505,
      "pooled_diag_width_90_median": 0.6451,
      "group_q80": 2.6216,
      "group_q90": 2.9431,
      "group_q95": 3.2467,
      "group_rank_90": 73,
      "task_simultaneous_cov80": 0.745,
      "task_simultaneous_cov80_ci95": [
        0.6804,
        0.8004
      ],
      "task_simultaneous_cov90": 0.895,
      "task_simultaneous_cov90_ci95": [
        0.8448,
        0.9303
      ],
      "task_simultaneous_cov95": 0.945,
      "task_simultaneous_cov95_ci95": [
        0.9042,
        0.969
      ],
      "group_cell_cov80": 0.98,
      "group_cell_cov80_cluster_ci95": [
        0.9731,
        0.9869
      ],
      "group_cell_cov90": 0.9934,
      "group_cell_cov90_cluster_ci95": [
        0.9903,
        0.9966
      ],
      "group_cell_cov95": 0.9978,
      "group_cell_cov95_cluster_ci95": [
        0.9965,
        0.9992
      ],
      "raw_cell_cov90": 0.835,
      "raw_cell_cov90_cluster_ci95": [
        0.8104,
        0.8596
      ],
      "pooled_diag_non_independent": {
        "note": "Historical diagnostic ONLY; pooled query cells violate i.i.d. exchangeability under within-task correlation.",
        "q90": 1.906,
        "cell_cov90": 0.898,
        "pooled_wilson_ci95": [
          0.8903,
          0.9051
        ],
        "task_cluster_ci95": [
          0.8786,
          0.9174
        ]
      },
      "by_seed": {
        "1585": {
          "fire_np_mae": 0.1822,
          "gbm_mae": 0.1869,
          "ridge_mae": 0.2471,
          "constant_mae": 0.2859,
          "raw_cell_cov90": 0.7898,
          "pooled_diag_cell_cov90": 0.8617,
          "group_cell_cov90": 0.9875,
          "task_simul_cov90": 0.85
        },
        "2685": {
          "fire_np_mae": 0.1576,
          "gbm_mae": 0.1675,
          "ridge_mae": 0.2023,
          "constant_mae": 0.2897,
          "raw_cell_cov90": 0.8516,
          "pooled_diag_cell_cov90": 0.9,
          "group_cell_cov90": 0.9891,
          "task_simul_cov90": 0.825
        },
        "3785": {
          "fire_np_mae": 0.1629,
          "gbm_mae": 0.1631,
          "ridge_mae": 0.1963,
          "constant_mae": 0.2573,
          "raw_cell_cov90": 0.8266,
          "pooled_diag_cell_cov90": 0.8836,
          "group_cell_cov90": 0.993,
          "task_simul_cov90": 0.85
        },
        "4885": {
          "fire_np_mae": 0.1627,
          "gbm_mae": 0.1642,
          "ridge_mae": 0.2124,
          "constant_mae": 0.2906,
          "raw_cell_cov90": 0.8367,
          "pooled_diag_cell_cov90": 0.9156,
          "group_cell_cov90": 0.9977,
          "task_simul_cov90": 0.95
        },
        "5985": {
          "fire_np_mae": 0.1523,
          "gbm_mae": 0.1637,
          "ridge_mae": 0.2148,
          "constant_mae": 0.3413,
          "raw_cell_cov90": 0.8703,
          "pooled_diag_cell_cov90": 0.9289,
          "group_cell_cov90": 1.0,
          "task_simul_cov90": 1.0
        }
      }
    },
    "32": {
      "n_tasks": 200,
      "n_points": 3200,
      "fire_np_mae": 0.1089,
      "fire_np_rmse": 0.1313,
      "constant_mae": 0.2919,
      "ridge_mae": 0.1178,
      "gbm_mae": 0.1084,
      "raw_width_90_mean": 0.5309,
      "raw_width_90_median": 0.5215,
      "group_conformal_width_90_mean": 0.772,
      "group_conformal_width_90_median": 0.7582,
      "pooled_diag_width_90_mean": 0.4862,
      "pooled_diag_width_90_median": 0.4775,
      "group_q80": 2.144,
      "group_q90": 2.3918,
      "group_q95": 2.6009,
      "group_rank_90": 73,
      "task_simultaneous_cov80": 0.79,
      "task_simultaneous_cov80_ci95": [
        0.7284,
        0.8407
      ],
      "task_simultaneous_cov90": 0.9,
      "task_simultaneous_cov90_ci95": [
        0.8506,
        0.9343
      ],
      "task_simultaneous_cov95": 0.93,
      "task_simultaneous_cov95_ci95": [
        0.8859,
        0.9578
      ],
      "group_cell_cov80": 0.9822,
      "group_cell_cov80_cluster_ci95": [
        0.977,
        0.9874
      ],
      "group_cell_cov90": 0.9919,
      "group_cell_cov90_cluster_ci95": [
        0.9883,
        0.9955
      ],
      "group_cell_cov95": 0.9947,
      "group_cell_cov95_cluster_ci95": [
        0.9918,
        0.9975
      ],
      "raw_cell_cov90": 0.9344,
      "raw_cell_cov90_cluster_ci95": [
        0.923,
        0.9458
      ],
      "pooled_diag_non_independent": {
        "note": "Historical diagnostic ONLY; pooled query cells violate i.i.d. exchangeability under within-task correlation.",
        "q90": 1.5063,
        "cell_cov90": 0.9091,
        "pooled_wilson_ci95": [
          0.8986,
          0.9185
        ],
        "task_cluster_ci95": [
          0.8964,
          0.9218
        ]
      },
      "by_seed": {
        "1585": {
          "fire_np_mae": 0.1025,
          "gbm_mae": 0.1047,
          "ridge_mae": 0.1128,
          "constant_mae": 0.2833,
          "raw_cell_cov90": 0.9688,
          "pooled_diag_cell_cov90": 0.9406,
          "group_cell_cov90": 0.9938,
          "task_simul_cov90": 0.9
        },
        "2685": {
          "fire_np_mae": 0.0998,
          "gbm_mae": 0.1134,
          "ridge_mae": 0.1225,
          "constant_mae": 0.2942,
          "raw_cell_cov90": 0.9391,
          "pooled_diag_cell_cov90": 0.9234,
          "group_cell_cov90": 0.9891,
          "task_simul_cov90": 0.85
        },
        "3785": {
          "fire_np_mae": 0.1122,
          "gbm_mae": 0.108,
          "ridge_mae": 0.1094,
          "constant_mae": 0.2595,
          "raw_cell_cov90": 0.9156,
          "pooled_diag_cell_cov90": 0.8859,
          "group_cell_cov90": 0.9984,
          "task_simul_cov90": 0.975
        },
        "4885": {
          "fire_np_mae": 0.113,
          "gbm_mae": 0.106,
          "ridge_mae": 0.1222,
          "constant_mae": 0.2876,
          "raw_cell_cov90": 0.9266,
          "pooled_diag_cell_cov90": 0.9094,
          "group_cell_cov90": 0.9906,
          "task_simul_cov90": 0.9
        },
        "5985": {
          "fire_np_mae": 0.1171,
          "gbm_mae": 0.11,
          "ridge_mae": 0.1223,
          "constant_mae": 0.3348,
          "raw_cell_cov90": 0.9219,
          "pooled_diag_cell_cov90": 0.8859,
          "group_cell_cov90": 0.9875,
          "task_simul_cov90": 0.875
        }
      }
    }
  },
  "bias_robustness": {
    "x0.6": {
      "fire_np_mae": 0.1971,
      "ridge_mae": 0.1226,
      "gbm_mae": 0.1004,
      "constant_mae": 0.3404
    },
    "x1.5": {
      "fire_np_mae": 0.2028,
      "ridge_mae": 0.2474,
      "gbm_mae": 0.2205,
      "constant_mae": 0.7042
    }
  },
  "feature_shift_ood_k16": {
    "fire_np_mae": 0.2,
    "ridge_mae": 0.2168,
    "gbm_mae": 0.1685
  },
  "conformal_calibration": {
    "method": "group-level (task-exchangeable) split conformal: S_i = max_j |r_{i,j}| / sigma_{i,j}",
    "cal_tasks": 80,
    "cal_seed": 959,
    "rank_formula": "ceil((n_tasks + 1) * (1 - alpha))",
    "assumption_note": "Provides marginal finite-sample simultaneous coverage over exchangeable tasks ONLY; does NOT guarantee conditional coverage per regime or per individual task."
  },
  "verdict": "KEPT",
  "tag": "simulated-trained"
}
```
