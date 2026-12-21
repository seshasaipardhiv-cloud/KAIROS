from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from corpus_factory import build_corpus, load_real_events


def test_corpus_determinism_and_disjoint_splits(tmp_path: Path) -> None:
    d1 = tmp_path / "c1"
    d2 = tmp_path / "c2"
    m1 = build_corpus(d1, n_train=8, n_val=4, n_test=4, rows=16, cols=16, t_steps=6)
    m2 = build_corpus(d2, n_train=8, n_val=4, n_test=4, rows=16, cols=16, t_steps=6)

    assert m1["splits"]["train"]["sha256"] == m2["splits"]["train"]["sha256"]
    assert m1["splits"]["val"]["sha256"] == m2["splits"]["val"]["sha256"]
    assert m1["splits"]["test"]["sha256"] == m2["splits"]["test"]["sha256"]

    tr = np.load(d1 / "simulated" / "train.npz")
    va = np.load(d1 / "simulated" / "val.npz")
    te = np.load(d1 / "simulated" / "test.npz")
    assert set(tr["seeds"].tolist()).isdisjoint(va["seeds"].tolist())
    assert set(tr["seeds"].tolist()).isdisjoint(te["seeds"].tolist())
    assert set(va["seeds"].tolist()).isdisjoint(te["seeds"].tolist())
    assert load_real_events(d1 / "real") == []
