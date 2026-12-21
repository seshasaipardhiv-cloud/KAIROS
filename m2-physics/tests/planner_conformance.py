#!/usr/bin/env python3
"""Check planner CLI ArrivalFields output against the frozen contract."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))

from npz import read_npz


def run_planner(engine: Path, scenario: Path, output: Path) -> None:
    subprocess.run(
        [
            str(engine.resolve()),
            "run",
            "--scenario",
            str(scenario),
            "--out",
            str(output),
            "--members",
            "8",
            "--seed",
            "20261219",
            "--wind-speed-sigma",
            "0",
            "--wind-direction-sigma",
            "0",
            "--moisture-sigma",
            "0",
            "--ros-sigma",
            "0",
        ],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", type=Path, required=True)
    args = parser.parse_args()
    fixtures = sorted((ROOT / "fixtures").glob("*/Scenario.json"))
    if not fixtures:
        raise AssertionError("No tracked fixture scenarios found")
    output_root = ROOT / "rust" / "planner" / "target" / "conformance"
    output_root.mkdir(parents=True, exist_ok=True)
    expected_names = {
        "p20_min",
        "p50_min",
        "p80_min",
        "burn_prob",
        "path_betweenness",
    }
    for index, scenario in enumerate(fixtures):
        first_path = output_root / f"fixture-{index:02}-first.npz"
        second_path = output_root / f"fixture-{index:02}-second.npz"
        run_planner(args.planner, scenario, first_path)
        run_planner(args.planner, scenario, second_path)
        first = read_npz(first_path)
        second = read_npz(second_path)
        if first.keys() != expected_names or second.keys() != expected_names:
            raise AssertionError(f"{scenario.parent.name}: unexpected ArrivalFields keys")
        for name in sorted(expected_names):
            left = first[name]
            right = second[name]
            if left.shape != right.shape or left.dtype != "<f4" or left.data != right.data:
                raise AssertionError(f"{scenario.parent.name}: invalid or nondeterministic {name}")
        shape = first["p20_min"].shape
        if any(first[name].shape != shape for name in expected_names):
            raise AssertionError(f"{scenario.parent.name}: ArrivalFields shapes differ")
        p20 = first["p20_min"].values()
        p50 = first["p50_min"].values()
        p80 = first["p80_min"].values()
        burn_prob = first["burn_prob"].values()
        betweenness = first["path_betweenness"].values()
        for lower, middle, upper in zip(p20, p50, p80, strict=True):
            if not (lower <= middle <= upper):
                raise AssertionError(f"{scenario.parent.name}: arrival quantiles are unordered")
        if any(not 0.0 <= value <= 1.0 for value in burn_prob + betweenness):
            raise AssertionError(f"{scenario.parent.name}: probability/centrality outside [0,1]")
    print(f"Planner CLI conformance passed for {len(fixtures)} tracked fixtures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
