from __future__ import annotations

from protein_discovery.selectfit.simulation import SimulationSpec, simulate_cell


def _by_method(rows):
    return {row["method"]: row for row in rows}


def test_naive_undercoverage_and_independent_confirmation_calibration() -> None:
    rows = simulate_cell(
        SimulationSpec(candidates=100, trials=20_000, signal="null", error="gaussian", chunk_size=500),
        seed=17,
    )
    methods = _by_method(rows)
    assert methods["pooled_naive"]["coverage"] < 0.93
    assert abs(methods["independent_confirmation"]["coverage"] - 0.95) < 0.01
    assert methods["bonferroni_simultaneous"]["coverage"] >= 0.945


def test_optional_stopping_confidence_sequence_retains_coverage() -> None:
    rows = simulate_cell(
        SimulationSpec(candidates=20, trials=20_000, signal="hierarchical", error="gaussian", chunk_size=500),
        seed=18,
    )
    cs = _by_method(rows)["normal_mixture_cs"]
    assert cs["coverage"] >= 0.945
    assert cs["mean_stop"] <= 12


def test_confirmation_shift_is_detectable_guarantee_failure() -> None:
    rows = simulate_cell(
        SimulationSpec(candidates=100, trials=10_000, signal="null", error="confirmation_shift", chunk_size=500),
        seed=19,
    )
    confirmation = _by_method(rows)["independent_confirmation"]
    assert confirmation["coverage"] < 0.90
    assert confirmation["false_claim_rate"] > 0.05
