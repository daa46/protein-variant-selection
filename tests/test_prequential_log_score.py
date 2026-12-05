import numpy as np

from protein_discovery.oracle import Observation, Observations
from protein_discovery.policies import CandidateView
from protein_discovery.probe_schedule import ProbeSchedule
from protein_discovery.probe_trust import (
    leave_one_probe_out_gaps,
    prequential_probe_gaps,
    shrunk_gap,
    trust_weight,
)


def _case(probe_score):
    n = 16
    x = np.linspace(-1, 1, n)
    view = CandidateView(
        assay_id="toy",
        variant_ids=tuple(f"A{i}V" for i in range(n)),
        designs={
            "anchor": x[:, None],
            "cheap": np.column_stack([np.sin(x), np.cos(x)]),
        },
        prior_score=x,
        embedding=x[:, None],
    )
    obs = Observations()
    for i in range(10):
        obs.add(Observation(0, view.variant_ids[i], 2 * x[i], "init"))
    obs.add(Observation(5, view.variant_ids[12], probe_score, "query"))
    return view, obs


def test_probe_is_scored_test_then_train_and_current_label_changes_only_realised_gap():
    schedule = ProbeSchedule((5, 10), name="toy")
    view1, obs1 = _case(0.4)
    view2, obs2 = _case(4.0)
    g1 = prequential_probe_gaps(view1, obs1, schedule)[0]
    g2 = prequential_probe_gaps(view2, obs2, schedule)[0]
    # Prediction histories are identical; only the subsequently revealed label differs.
    assert g1["variant_id"] == g2["variant_id"]
    assert g1["gap"] != g2["gap"]


def test_future_probe_label_cannot_change_an_earlier_prequential_score():
    schedule = ProbeSchedule((5, 10), name="toy")
    view, obs = _case(0.4)
    first = prequential_probe_gaps(view, obs, schedule)[0]
    obs.add(Observation(10, view.variant_ids[14], 1_000_000.0, "query"))
    with_future = prequential_probe_gaps(view, obs, schedule)[0]
    assert first == with_future


def test_exact_leave_one_probe_out_never_trains_on_held_probe():
    schedule = ProbeSchedule((5, 10), name="toy")
    view, obs = _case(0.4)
    first_prequential = prequential_probe_gaps(view, obs, schedule)[0]
    first_loo = leave_one_probe_out_gaps(view, obs, schedule)[0]
    # With one completed probe, both methods train on exactly the ten initials.
    assert first_prequential == first_loo

    obs.add(Observation(10, view.variant_ids[14], -0.7, "query"))
    prequential = prequential_probe_gaps(view, obs, schedule)
    probe_loo = leave_one_probe_out_gaps(view, obs, schedule)
    assert len(probe_loo) == 2
    # For the last probe there are no later observations, so exact LOPO and the
    # online test-then-train prediction again have identical training data.
    assert prequential[1] == probe_loo[1]


def test_gap_summary_and_weight_are_bounded():
    assert shrunk_gap([], shrinkage=4) == 0
    assert shrunk_gap([100.0], shrinkage=4, clip=5) == 1.0
    assert trust_weight(100, 1) == 1.0
    assert trust_weight(-100, 1) == 0.0
