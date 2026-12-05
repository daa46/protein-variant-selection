import numpy as np
import pytest

from protein_discovery.data import AssayDataset, Mutation
from protein_discovery.policies import CandidateView
from protein_discovery.probe_schedule import ProbeSchedule
from protein_discovery.probe_trust import TwoModelTrustPolicy
from protein_discovery.replay import initial_indices, run_episode


@pytest.mark.parametrize("acquisition", ["greedy", "ei"])
def test_all_probes_consume_actions_and_no_variant_is_queried_twice(acquisition):
    n = 80
    ids = tuple(f"A{i + 1}V" for i in range(n))
    muts = tuple((Mutation("A", i + 1, "V"),) for i in range(n))
    scores = np.linspace(-1, 1, n)
    dataset = AssayDataset("toy", "TOY", "A" * n, ids, muts, scores)
    x = np.linspace(-1, 1, n)
    view = CandidateView(
        assay_id="toy",
        variant_ids=ids,
        designs={"anchor": x[:, None], "cheap": np.column_stack([x, x**2])},
        prior_score=x,
        embedding=x[:, None],
        sites=np.arange(1, n + 1),
    )
    schedule = ProbeSchedule.evenly_spaced(8)
    policy = TwoModelTrustPolicy(
        mode="probe", acquisition=acquisition, schedule=schedule, name="probe_trust"
    )
    init = initial_indices("toy", 0, n, 10)
    episode = run_episode(
        dataset, view, policy, seed=0, split="development", init_idx=init, n_queries=40
    )
    assert episode.failure is None
    assert len(episode.rows) == 40
    assert sum(bool(r["is_probe"]) for r in episode.rows) == 8
    assert len({r["variant_id"] for r in episode.rows}.union(episode.init_ids)) == 50
