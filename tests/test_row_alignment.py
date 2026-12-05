import numpy as np

from protein_discovery.loading import load_view
from protein_discovery.oracle import Observation, Observations
from protein_discovery.policies import CandidateView, observation_indices


def test_feature_rows_follow_variant_ids(tmp_path):
    np.savez(
        tmp_path / "toy.npz",
        variant_ids=np.array(["A2V", "A1V"]),
        anchor=np.array([[2.0], [1.0]]),
        plm=np.array([[2.0, 20.0], [1.0, 10.0]]),
        cheap=np.array([[20.0], [10.0]]),
        prior_score=np.array([2.0, 1.0]),
        embedding=np.array([[2.0], [1.0]]),
        sites=np.array([2, 1]),
        seq_len=np.array([2]),
    )

    view = load_view(tmp_path, "toy", ("A1V", "A2V"))
    assert view.variant_ids == ("A1V", "A2V")
    assert np.array_equal(view.prior_score, [1.0, 2.0])
    assert np.array_equal(view.designs["anchor"][:, 0], [1.0, 2.0])
    assert np.array_equal(view.designs["cheap"][:, 0], [10.0, 20.0])


def test_training_indices_follow_observation_order():
    view = CandidateView(
        assay_id="toy",
        variant_ids=("A1V", "A2V", "A3V"),
        designs={"anchor": np.arange(3.0)[:, None]},
        prior_score=np.arange(3.0),
        embedding=np.arange(3.0)[:, None],
    )
    observations = Observations()
    observations.add(Observation(0, "A3V", 5.0, "init"))
    observations.add(Observation(1, "A1V", 7.0, "query"))

    assert np.array_equal(observation_indices(view, observations), [2, 0])
    assert np.array_equal(observations.y, [5.0, 7.0])
