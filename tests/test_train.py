import numpy as np

from mlbb.features import ban_probs, pick_probs, without
from mlbb.train import hits


def test_pick_probs_back_off_and_sum_to_one():
    counts = np.zeros((4, 5, 8))
    counts[0, :, 0] = 100  # meta: always hero 0
    counts[3, 0, 1] = 50  # EXP player: always hero 1
    p = pick_probs(counts, [0, 1, 2, 3], {1: 10, 2: 10, 3: 10})
    assert np.allclose(p.sum(-1), 1)
    assert p[0].argmax() == 1  # player history beats the meta
    assert np.allclose(p[1], pick_probs(counts, [0], {})[1])  # no history equals the meta


def test_unavailable_heroes_are_never_suggested():
    p = np.full((5, 8), 1 / 8)
    banned = np.arange(8) < 3
    q = without(p, banned)
    assert (q[:, banned] == 0).all() and np.allclose(q.sum(-1), 1)


def test_ban_probs_sum_to_five_and_stay_below_one():
    counts = np.zeros((3, 20))
    counts[:, :4] = 50
    p = ban_probs(counts, np.array([50.0, 50.0, 50.0]), [1, 2], {1: 10, 2: 10})
    assert np.isclose(p.sum(), 5, atol=1e-6) and p.max() <= 1


def test_ban_probs_when_signals_multiply_above_one():
    counts = np.full((3, 20), 5.0)
    counts[0] = 1  # rare in the meta, but the team and the opponent often see all of them banned
    p = ban_probs(counts, np.array([50.0, 10.0, 10.0]), [1, 2], {1: 1, 2: 1})
    assert np.isclose(p.sum(), 5) and np.allclose(p, 5 / 20)


def test_hits():
    p = np.array([[0.4, 0.3, 0.2, 0.1]])
    assert hits(p, np.array([1]), 2).all() and not hits(p, np.array([2]), 2).any()
