import numpy as np
import pytest
from test_model import HEROES, make_games

from mlbb import model
from mlbb.heroes import LANES
from mlbb.predict import Predictor


@pytest.fixture(scope="module")
def predictor():
    games = make_games()
    pick, ban = model.build(model.draft_states(games, HEROES, "2026-01-05", "9999", 2))
    bundle = {"pick": model.fit(pick, max_iter=5), "ban": model.fit(ban, max_iter=5), "heroes": HEROES}
    return Predictor(bundle, games)


def test_empty_draft(predictor):
    a = predictor.side("a", "ca", [f"p1{i}" for i in range(5)], True)
    b = predictor.side("tim baru", "", [""] * 5, False)
    for me, foe in ((a, b), (b, a)):
        out = predictor.predict(me, foe, "2026-02-01")
        assert list(out["picks"]) == LANES
        for lane in LANES:
            assert np.isclose(sum(out["picks"][lane].values()), 1)
        assert np.isclose(sum(out["bans"].values()), 5)


def test_used_heroes_are_never_suggested(predictor):
    a = predictor.side("a", "ca", [f"p1{i}" for i in range(5)], True, {"exp": "H00", "mid": "H01"}, ["H02", "H03"],
                       [(["H00", "H04", "H05", "H06", "H07"], ["H08"], True)])
    b = predictor.side("b", "cb", [f"p2{i}" for i in range(5)], False, {"gold": "H09"}, ["H10", "H11", "H12"])
    out = predictor.predict(a, b, "2026-02-01")
    used = {"H00", "H01", "H02", "H03", "H09", "H10", "H11", "H12"}
    assert set(out["picks"]) == {"jungle", "gold", "roam"}
    for p in [*out["picks"].values(), out["bans"]]:
        assert not used & set(p)
    assert all(np.isclose(sum(p.values()), 1) for p in out["picks"].values())
    assert np.isclose(sum(out["bans"].values()), 3) and max(out["bans"].values()) <= 1
