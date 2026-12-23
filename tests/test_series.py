import numpy as np
import pytest
from test_analysis import games  # noqa: F401 (fixture)
from test_model import HEROES

from mlbb.series import FORMATS, evaluate, series_chance


def test_even_teams_without_carry():
    assert series_chance(0, 0, 0, 0, 3, 0) == 0.5
    assert series_chance(0, 0, 1, 0, 3, 0) == 0.75
    assert series_chance(0, 0, 0, 2, 5, 0) == 0.125
    assert series_chance(0, 0, 1, 0, 5) > series_chance(0, 0, 1, 0, 5, 0)  # the leading team keeps an edge in later games


@pytest.mark.parametrize("best_of", FORMATS)
def test_swapping_the_teams_mirrors_the_result(best_of):
    for a in range(best_of // 2 + 1):
        for b in range(best_of // 2 + 1):
            assert np.isclose(series_chance(0.4, -0.2, a, b, best_of) + series_chance(-0.4, 0.2, b, a, best_of), 1)


def test_last_game_and_decided_series():
    game = 1 / (1 + np.exp(-0.7))
    assert np.isclose(series_chance(0.7, 5, 0, 0, 1), game) and np.isclose(series_chance(0.7, 5, 2, 2, 5), game)
    assert series_chance(0.7, 0, 2, 0, 3) is None and series_chance(0.7, 0, 1, 3, 5) is None


def test_evaluation_ignores_later_results(games):  # noqa: F811
    # Every series ends 2-0; those without a format are left out.
    games = games.assign(page=games.date, bestof="3")
    games["match"], games["game"] = games.index // 2, games.index % 2 + 1
    games["winner"] = np.where(games.match % 3 == 0, 1, 2)
    games.loc[games.match % 3 == 2, "bestof"] = ""
    changed = games.copy()
    changed.loc[changed.date >= "2026-04-01", "winner"] = 1
    before, after = (evaluate(g, HEROES, "2026-03-01", "2026-04-01") for g in (games, changed))
    assert all(a.equals(b) for a, b in zip(before, after))
    series = games[(games.date >= "2026-03-01") & (games.date < "2026-04-01") & (games.bestof == "3")]
    assert before[0].game.iloc[0] == len(series) and before[1].game.sum() == len(series) / 2
