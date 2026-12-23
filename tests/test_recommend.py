import numpy as np
from test_analysis import games  # noqa: F401 (fixture)
from test_model import HEROES

from mlbb import model
from mlbb.recommend import ban_gains, evaluate, pick_gains, recommend


def test_pick_gains_compare_with_the_usual_choice():
    gains = pick_gains(np.array([0.6, 0.37, 0.03]), np.array([0.1, 0.2, 9.0]))
    usual = (0.6 * 0.1 + 0.37 * 0.2) / 0.97
    assert np.allclose(gains[:2], [0.1 - usual, 0.2 - usual])
    assert gains[2] == -np.inf  # strong, but this player hardly ever uses it


def test_ban_gains_equal_the_value_lost_after_moving_to_the_next_choice():
    p, weight = np.array([[0.5, 0.3, 0.2]]), np.array([0.4, 0.0, -0.1])
    after = p[0].copy()
    after[0] = 0
    assert np.isclose(ban_gains(p, weight)[0], p[0] @ weight - after / after.sum() @ weight)
    assert ban_gains(p, weight)[2] < 0  # banning a weak hero helps the opponent


def test_recommendations_are_ranked_and_positive():
    mine = {"mid": {"A": 0.5, "B": 0.3, "C": 0.17, "D": 0.03}}
    theirs = {"exp": {"A": 0.1, "B": 0.1, "C": 0.1, "D": 0.7}}
    out = recommend(mine, theirs, list("ABCD"), np.array([0.0, 0.1, 0.2, 0.4]))
    assert [tip["hero"] for tip in out["picks"]["mid"]] == ["C", "B"]
    assert out["bans"][0]["hero"] == "D" and all(tip["points"] > 0 for tip in out["bans"])
    assert recommend({}, {}, list("ABCD"), np.zeros(4)) == {"picks": {}, "bans": []}


def test_evaluation_ignores_later_results(games):  # noqa: F811
    until = "2026-04-01"
    games = games.assign(page=games.date)  # the fixture repeats the same match numbers every month
    table, _ = model.build(model.draft_states(games, HEROES, "2026-01-05", "2026-03-01", 1))
    fitted = model.fit(table, max_iter=3)
    changed = games.copy()
    changed.loc[changed.date >= until, "winner"] = 1
    before, after = (evaluate(g, HEROES, fitted, "2026-03-01", until) for g in (games, changed))
    assert before[0].equals(after[0]) and before[1].equals(after[1])
    assert before[0].game.iloc[0] == ((games.date >= "2026-03-01") & (games.date < until)).sum()
