import numpy as np
import pandas as pd
import pytest
from test_model import HEROES, make_games

from mlbb.analysis import RUBRIC, Analyst, Matches, evaluate, forward, reliability
from mlbb.heroes import LANES


def make_info():
    kinds = [("tank", "crowd control|initiator", 0, 3), ("marksman", "push|damage", 5, 0),
             ("assassin", "burst|chase", 4, 0), ("mage", "poke", 0, 4), ("fighter", "", 0, 0)]
    # The last hero deliberately has no attribute page.
    return pd.DataFrame([{"hero": hero, "roles": kinds[i % 5][0], "specialties": kinds[i % 5][1],
                          "hp": str(2000 + i), "physical": kinds[i % 5][2], "magic": kinds[i % 5][3]}
                         for i, hero in enumerate(HEROES[:-1])])


def strong_hero_games():
    """Five months of random drafts; the team with H00 always wins, and team "a" usually wins."""
    rng = np.random.default_rng(0)
    games = pd.concat([make_games()] * 5, ignore_index=True)
    games["date"] = pd.date_range("2026-01-01", periods=len(games) // 2).repeat(2).strftime("%Y-%m-%d")
    for i in games.index:
        heroes = rng.permutation(HEROES)[:10]
        for t in (1, 2):
            for j, lane in enumerate(LANES):
                games.loc[i, f"t{t}_{lane}"] = heroes[5 * (t - 1) + j]
        side = np.flatnonzero(heroes == "H00")
        games.loc[i, "winner"] = (1 if side[0] < 5 else 2) if len(side) else 1 if rng.random() < 0.7 else 2
    return games


@pytest.fixture(scope="module")
def games():
    return strong_hero_games()


@pytest.fixture(scope="module")
def analyst(games):
    return Analyst(games, make_info(), HEROES)


def team(name, heroes, players=("p10", "p11", "p12", "p13", "")):
    return name, list(players), dict(zip(LANES, heroes))


def test_swapping_sides_mirrors_the_analysis(analyst):
    a, b = team("a", HEROES[:5]), team("b", HEROES[5:10])
    one, two = analyst.analyze(a, b), analyst.analyze(b, a)
    assert one["draft"] == pytest.approx(1 - two["draft"]) and one["synergy"] == pytest.approx(-two["synergy"])
    assert one["counter"] == pytest.approx(-two["counter"])
    assert all(one["phases"][k] == pytest.approx(1 - two["phases"][k]) for k in ("early", "mid", "late"))
    assert one["rubric"] == {k: v[::-1] for k, v in two["rubric"].items()} and one["verdict"] == two["verdict"]


def test_series_score_only_changes_the_win_chance(analyst):
    a, b = team("a", HEROES[:5]), team("b", HEROES[5:10])
    even, ahead, behind = (analyst.analyze(a, b, lead) for lead in (0, 1, -1))
    assert behind["win"] < even["win"] < ahead["win"] and even["score"] == 0
    assert ahead["win"] - ahead["score"] == pytest.approx(even["win"])
    odds = lambda result: np.log(result["win"] / (1 - result["win"]))
    assert odds(ahead) - odds(even) == pytest.approx(odds(even) - odds(behind))  # the same edge for either team
    assert all(ahead[key] == even[key] for key in ("team", "draft", "phases", "verdict", "key"))


def test_series_score_before_each_game():
    games = make_games().head(6).assign(winner=[1, 1, 2, 2, 2, 1])
    assert list(Matches(games, HEROES).lead) == [0, 1, 2, 0, -1, -2]
    assert list(Matches(games[::-1], HEROES).lead) == [-2, -1, 0, 2, 1, 0]


def test_strong_team_and_hero_are_found(analyst):
    neutral = analyst.analyze(team("a", HEROES[10:15]), team("b", HEROES[15:20]))
    result = analyst.analyze(team("a", HEROES[:5]), team("b", HEROES[5:10]))
    assert result["team"] > 0.5
    assert result["key"][0] | {"points": 0} == {"hero": "H00", "team": 0, "points": 0} and result["key"][0]["points"] > 0
    assert result["draft"] > neutral["draft"]


def test_partial_draft_and_unknown_team(analyst):
    result = analyst.analyze(team("baru", []), team("lain", ["H00"]))
    assert not result["complete"] and "rubric" not in result
    assert result["draft"] < 0.5


def test_rubric_never_changes_the_percentages(games, analyst):
    info = make_info().assign(roles="tank", specialties="push|burst", hp="9999")
    other = Analyst(games, info, HEROES)
    sides = team("a", HEROES[:5]), team("b", HEROES[45:])
    one, two = analyst.analyze(*sides), other.analyze(*sides)
    assert one["rubric"] != two["rubric"]
    assert all(one[key] == two[key] for key in ("win", "draft", "phases", "verdict"))


def test_rubric_details(analyst):
    # H00, H05, ... tank; H01, H06, ... marksman.
    result = analyst.analyze(team("a", ["H00", "H05", "H10", "H15", "H20"]), team("b", ["H01", "H06", "H11", "H16", "H21"]))
    levels = {aspect: [side["level"] for side in sides] for aspect, sides in result["rubric"].items()}
    assert set(levels) == set(RUBRIC)
    assert levels["teamfight"] == ["kuat", "lemah"] and levels["objective"] == ["lemah", "kuat"]
    assert result["magic"] == [5, 0]
    assert result["experience"][0][-1] is None and all(n >= 0 for n in result["experience"][0][:-1])


def test_forward_uses_only_earlier_months(games):
    cut = games.date.iloc[-1][:7]
    changed = games.copy()
    changed.loc[changed.date >= cut, "winner"] = 3 - changed.loc[changed.date >= cut, "winner"]
    before, after = (Matches(g, HEROES) for g in (games, changed))
    p, q = (forward(m, m.plain()[:, 1:]) for m in (before, after))
    assert np.allclose(p, q, equal_nan=True) and not np.isnan(p[-1])
    first = np.flatnonzero(before.month == cut)[:2]  # the rating only uses earlier days
    assert np.array_equal(before.gap[first], after.gap[first])


def test_evaluation_tables(games):
    table, won, both, draft = evaluate(games, make_info(), HEROES, "2026-04-01")
    assert table.loc["tim + draft", "terbukti"] and len(won) == len(both) == len(draft)
    assert reliability(won, both).game.sum() == len(won)
