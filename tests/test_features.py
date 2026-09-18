import numpy as np
import pandas as pd

from mlbb.features import LANES, History, walk

HEROES = [f"H{i}" for i in range(20)]


def game(day, winner=1, shift=0):
    row = {"date": day, "winner": winner, "team1": "a", "team2": "b", "coach1": "ca", "coach2": ""}
    for t in (1, 2):
        for i, lane in enumerate(LANES):
            row[f"t{t}_{lane}"] = HEROES[(5 * (t - 1) + i + shift) % 20]
            row[f"t{t}_{lane}_player"] = f"p{t}{i}"
        for i in range(1, 6):
            row[f"t{t}_ban{i}"] = HEROES[(10 + 5 * (t - 1) + i - 1 + shift) % 20]
    return row


def features_on(games, day):
    history = History(HEROES, 30)
    for row in walk(pd.DataFrame(games), history):
        if row["date"] == day:
            picks = history.pick_counts(day, "a", "ca", [f"p1{i}" for i in range(5)])
            return picks, *history.ban_counts(day, "a", "b")


def test_no_leak_from_same_day_or_future():
    past = [game("2026-01-01"), game("2026-01-05")]
    before = features_on([*past, game("2026-01-10"), game("2026-01-10"), game("2026-01-20")], "2026-01-10")
    after = features_on([*past, game("2026-01-10", 2, 3), game("2026-01-10", 2, 7), game("2026-01-20", 2, 9)],
                        "2026-01-10")
    for x, y in zip(before, after):
        assert np.array_equal(x, y)
    assert before[0].sum() > 0


def test_decay_and_levels():
    history = History(HEROES, 30)
    history.add(game("2026-01-01"))
    picks = history.pick_counts("2026-01-31", "a", "ca", ["p10", "tidak dikenal", "", "p13", "p14"])
    meta, coach, team, player = picks
    assert np.isclose(meta.sum(), 5)  # 10 pick, umur satu half-life
    assert np.isclose(coach[0, 0], 0.5) and np.isclose(team[0, 0], 0.5)
    assert np.isclose(player[0, 0], 0.5) and player[1].sum() == player[2].sum() == 0
    bans, games = history.ban_counts("2026-01-31", "a", "b")
    assert np.allclose(games, [1, 0.5, 0.5])
    assert np.allclose(bans[1, 10:15], 0.5) and np.array_equal(bans[1], bans[2])
    assert ("coach", "") not in history.picks
