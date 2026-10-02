import numpy as np
import pandas as pd

from mlbb import model
from mlbb.heroes import LANES

HEROES = [f"H{i:02}" for i in range(50)]


def make_games():
    rng = np.random.default_rng(0)
    rows = []
    for n in range(60):
        heroes = rng.permutation(HEROES)
        row = {"date": f"2026-01-{n // 3 + 1:02}", "tournament": "x", "page": "P", "match": n // 3, "game": n % 3 + 1, "root": "R",
               "side1": "blue", "winner": n % 2 + 1, "minutes": 10 + n % 12, "team1": "a", "team2": "b", "coach1": "ca", "coach2": "cb"}
        for t in (1, 2):
            for i, lane in enumerate(LANES):
                row[f"t{t}_{lane}"], row[f"t{t}_{lane}_player"] = heroes[5 * t + i], f"p{t}{i}"
            for i in range(1, 6):
                row[f"t{t}_ban{i}"] = heroes[10 + 5 * t + i]
        rows.append(row)
    return pd.DataFrame(rows)


def test_random_stages_follow_the_draft_format():
    rng = np.random.default_rng(1)
    for _ in range(200):
        bans, picks = model.random_stage(rng)
        assert all(0 <= n <= 5 for n in (*bans, *picks))
        assert max(picks) == 0 or min(bans) >= 3


def test_a_game_does_not_leak_into_its_own_features():
    games = make_games()
    changed = games.copy()
    last = changed.index[-1]
    changed.loc[last, "winner"] = 3 - changed.loc[last, "winner"]
    for column in ("exp", "mid", "roam"):
        a, b = f"t1_{column}", f"t2_{column}"
        changed.loc[last, [a, b]] = changed.loc[last, [b, a]].to_numpy()
    empty = {"draft kosong": (0, 0)}
    day = games.date.iloc[-1]
    (before, _), (after, _) = (model.build(model.draft_states(g, HEROES, day, "9999", empty)) for g in (games, changed))
    assert np.array_equal(before["x"], after["x"])
    assert not np.array_equal(before["y"], after["y"])
