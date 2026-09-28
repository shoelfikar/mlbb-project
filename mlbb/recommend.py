"""Pick and ban recommendations: which heroes raise the win chance most, among those a player would realistically use.

Values are compared with the usual choice, so a hero that everyone already picks gains little.
"""

import numpy as np
import pandas as pd

from mlbb import model
from mlbb.analysis import HERO_SCALE, Matches, compare, forward, monthly_fits, sigmoid
from mlbb.heroes import LANES

# Heroes below this chance are not recommended. On the validation data this leaves about 5 options per role
# and still covers 85% of actual picks; the test result hardly depends on it.
REALISTIC = 0.05
# Around 50%, one unit of log-odds equals 25 percentage points.
POINTS = 25


def pick_gains(chances, weight):
    """Value of each hero minus the value of the usual choice in that lane; -inf if unrealistic."""
    realistic = chances >= REALISTIC
    p = chances * realistic
    usual = (p * weight).sum(-1, keepdims=True) / np.maximum(p.sum(-1, keepdims=True), 1e-9)
    return np.where(realistic, weight - usual, -np.inf)


def ban_gains(chances, weight):
    """How much value the opponent loses when a hero is gone and they move to their next choices.

    `chances` holds the opponent's pick probabilities (..., lane, hero), each lane summing to 1.
    """
    usual = (chances * weight).sum(-1, keepdims=True)
    return (chances * (weight - usual) / np.maximum(1 - chances, 1e-6)).sum(-2)


def recommend(mine, theirs, heroes, weight, count=5):
    """Top recommendations for one team from the pick chances {lane: {hero: p}} of both teams."""
    table = lambda picks: np.array([[p.get(hero, 0.0) for hero in heroes] for p in picks.values()])
    ranked = lambda gains: [(i, round(float(POINTS * gains[i]), 1)) for i in np.argsort(-gains, kind="stable")[:count]]
    out = {"picks": {}, "bans": []}
    for lane, p in mine.items():
        best = ranked(pick_gains(table({lane: p})[0], weight))
        out["picks"][lane] = [{"hero": heroes[i], "points": points, "p": round(p[heroes[i]], 4)} for i, points in best if points > 0]
    if theirs:
        best = ranked(ban_gains(table(theirs), weight))
        out["bans"] = [{"hero": heroes[i], "points": points} for i, points in best if points > 0]
    return out


# ---------- evaluation ----------

def lane_chances(games, heroes, fitted, since, until):
    """Pick chances (game, stage, team, lane, hero) for an empty draft and after all bans, and the game keys."""
    stages = {"draft kosong": (0, 0), "setelah semua ban": (5, 0)}
    x, candidates, base, keys = [], [], [], []
    for game, _, draft, _, _ in model.draft_states(games, heroes, since, until, stages):
        features, p = draft.pick()
        c = model.top_candidates(p, model.PICK_CANDIDATES)
        x.append(np.take_along_axis(features, c[..., None], 1))
        candidates.append(c)
        base.append(p)
        keys.append((game["page"], game["match"], game["game"]))
    candidates, p = np.array(candidates), np.array(base)
    shares = model.pick_shares(model.score(fitted, np.array(x)), np.take_along_axis(p, candidates, -1))
    np.put_along_axis(p, candidates, shares, -1)
    return keys[::4], p.reshape(-1, len(stages), 2, len(LANES), len(heroes))


def evaluate(games, heroes, fitted, since, until):
    """Does following the recommendations go with winning more than team strength predicts?

    `fitted` is a pick model trained before `since`; hero values come from earlier months only. Returns the
    comparison with team strength, and results grouped by who picked more of the top 3 recommendations.
    """
    m = Matches(games, heroes)
    row = {key: i for i, key in enumerate(zip(m.games.page, m.games.match, m.games.game))}
    keys, chances = lane_chances(m.games, heroes, fitted, since, until)
    rows = np.array([row[key] for key in keys])
    weight = np.zeros((len(m.won), len(heroes)))
    for month_rows, coef in monthly_fits(m, m.plain()):
        weight[month_rows] = coef[2:] * HERO_SCALE
    team = forward(m, m.plain()[:, :2])
    with np.errstate(divide="ignore"):
        odds = np.log(team / (1 - team))
    index = {hero: i for i, hero in enumerate(heroes)}
    banned = [m.games[[f"t{t}_ban{i}" for i in range(1, 6)]].map(index.get).to_numpy() for t in (1, 2)]

    pick, ban, followed = (np.zeros(len(m.won)) for _ in range(3))
    for n, i in enumerate(rows):
        for t, sign in ((0, 1), (1, -1)):
            gains = pick_gains(chances[n, 1, t], weight[i])
            chosen = gains[np.arange(len(LANES)), m.picks[t][i]]
            pick[i] += sign * chosen[np.isfinite(chosen)].sum()
            followed[i] += sign * (chosen >= np.sort(gains, axis=-1)[:, -3]).sum(where=np.isfinite(chosen))
            real = {int(h) for h in banned[t][i] if h is not None and h == h}
            ban[i] += sign * ban_gains(chances[n, 0, 1 - t], weight[i])[list(real)].sum()

    test = np.zeros(len(m.won), bool)
    test[rows] = True
    table = pd.DataFrame({name: compare(m, sigmoid(odds + score), team, test) for name, score in
                          {"tim + rekomendasi pick": pick, "tim + rekomendasi ban": ban}.items()}).T

    more = followed[rows]
    ahead = more != 0
    result = pd.DataFrame({
        "lebih banyak ikut": np.minimum(np.abs(more[ahead]), 3).astype(int),
        "perkiraan dari kekuatan tim": np.where(more > 0, team[rows], 1 - team[rows])[ahead],
        "menang": ((more > 0) == m.won[rows])[ahead]})
    groups = result.groupby("lebih banyak ikut").agg(["mean", "size"])
    groups = pd.DataFrame({"game": groups["menang", "size"], "perkiraan dari kekuatan tim": groups["perkiraan dari kekuatan tim", "mean"],
                           "menang": groups["menang", "mean"]}).round(3)
    return table, groups
