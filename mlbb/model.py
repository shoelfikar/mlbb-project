"""Pick and ban models: rescore the baseline's candidates using the full draft state."""

from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from mlbb.features import DraftFeatures, History, Side, share_out, walk
from mlbb.heroes import LANES

MODEL = Path("data/model.joblib")

# Days until a game's weight halves: recent trends and long-term habits. Chosen on the validation data.
HALF_LIVES = (5, 60)
# The model only scores the baseline's top candidates; the rest keep the baseline probability.
PICK_CANDIDATES = 40
BAN_CANDIDATES = 60

# Draft states for evaluation: (bans per team, picks per team) already visible.
STAGES = {"draft kosong": (0, 0), "setelah semua ban": (5, 0), "3 pick per tim": (5, 3)}


def random_stage(rng):
    """Random draft state following the tournament format: 3 bans, 3 picks, 2 bans, 2 picks per team."""
    ahead = lambda low, high: tuple(np.clip(rng.integers(low, high + 1) + rng.integers(0, 2, 2), low, high))
    phase = rng.choice(["kosong", "ban1", "pick1", "ban2", "pick2", "tanpa pick"], p=[.15, .15, .3, .1, .2, .1])
    bans, picks = {
        "kosong": ((0, 0), (0, 0)),
        "ban1": (ahead(0, 3), (0, 0)),
        "pick1": ((3, 3), ahead(0, 3)),
        "ban2": (ahead(3, 5), (3, 3)),
        "pick2": ((5, 5), ahead(3, 5)),
        "tanpa pick": ((5, 5), (0, 0)),
    }[phase]
    return bans, picks


def draft_states(games, heroes, since, until, stages, seed=0, half_lives=HALF_LIVES):
    """Yield (game, stage, features, actual picks, actual bans not yet visible) for both teams.

    `stages` is the number of random states per game (training) or STAGES (evaluation).
    """
    rng = np.random.default_rng(seed)
    recent, old = (History(heroes, h) for h in half_lives)
    index, series = recent.index, {}
    for game in walk(games[games.date < until], recent, old):
        picks = {t: [index[game[f"t{t}_{lane}"]] for lane in LANES] for t in "12"}
        bans = {t: [index[h] for i in range(1, 6) if (h := game[f"t{t}_ban{i}"])] for t in "12"}
        before = series.setdefault((game["page"], game["match"]), {"1": [], "2": []})
        if game["date"] >= since:
            if isinstance(stages, int):
                drawn = [("acak", *random_stage(rng)) for _ in range(stages)]
            else:
                drawn = [(name, (b, b), (p, p)) for name, (b, p) in stages.items()]
            for name, seen_bans, seen_picks in drawn:
                sides = {}
                for n, t in enumerate("12"):
                    lanes = rng.permutation(len(LANES))[: seen_picks[n]]
                    sides[t] = Side(
                        game[f"team{t}"], game[f"coach{t}"], [game[f"t{t}_{lane}_player"] for lane in LANES],
                        (game["side1"] == "blue") == (t == "1"), {int(i): picks[t][i] for i in lanes},
                        bans[t][: seen_bans[n]], list(before[t]))
                for t, o in ("12", "21"):
                    draft = DraftFeatures(recent, old, game["date"], sides[t], sides[o])
                    yield game, name, draft, picks[t], bans[t][len(sides[t].bans):]
        for t in "12":
            before[t].append((picks[t], bans[t], str(game["winner"]) == t))


def top_candidates(base, count):
    return np.argsort(-base, axis=-1, kind="stable")[..., :count]


def build(states):
    """Candidate tables. Picks: one group per empty lane. Bans: one group per team."""
    pick = {k: [] for k in ("x", "candidates", "base", "y", "miss", "stage", "root", "game_no", "lane")}
    ban = {k: [] for k in ("x", "candidates", "base", "y", "left", "miss", "stage", "root", "game_no", "full")}
    for game, stage, draft, picks, bans in states:
        info = {"stage": stage, "root": game["root"], "game_no": len(draft.me.previous) + 1}
        if draft.open_lanes:
            x, base = draft.pick()
            for lane in draft.open_lanes:
                c = top_candidates(base[lane], PICK_CANDIDATES)
                row = {"x": x[lane, c], "candidates": c, "base": base[lane, c], "y": c == picks[lane],
                       "miss": base[lane, picks[lane]], "lane": lane, **info}
                for k, v in row.items():
                    pick[k].append(v)
        if bans and len(draft.me.bans) < 5:
            x, base = draft.ban()
            c = top_candidates(base, BAN_CANDIDATES)
            # Both teams can be recorded as banning the same hero; a used hero can no longer be guessed.
            real = [h for h in set(bans) if not draft.used[h]]
            row = {"x": x[c], "candidates": c, "base": base[c], "y": np.isin(c, real), "left": 5 - len(draft.me.bans),
                   "miss": sum(np.log(max(base[h], 1e-6)) for h in real if h not in c),
                   "full": len(bans) + len(draft.me.bans) == 5, **info}
            for k, v in row.items():
                ban[k].append(v)
    return tuple({k: np.array(v) for k, v in table.items()} for table in (pick, ban))


def fit(table, **params):
    x, y = table["x"], table["y"]
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, min_samples_leaf=200, l2_regularization=10, early_stopping=False, random_state=0, **params)
    return model.fit(x.reshape(-1, x.shape[-1]), y.ravel())


def fit_pick(table):
    return fit(table, max_iter=300, max_leaf_nodes=31)


def fit_ban(table):
    return fit(table, max_iter=300, max_leaf_nodes=15)


def score(model, x):
    return model.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(x.shape[:-1])


def pick_shares(raw, base):
    """Candidate probabilities within one lane; the mass outside the candidates stays with the baseline."""
    return raw / raw.sum(-1, keepdims=True) * base.sum(-1, keepdims=True)


def ban_shares(raw, base, left):
    out = np.empty(raw.shape)
    for n in np.unique(left):
        rows = left == n
        # The mass outside the candidates is tiny, so all bans are shared among the candidates.
        out[rows] = share_out(raw[rows], n)
    return out


def pick_scores(p, table):
    """Top-5 and log loss per group."""
    truth = np.where(table["y"].any(-1), (p * table["y"]).sum(-1), table["miss"])
    rank = np.where(table["y"].any(-1), (p > truth[:, None]).sum(-1), 99)
    return rank < 5, -np.log(np.maximum(truth, 1e-9))


def ban_scores(p, table):
    """Share of actual bans in the top 10 and log loss per team."""
    top = np.argsort(-p, axis=-1, kind="stable")[:, :10]
    caught = np.take_along_axis(table["y"], top, -1).sum(-1)
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return caught, -np.where(table["y"], np.log(q), np.log(1 - q)).sum(-1) - table["miss"]

