"""Draft analysis: win chance, draft advantage, and a breakdown per aspect.

Percentages come only from match results. The rubric (hero roles and specialties) only gives the
labels "kuat/sedang/lemah" (strong/medium/weak) and never affects a percentage.
"""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from mlbb.heroes import LANES

# All numbers below were chosen on the validation data (March-July 2026).
ELO_K = 48
HALF_LIFE = 180  # days
# A small scale holds hero weights close to zero. At 0.1 the draft percentages are calibrated without a correction.
HERO_SCALE = 0.1
TIMING_SCALE = 0.05
PAIR_STRENGTH = 20
# Games in a series are not independent: the leading team wins the next game more often than its strength predicts.
CARRY = 0.3  # log-odds per game of lead
FORWARD_FROM = "2025-07"  # there is too little training data before this

EARLY, LATE = 13, 18  # minutes
# Thresholds for |draft value| / its uncertainty.
SLIGHT, CLEAR = 0.5, 1.0

# aspect -> {role, specialty, or "hp tinggi" (high hp): score}
RUBRIC = {
    "objective": {"push": 2, "damage": 1, "finisher": 1, "marksman": 1},
    "teamfight": {"crowd control": 2, "initiator": 2, "control": 1, "guard": 1, "support": 1},
    "pickoff": {"burst": 2, "chase": 2, "finisher": 1, "charge": 1, "assassin": 1},
    "frontline": {"tank": 2, "fighter": 1, "guard": 1, "regen": 1, "hp tinggi": 1},
}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ---------- data ----------

def rating_gaps(games):
    """Elo rating gap (team 1 - team 2) before the match day, and the final rating of each team."""
    ratings, gaps = defaultdict(float), np.zeros(len(games))
    team1, team2, won = games.team1.to_numpy(), games.team2.to_numpy(), (games.winner == 1).to_numpy()
    for rows in games.groupby("date", sort=True).indices.values():
        gaps[rows] = [ratings[team1[i]] - ratings[team2[i]] for i in rows]
        change = defaultdict(float)
        for i in rows:
            step = ELO_K * (won[i] - 1 / (1 + 10 ** (-gaps[i] / 400)))
            change[team1[i]] += step
            change[team2[i]] -= step
        for team, step in change.items():
            ratings[team] += step
    return gaps / 200, {team: rating / 200 for team, rating in ratings.items()}


class Matches:
    """All games as arrays; a positive sign always favors team 1."""

    def __init__(self, games, heroes):
        self.games = games = games.reset_index(drop=True)
        index = {hero: i for i, hero in enumerate(heroes)}
        self.won = (games.winner == 1).to_numpy()
        self.gap, self.ratings = rating_gaps(games)
        self.blue = np.where(games.side1 == "blue", 1.0, -1.0)
        self.picks = [games[[f"t{t}_{lane}" for lane in LANES]].map(index.get).to_numpy() for t in (1, 2)]
        self.hero = np.zeros((len(games), len(heroes)))
        for sign, picks in zip((1, -1), self.picks):
            np.put_along_axis(self.hero, picks, sign, axis=1)
        minutes = pd.to_numeric(games.minutes)
        self.minutes = minutes.fillna(minutes.median()).to_numpy()
        self.day = pd.to_datetime(games.date).to_numpy()
        self.month = games.date.str[:7].to_numpy()
        # Series score before each game: wins of team 1 minus wins of team 2.
        result = pd.Series(np.where(self.won, 1, -1))[games.game.argsort(kind="stable")]
        self.lead = (result.groupby([games.date, games.page, games.match]).cumsum() - result).sort_index().to_numpy()

    def plain(self):
        return np.column_stack([self.gap, self.blue, HERO_SCALE * self.hero])

    def timed(self, hero_timing=True):
        """Team, side, and hero effects that may change with game length."""
        z = late_scale(self.minutes)[:, None]
        columns = [self.plain(), self.gap[:, None] * z, self.blue[:, None] * z]
        return np.hstack(columns + [TIMING_SCALE * self.hero * z] * hero_timing)


def late_scale(minutes):
    return np.clip((np.asarray(minutes, float) - 15) / 4, -2, 3)


def fit(x, won, age):
    """Logistic regression without an intercept, so swapping the teams always mirrors the result."""
    weight = 0.5 ** (age / HALF_LIFE)
    coef = LogisticRegression(fit_intercept=False, max_iter=500).fit(x, won, sample_weight=weight).coef_[0]
    p = sigmoid(x @ coef)
    covariance = np.linalg.inv((x * (weight * p * (1 - p))[:, None]).T @ x + np.eye(x.shape[1]))
    return coef, covariance


def age_of(days, now):
    return (now - days) / np.timedelta64(1, "D")


def monthly_fits(matches, x):
    """Yield (games of a month, coefficients trained on the months before it)."""
    for month in np.unique(matches.month):
        train, test = matches.month < month, matches.month == month
        if month >= FORWARD_FROM and train.any() and matches.won[train].any() and not matches.won[train].all():
            coef, _ = fit(x[train], matches.won[train], age_of(matches.day[train], matches.day[test].min()))
            yield test, coef


def forward(matches, x, only=slice(None)):
    """Chance that team 1 wins; each month is predicted by a model trained on the months before it."""
    p = np.full(len(x), np.nan)
    for test, coef in monthly_fits(matches, x):
        p[test] = sigmoid(x[test][:, only] @ coef[only])
    return p


def pair_records(picks, residual, size):
    """Sum of (result - expected) and number of games for teammate pairs and opposing pairs."""
    known = ~np.isnan(residual)
    a, b, r = picks[0][known], picks[1][known], residual[known]
    total, count = np.zeros((2, size, size)), np.zeros((2, size, size))
    for i in range(5):
        for j in range(5):
            for kind, x, y, value in ((0, a, a, r), (0, b, b, -r), (1, a, b, r), (1, b, a, -r)):
                if kind == 1 or i != j:
                    np.add.at(total[kind], (x[:, i], y[:, j]), value)
                    np.add.at(count[kind], (x[:, i], y[:, j]), 1)
    return total / (count + PAIR_STRENGTH)


# ---------- rubric ----------

def rubric_scores(info, heroes):
    """(aspect, hero) rubric scores, and the share of magic damage per hero."""
    rows = {row["hero"]: row for row in info.to_dict("records")}
    high = pd.to_numeric(info.hp, errors="coerce").quantile(0.75)
    scores, magic = np.zeros((len(RUBRIC), len(heroes))), np.full(len(heroes), np.nan)
    for i, hero in enumerate(heroes):
        if hero not in rows:
            continue
        row = rows[hero]
        tags = {*str(row["roles"]).split("|"), *str(row["specialties"]).split("|")}
        if row["hp"] and float(row["hp"]) >= high:
            tags.add("hp tinggi")
        scores[:, i] = [sum(points for tag, points in table.items() if tag in tags) for table in RUBRIC.values()]
        if row["physical"] + row["magic"]:
            magic[i] = row["magic"] / (row["physical"] + row["magic"])
    return scores, magic


# ---------- analysis of one draft ----------

class Analyst:
    def __init__(self, games, info, heroes):
        matches = Matches(games, heroes)
        self.heroes, self.index = heroes, {hero: i for i, hero in enumerate(heroes)}
        self.ratings = matches.ratings
        age = age_of(matches.day, matches.day.max())
        plain = matches.plain()
        self.win, covariance = fit(plain, matches.won, age)
        self.hero_covariance = covariance[2:, 2:] * HERO_SCALE ** 2
        self.hero_weight = self.win[2:] * HERO_SCALE

        timed, _ = fit(matches.timed(), matches.won, age)
        size = len(heroes)
        base, change = timed[2:2 + size] * HERO_SCALE, timed[-size:] * TIMING_SCALE
        minutes = matches.minutes
        phases = {"early": minutes < EARLY, "mid": (minutes >= EARLY) & (minutes < LATE), "late": minutes >= LATE}
        self.phase_weight = {name: base + change * late_scale(np.median(minutes[rows]) if rows.any() else 15)
                             for name, rows in phases.items()}

        self.pairs = pair_records(matches.picks, matches.won - forward(matches, plain), size)
        a, b = matches.picks
        self.pair_spread = [np.std(scores) or 1.0 for scores in zip(*map(self._pair_scores, a, b))]
        self.played = Counter()
        for t in (1, 2):
            for lane in LANES:
                self.played.update(zip(games[f"t{t}_{lane}_player"], games[f"t{t}_{lane}"]))
        self.rubric, self.magic = rubric_scores(info, heroes)
        self.usual = np.sort(np.hstack([self.rubric[:, p].sum(-1) for p in matches.picks]), axis=1)

    def strength(self, blue, red):
        """Log-odds from team strength alone, without a side; used for games whose side is not known yet."""
        return self.win[0] * (self.ratings.get(blue, 0.0) - self.ratings.get(red, 0.0))

    def analyze(self, blue, red, lead=0):
        """`blue` and `red`: (team, players in lane order, {lane: hero}). Percentages are always for the blue team.

        `lead` is the series score: games won by blue minus games won by red. It only affects "win".
        """
        picks = [[self.index[side[2][lane]] for lane in LANES if lane in side[2]] for side in (blue, red)]
        sign = np.zeros(len(self.heroes))
        sign[picks[0]], sign[picks[1]] = 1, -1
        team = self.strength(blue[0], red[0]) + self.win[1]
        draft = float(sign @ self.hero_weight)
        out = {
            "win": float(sigmoid(team + draft + CARRY * lead)),
            "score": float(sigmoid(team + draft + CARRY * lead) - sigmoid(team + draft)),
            "team": float(sigmoid(team)),
            "draft": float(sigmoid(draft)),
            "complete": len(picks[0]) == len(picks[1]) == 5,
        }
        if not out["complete"]:
            return out

        certainty = abs(draft) / np.sqrt(sign @ self.hero_covariance @ sign)
        out["verdict"] = "seimbang" if certainty < SLIGHT else "sedikit" if certainty < CLEAR else "jelas"
        # Around 50%, one unit of weight equals 25 percentage points.
        effect = sorted(((float(25 * self.hero_weight[h]), t, self.heroes[h]) for t in (0, 1) for h in picks[t]),
                        key=lambda item: -abs(item[0]))
        out["key"] = [{"hero": hero, "team": t, "points": round(points, 1)} for points, t, hero in effect[:3]]
        out["phases"] = {name: float(sigmoid(sign @ weight)) for name, weight in self.phase_weight.items()}

        # In standard deviations across tournament drafts; positive means blue is better.
        out["synergy"], out["counter"] = (round(float(score / spread), 2) for score, spread in
                                          zip(self._pair_scores(*picks), self.pair_spread))
        out["experience"] = [
            [self.played[player, side[2][lane]] if player else None for player, lane in zip(side[1], LANES)]
            for side in (blue, red)]
        out["rubric"] = {aspect: [self._level(i, team) for team in picks] for i, aspect in enumerate(RUBRIC)}
        out["magic"] = [int(np.sum(self.magic[team] > 0.5)) for team in picks]
        return out

    def _pair_scores(self, a, b):
        together, versus = self.pairs
        return together[np.ix_(a, a)].sum() - together[np.ix_(b, b)].sum(), versus[np.ix_(a, b)].sum()

    def _level(self, aspect, team):
        """Rank of a score among all tournament drafts; ties count as half."""
        usual, score = self.usual[aspect], self.rubric[aspect, team].sum()
        rank = (np.searchsorted(usual, score) + np.searchsorted(usual, score, "right")) / 2 / len(usual)
        return {"rank": round(float(rank), 2), "level": "kuat" if rank >= 2 / 3 else "lemah" if rank <= 1 / 3 else "sedang"}


# ---------- evaluation ----------

def past_experience(matches):
    """Gap in player experience and win rate with their heroes, using earlier days only."""
    games, out = matches.games, np.zeros((len(matches.won), 2))
    lineups = [games[[f"t{t}_{lane}_player" for lane in LANES]].to_numpy() for t in (1, 2)]
    played, wins = Counter(), Counter()
    for rows in games.groupby("date", sort=True).indices.values():
        keys = [(i, t, key) for i in rows for t in (0, 1)
                for key in zip(lineups[t][i], matches.picks[t][i]) if key[0]]
        for i, t, key in keys:
            out[i] += (1 - 2 * t) * np.array([0.3 * np.log1p(played[key]),
                                              2 * ((wins[key] + 5) / (played[key] + 10) - 0.5)])
        for i, t, key in keys:
            played[key] += 1
            wins[key] += matches.won[i] == (t == 0)
    return out


def past_pairs(matches, residual):
    """Synergy and counter gap of each game, from pairs seen in earlier months."""
    out = np.zeros((len(matches.won), 2))
    a, b = matches.picks
    for month in np.unique(matches.month):
        past, rows = matches.month < month, matches.month == month
        together, versus = pair_records([p[past] for p in matches.picks], residual[past], matches.hero.shape[1])
        own = lambda p: together[p[rows][:, :, None], p[rows][:, None, :]].sum((1, 2)) / 2
        out[rows] = np.column_stack([own(a) - own(b), versus[a[rows][:, :, None], b[rows][:, None, :]].sum((1, 2))])
    return out


def compare(matches, p, base, rows):
    """Accuracy, log loss, and log loss difference from `base` with a 95% interval per series."""
    loss = lambda q: -np.log(np.where(matches.won, q, 1 - q))
    row = {"game": int(rows.sum()), "akurasi": ((p > 0.5) == matches.won)[rows].mean(), "log loss": loss(p)[rows].mean()}
    series = (matches.games.page + "#" + matches.games.match.astype(str))[rows]
    sums = pd.Series((loss(p) - loss(base))[rows]).groupby(series.to_numpy()).agg(["sum", "size"]).to_numpy()
    draws = np.random.default_rng(0).integers(0, len(sums), (2000, len(sums)))
    change = sums[draws, 0].sum(1) / sums[draws, 1].sum(1)
    low, high = np.quantile(change, [0.025, 0.975])
    return row | {"selisih": sums[:, 0].sum() / sums[:, 1].sum(), "dari": low, "sampai": high, "terbukti": high < 0}


def evaluate(games, info, heroes, since):
    """Each signal against its comparator on games since `since`, plus the probabilities for calibration."""
    m = Matches(games, heroes)
    test = (m.games.date >= since).to_numpy()
    coin, plain = np.full(len(m.won), 0.5), m.plain()
    team, both = forward(m, plain[:, :2]), forward(m, plain)
    draft = forward(m, plain, slice(2, None))
    with np.errstate(divide="ignore"):
        scored = sigmoid(np.log(both / (1 - both)) + CARRY * m.lead)
    pairs, scores = past_pairs(m, m.won - both), rubric_scores(info, heroes)[0]
    add = lambda extra: forward(m, np.column_stack([plain, extra]))
    control, timed = forward(m, m.timed(False)), forward(m, m.timed())
    cases = {
        "tim": (team, coin, test),
        "draft saja, tim dianggap setara": (draft, coin, test),
        "tim + draft": (both, team, test),
        "+ skor seri": (scored, both, test),
        "+ kenyamanan hero": (add(past_experience(m)), both, test),
        "+ sinergi": (add(pairs[:, :1]), both, test),
        "+ counter": (add(pairs[:, 1:]), both, test),
        "+ rubrik": (add(m.hero @ scores.T / 5), both, test),
        "hero menurut durasi, early": (timed, control, test & (m.minutes < EARLY)),
        "hero menurut durasi, mid": (timed, control, test & (m.minutes >= EARLY) & (m.minutes < LATE)),
        "hero menurut durasi, late": (timed, control, test & (m.minutes >= LATE)),
    }
    table = pd.DataFrame({name: compare(m, *case) for name, case in cases.items()}).T
    return table, m.won[test], scored[test], draft[test]


def reliability(won, p, edges=(0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1)):
    """How often the favored team wins, per percentage group."""
    favored = pd.DataFrame({"prediksi": np.maximum(p, 1 - p), "terjadi": (p > 0.5) == won})
    groups = favored.groupby(pd.cut(favored.prediksi, edges, include_lowest=True), observed=True)
    return groups.agg(game=("terjadi", "size"), prediksi=("prediksi", "mean"), terjadi=("terjadi", "mean")).round(3)
