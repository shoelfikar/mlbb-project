"""How top teams draft right now, learned from Indonesia, the Philippines, and the world events.

Liquipedia does not record the pick order, but the sides give it away: a hero that mostly ends up on blue is a first
pick, and what red owns when blue has a hero is what teams trade for it.
"""

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from mlbb.heroes import LANES

LEAGUES = {"id": "MPL Indonesia", "ph": "MPL Philippines"}
WORLD = "World Championship|Mid Season Cup"
# Days after which a game counts half, and how many games the usual habit of a side weighs against one trade.
HALF_LIFE = 21
PRIOR = 6
# Raw records in the explanations use every tournament of this many days.
RECORD_DAYS = 120

# A hero in fewer than this share of recent games (picked or banned) is outside the meta.
OFF_META = 0.1
# Recent games a player needs with a hero, older ones counting less, before it is a safe surprise.
MASTERED = 2
HABIT_DECAY = 0.97
# A hero a team has not picked in this many of its games is one the opponent does not prepare for.
UNUSED_GAMES = 20


def regions(games):
    """{region: rows}: the league and all other games of its teams; "semua" adds the world events.

    A region without games is left out, and "semua" falls back to every game.
    """
    out = {}
    for region, league in LEAGUES.items():
        own = games.tournament.str.startswith(league) & ~games.tournament.str.contains("Qualifier|Relegation")
        recent = games[own & (games.date >= str((pd.Timestamp(games.date.max()) - pd.Timedelta(days=240)).date()))]
        teams = {*recent.team1, *recent.team2}
        out[region] = (own | games.team1.isin(teams) | games.team2.isin(teams)).to_numpy()
    every = out["id"] | out["ph"] | games.tournament.str.contains(WORLD).to_numpy()
    return {"semua": every if every.any() else ~every} | {region: rows for region, rows in out.items() if rows.any()}


class Drafts:
    """Games as (game, hero) arrays, blue first."""

    def __init__(self, games, heroes):
        index, size = {hero: i for i, hero in enumerate(heroes)}, len(heroes)
        code = lambda columns: games[columns].map(lambda hero: index.get(hero, -1)).to_numpy()
        self.day = pd.to_datetime(games.date).to_numpy()
        blue = (games.side1 == "blue").to_numpy()
        picks = np.stack([code([f"t{t}_{lane}" for lane in LANES]) for t in (1, 2)])
        self.picks = np.where(blue[None, :, None], picks, picks[::-1])  # (side, game, lane)
        rows = np.arange(len(games))[:, None]
        self.own = np.zeros((2, len(games), size))
        for side in (0, 1):
            self.own[side, rows, self.picks[side]] = 1
        bans = code([f"t{t}_ban{i}" for t in (1, 2) for i in range(1, 6)])
        self.banned = np.zeros((len(games), size + 1))
        self.banned[rows, bans] = 1  # an empty ban lands in the extra last column
        self.banned = self.banned[:, :size]
        self.blue_won = ((games.winner == 1).to_numpy() == blue).astype(float)


class Reference:
    """Habits of a group of games; `rows` selects them and must only hold games before the draft."""

    def __init__(self, drafts, rows):
        rows = np.flatnonzero(rows)
        age = (drafts.day[rows].max() - drafts.day[rows]) / np.timedelta64(1, "D")
        weight = 0.5 ** (age / HALF_LIFE)
        own, banned = drafts.own[:, rows], drafts.banned[rows]
        total, still = weight.sum(), weight @ (1 - banned)
        self.games = len(rows)
        self.ban = weight @ banned / total
        self.side = np.stack([weight @ own[side] for side in (0, 1)])  # how much of each hero blue and red had
        self.pick = self.side.sum(0) / total
        self.presence = self.pick + self.ban
        self.usage = (self.side + 0.05) / (still + 2)  # chance that a side has the hero while it is open
        # reply[side][x, y]: chance that `side` has y, still open, when the opponent has x.
        self.reply, self.lift = [], []
        for side in (0, 1):
            foe = own[1 - side] * weight[:, None]
            can = foe.T @ ((1 - banned) * (1 - own[1 - side]))
            both = foe.T @ own[side]
            # The usual chance leaves out games where the opponent has the hero, like `can` does.
            usual = (self.side[side] + 0.05) / (still - self.side[1 - side] + 2)
            self.reply.append((both + PRIOR * usual) / (can + PRIOR))
            self.lift.append(self.reply[side] / usual)
        mates = sum((own[side] * weight[:, None]).T @ own[side] for side in (0, 1))
        expected = np.outer(self.side.sum(0), self.side.sum(0)) / (2 * total)
        self.mates = (mates + PRIOR) / (expected + PRIOR)  # above 1: picked together more than usual
        lanes = np.zeros((len(LANES), own.shape[2]))
        for side in (0, 1):
            for lane in range(len(LANES)):
                np.add.at(lanes[lane], drafts.picks[side, rows, lane], weight)
        self.lanes = lanes / np.maximum(lanes.sum(0), 1e-9)

    def wanted(self, side, foe=(), mine=()):
        """How likely `side` is to have each hero, while it is open, given the heroes both teams already have."""
        p = (self.usage[side] if not len(foe) else self.reply[side][foe[0]]).copy()
        for x in foe[1:]:
            p *= self.lift[side][x]
        for x in mine:
            p *= self.mates[x]
        return np.minimum(p, 0.98)


class Records:
    """Raw wins and games of the last RECORD_DAYS days in every tournament, only used to explain advice."""

    def __init__(self, drafts):
        rows = drafts.day >= drafts.day.max() - np.timedelta64(RECORD_DAYS, "D")
        own, won = drafts.own[:, rows], np.stack([drafts.blue_won[rows], 1 - drafts.blue_won[rows]])
        count = lambda other: np.stack([sum((own[s] * w[s][:, None]).T @ own[other(s)] for s in (0, 1))
                                        for w in (won, np.ones_like(won))]).astype(int)
        self.together, self.versus = count(lambda s: s), count(lambda s: 1 - s)  # (wins or games, hero, other hero)


def replies(drafts, rows):
    """(side, had or could, x, y): games where `side` had y, or could have had it, while the opponent had x."""
    rows = rows & (drafts.day >= drafts.day.max() - np.timedelta64(RECORD_DAYS, "D"))
    own, still = drafts.own[:, rows], 1 - drafts.banned[rows]
    return np.stack([[own[1 - s].T @ own[s], own[1 - s].T @ (still * (1 - own[1 - s]))] for s in (0, 1)]).astype(int)


class Habits:
    """What a player plays and what a team picked lately."""

    def __init__(self, games, heroes):
        index, self.size = {hero: i for i, hero in enumerate(heroes)}, len(heroes)
        self.recent, self.played = defaultdict(lambda: deque(maxlen=UNUSED_GAMES)), defaultdict(lambda: np.zeros(self.size))
        for game in games.sort_values("date", kind="stable").to_dict("records"):
            for t in (1, 2):
                picks = [index[game[f"t{t}_{lane}"]] for lane in LANES]
                self.recent[game[f"team{t}"]].append(picks)
                for lane, hero in zip(LANES, picks):
                    if player := game[f"t{t}_{lane}_player"]:
                        self.played[player] *= HABIT_DECAY
                        self.played[player][hero] += 1

    def mastered(self, player):
        # `get` keeps a request from adding players to the shared dictionary.
        return self.played.get(player, np.zeros(self.size)) >= MASTERED

    def unused(self, team):
        return ~np.isin(np.arange(self.size), list(self.recent.get(team, ())))
