"""Pick/ban history per meta, coach, team, and player, with weights that shrink over time."""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from mlbb.heroes import LANES

EPOCH = date(2025, 1, 1)
META = ("meta", "")


class History:
    """Weighted counts; the weight of a game halves every `half_life` days."""

    def __init__(self, heroes, half_life):
        self.heroes = list(heroes)
        self.index = {hero: i for i, hero in enumerate(self.heroes)}
        self.half_life = half_life
        size = len(self.heroes)
        self.picks = defaultdict(lambda: np.zeros((len(LANES), size)))
        self.wins = defaultdict(lambda: np.zeros((len(LANES), size)))
        self.bans = defaultdict(lambda: np.zeros(size))
        self.ban_games = defaultdict(float)
        self.together = np.zeros((size, size))  # picked together on one team
        self.versus = np.zeros((size, size))  # picked against each other

    def weight(self, day):
        # Newer games get larger weights, so old counts do not need updating every day.
        return 2.0 ** ((date.fromisoformat(day) - EPOCH).days / self.half_life)

    def add(self, game):
        w = self.weight(game["date"])
        for t, other in (("1", "2"), ("2", "1")):
            team, won = game[f"team{t}"], str(game["winner"]) == t
            for lane_no, lane in enumerate(LANES):
                hero = self.index[game[f"t{t}_{lane}"]]
                for key in (META, ("coach", game[f"coach{t}"]), ("team", team),
                            ("player", game[f"t{t}_{lane}_player"])):
                    if key == META or key[1]:
                        self.picks[key][lane_no, hero] += w
                        self.wins[key][lane_no, hero] += w * won
            mine = [self.index[game[f"t{t}_{lane}"]] for lane in LANES]
            foes = [self.index[game[f"t{other}_{lane}"]] for lane in LANES]
            self.together[np.ix_(mine, mine)] += w
            self.versus[np.ix_(mine, foes)] += w
            banned = [self.index[game[f"t{t}_ban{i}"]] for i in range(1, 6) if game[f"t{t}_ban{i}"]]
            for key in (META, ("team", team), ("against", game[f"team{other}"])):
                self.bans[key][banned] += w
                self.ban_games[key] += w

    def pick_counts(self, day, team, coach, players):
        """Pick counts (level, lane, hero), most general level first: meta, coach, team, player."""
        empty = np.zeros((len(LANES), len(self.heroes)))
        rows = [self.picks.get(key, empty) for key in (META, ("coach", coach), ("team", team))]
        rows.append(np.stack([self.picks.get(("player", p), empty)[i] for i, p in enumerate(players)]))
        return np.stack(rows) / self.weight(day)

    def ban_counts(self, day, team, opponent):
        """Ban counts (level, hero) and their number of games: meta, by the team, against the opponent."""
        keys = (META, ("team", team), ("against", opponent))
        empty = np.zeros(len(self.heroes))
        w = self.weight(day)
        return (np.stack([self.bans.get(k, empty) for k in keys]) / w,
                np.array([self.ban_games.get(k, 0.0) for k in keys]) / w)


def walk(games, *histories):
    """Yield each game before it (and other games on the same day) enters the history."""
    for _, day in games.groupby("date", sort=True):
        rows = day.to_dict("records")
        yield from rows
        for row in rows:
            for history in histories:
                history.add(row)


def pick_probs(counts, levels, strengths):
    """Start from the meta, then let each more specific level shift it according to how much data it has."""
    size = counts.shape[-1]
    meta = counts[..., 0, :, :]
    p = (meta + 1 / size) / (meta.sum(-1, keepdims=True) + 1)
    for level in levels[1:]:
        c, k = counts[..., level, :, :], strengths[level]
        p = (c + k * p) / (c.sum(-1, keepdims=True) + k)
    return p


def without(p, unavailable):
    """Drop heroes that are no longer available, then normalize again per lane."""
    p = np.where(unavailable[..., None, :], 0, p)
    return p / p.sum(-1, keepdims=True)


def share_out(p, total):
    """Scale probabilities to sum to `total` without any of them exceeding 1."""
    full = np.zeros(p.shape, bool)
    for _ in range(5):  # heroes that reach probability 1 are held there, the rest is shared among the others
        rest = np.where(full, 0, p)
        scale = (total - full.sum(-1, keepdims=True)) / rest.sum(-1, keepdims=True)
        p = np.where(full, 1, np.minimum(rest * scale, 1))
        full = p >= 1
    return p


def ban_probs(counts, games, levels, strengths, total=5, unavailable=False):
    """Chance of each hero being banned by one team; sums to `total`."""
    size = counts.shape[-1]
    meta = (counts[..., 0, :] + 5 / size) / (games[..., 0, None] + 1)
    p = meta
    for level in levels:
        k = strengths[level]
        p = p * (counts[..., level, :] + k * meta) / (games[..., level, None] + k) / meta
    return share_out(np.where(unavailable, 0, p), total)


# ---------- model features ----------

@dataclass
class Side:
    """One team in a draft in progress; heroes are written as indices."""

    team: str
    coach: str
    players: list  # per lane
    blue: bool
    picks: dict = field(default_factory=dict)  # lane number -> hero
    bans: list = field(default_factory=list)
    previous: list = field(default_factory=list)  # earlier games in this series: (picks, bans, won)


PICK_FEATURES = [
    "p_gabungan", "p_meta", "p_meta_lama", "p_coach", "p_tim", "p_tim_lama", "p_player", "p_player_lama",
    "p_lawan", "porsi_lane", "ban_rate", "winrate", "winrate_tim", "winrate_player", "sinergi", "counter",
    "seri_dipick", "seri_dipick_menang", "seri_terakhir", "seri_dipick_lawan", "seri_diban", "seri_diban_lawan",
    "seri_game", "blue", "jumlah_pick", "jumlah_pick_lawan", "jumlah_ban", "lane", "game_player",
]
BAN_FEATURES = [
    "p_ban", "ban_meta", "ban_meta_lama", "ban_tim", "ban_tim_lama", "ban_lawan", "ban_lawan_lama",
    "pick_lawan", "pick_sendiri", "pick_meta", "winrate", "sinergi_lawan", "counter_sendiri",
    "seri_diban", "seri_diban_lawan", "seri_dipick", "seri_dipick_lawan", "seri_dipick_lawan_menang",
    "seri_game", "blue", "jumlah_ban", "jumlah_ban_lawan", "jumlah_pick", "jumlah_pick_lawan",
]
# From the baseline evaluation on the validation data.
PICK_STRENGTHS = {1: 300, 2: 300, 3: 10}
BAN_STRENGTHS = {1: 30, 2: 10}
PAIR_STRENGTH = 10
WIN_STRENGTH = 10


def pair_lift(pairs, picked, rate, partners):
    """Log of how much more often each hero appears with/against `partners` than usual."""
    if not partners:
        return np.zeros(len(rate))
    joint = pairs[:, partners] + PAIR_STRENGTH * rate[:, None]
    return np.log(joint / ((picked[partners] + PAIR_STRENGTH) * rate[:, None])).sum(1)


def win_rate(wins, picks):
    return (wins + WIN_STRENGTH / 2) / (picks + WIN_STRENGTH)


def series_counts(previous, size):
    """(picked, picked and won, picked in the last game, banned) per hero in this series."""
    out = np.zeros((4, size))
    for n, (picks, bans, won) in enumerate(previous, 1):
        out[0, picks] += 1
        out[1, picks] += won
        out[2, picks] += n == len(previous)
        out[3, bans] += 1
    return out


class DraftFeatures:
    """Features from one team's point of view, used identically in training and live."""

    def __init__(self, recent, old, day, me, foe):
        self.me, self.foe = me, foe
        self.size = len(recent.heroes)
        self.used = np.zeros(self.size, bool)
        self.used[[*me.picks.values(), *foe.picks.values(), *me.bans, *foe.bans]] = True
        self.open_lanes = [i for i in range(len(LANES)) if i not in me.picks]
        self.recent, self.old, self.day = recent, old, day

        self.counts = {(side, age): h.pick_counts(day, s.team, s.coach, s.players)
                       for side, s in (("me", me), ("foe", foe)) for age, h in (("recent", recent), ("old", old))}
        self.p = {k: pick_probs(c, [0, 1, 2, 3], PICK_STRENGTHS) for k, c in self.counts.items()}
        w = old.weight(day)
        self.picked = old.picks[META].sum(0) / w
        self.rate = (self.picked + 0.1) / (self.picked.sum() / len(LANES) + 1)
        self.winrate = win_rate(old.wins[META].sum(0) / w, self.picked)
        self.pairs = old.together / w, old.versus / w
        self.series = series_counts(me.previous, self.size), series_counts(foe.previous, self.size)

    def lift(self, kind, side):
        return pair_lift(self.pairs[kind], self.picked, self.rate, list(side.picks.values()))

    def pick(self):
        """(lane, hero, features) and the blended probabilities, with used heroes already removed."""
        me, foe = self.me, self.foe
        recent, old = self.counts["me", "recent"], self.counts["me", "old"]
        base = without(self.p["me", "recent"], self.used)
        level = lambda counts, *levels: np.log(pick_probs(counts, [0, *levels], PICK_STRENGTHS))
        w = self.old.weight(self.day)
        lane_total = old[0] / np.maximum(old[0].sum(0), 1e-9)
        bans, games = self.recent.ban_counts(self.day, me.team, foe.team)
        empty = np.zeros((len(LANES), self.size))
        team_wins = self.old.wins.get(("team", me.team), empty) / w
        player_wins = np.stack([self.old.wins.get(("player", p), empty)[i] for i, p in enumerate(me.players)]) / w
        mine, theirs = self.series
        columns = [
            np.log(np.maximum(base, 1e-9)), level(recent), level(old), level(recent, 1), level(recent, 2),
            level(old, 2), level(recent, 3), level(old, 3), np.log(self.p["foe", "old"]), lane_total,
            bans[0] / (games[0] + 1), self.winrate, win_rate(team_wins, old[2]), win_rate(player_wins, old[3]),
            self.lift(0, me), self.lift(1, foe), mine[0], mine[1], mine[2], theirs[0], mine[3], theirs[3],
            len(me.previous), me.blue, len(me.picks), len(foe.picks), len(me.bans) + len(foe.bans),
            np.arange(len(LANES))[:, None], np.log1p(old[3].sum(-1, keepdims=True)),
        ]
        shape = (len(LANES), self.size)
        return np.stack([np.broadcast_to(c, shape) for c in columns], -1).astype(np.float32), base

    def ban(self):
        """(hero, features) and the blended ban probabilities, with used heroes already removed."""
        me, foe = self.me, self.foe
        (new, new_games), (old, old_games) = (h.ban_counts(self.day, me.team, foe.team)
                                              for h in (self.recent, self.old))
        left = max(5 - len(me.bans), 0)
        base = ban_probs(new, new_games, [1, 2], BAN_STRENGTHS, left, self.used)
        rate = lambda c, g, level: np.log((c[level] + BAN_STRENGTHS.get(level, 1) * (c[0] + 0.05) / (g[0] + 1))
                                          / (g[level] + BAN_STRENGTHS.get(level, 1)))
        foe_open = [i for i in range(len(LANES)) if i not in foe.picks]
        mine, theirs = self.series
        columns = [
            np.log(np.maximum(base, 1e-9)), rate(new, new_games, 0), rate(old, old_games, 0),
            rate(new, new_games, 1), rate(old, old_games, 1), rate(new, new_games, 2), rate(old, old_games, 2),
            self.p["foe", "recent"][foe_open].sum(0), self.p["me", "recent"][self.open_lanes].sum(0),
            self.rate, self.winrate, self.lift(0, foe), self.lift(1, me),
            mine[3], theirs[3], mine[0], theirs[0], theirs[1],
            len(me.previous), me.blue, len(me.bans), len(foe.bans), len(me.picks), len(foe.picks),
        ]
        return np.stack([np.broadcast_to(c, self.size) for c in columns], -1).astype(np.float32), base
