"""The current meta: which heroes have priority, and which ones would surprise an opponent."""

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from mlbb.heroes import LANES

# Days after which a game counts half; the same as for the ban phases.
HALF_LIFE = 10
# Heroes on the priority list before the user changes it.
PRIORITY = 8
# A hero in fewer than this share of recent games (picked or banned) is outside the meta.
OFF_META = 0.1
# Recent games a player needs with a hero, older ones counting less, before it is a safe surprise.
MASTERED = 2
HABIT_DECAY = 0.97
# A hero a team has not picked in this many of its games is one the opponent does not prepare for.
UNUSED_GAMES = 20
PAIR_DAYS = 60


class Meta:
    def __init__(self, games, heroes):
        index, size = {hero: i for i, hero in enumerate(heroes)}, len(heroes)
        age = (pd.Timestamp(games.date.max()) - pd.to_datetime(games.date)).dt.days.to_numpy()
        weight = 0.5 ** (age / HALF_LIFE)
        rates = np.zeros((2, size))
        self.pairs, drafts = np.zeros((size, size)), 0
        self.recent, self.habits = defaultdict(lambda: deque(maxlen=UNUSED_GAMES)), defaultdict(lambda: np.zeros(size))
        for game, days, w in sorted(zip(games.to_dict("records"), age, weight), key=lambda row: -row[1]):
            for t in (1, 2):
                picks = [index[game[f"t{t}_{lane}"]] for lane in LANES]
                rates[0, picks] += w
                rates[1, [index[hero] for i in range(1, 6) if (hero := game[f"t{t}_ban{i}"])]] += w
                self.recent[game[f"team{t}"]].append(picks)
                if days < PAIR_DAYS:
                    self.pairs[np.ix_(picks, picks)] += 1
                    drafts += 1
                for lane, hero in zip(LANES, picks):
                    if player := game[f"t{t}_{lane}_player"]:
                        self.habits[player] *= HABIT_DECAY
                        self.habits[player][hero] += 1
        self.pick, self.ban = rates / weight.sum()
        self.presence = self.pick + self.ban
        alone = self.pairs.diagonal() / max(drafts, 1)
        self.expected = np.outer(alone, alone) * drafts

    def priority(self, out=(), added=()):
        """The most picked and banned heroes, without `out` and with `added`."""
        top = [h for h in np.argsort(-self.presence, kind="stable") if h not in out][:PRIORITY]
        return top + [h for h in added if h not in top]

    def mastered(self, player):
        # `get` keeps a request from adding players to the shared dictionary.
        return self.habits.get(player, np.zeros(len(self.pick))) >= MASTERED

    def unused(self, team):
        return ~np.isin(np.arange(len(self.pick)), list(self.recent.get(team, ())))

    def rare(self, a, b):
        """Both heroes are popular, but teams pick them together less than half as often as that suggests."""
        return bool(self.expected[a, b] >= 4 and self.pairs[a, b] < self.expected[a, b] / 2)
