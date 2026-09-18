"""History pick/ban per meta, coach, tim, dan player, dengan bobot yang mengecil seiring waktu."""

from collections import defaultdict
from datetime import date

import numpy as np

from mlbb.heroes import LANES

EPOCH = date(2025, 1, 1)
META = ("meta", "")


class History:
    """Hitungan berbobot; bobot sebuah game menjadi separuh setiap `half_life` hari."""

    def __init__(self, heroes, half_life):
        self.heroes = list(heroes)
        self.index = {hero: i for i, hero in enumerate(self.heroes)}
        self.half_life = half_life
        size = len(self.heroes)
        self.picks = defaultdict(lambda: np.zeros((len(LANES), size)))
        self.wins = defaultdict(lambda: np.zeros((len(LANES), size)))
        self.bans = defaultdict(lambda: np.zeros(size))
        self.ban_games = defaultdict(float)

    def weight(self, day):
        # Bobot dibuat membesar untuk game baru, sehingga hitungan lama tidak perlu diubah tiap hari.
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
            banned = [self.index[game[f"t{t}_ban{i}"]] for i in range(1, 6) if game[f"t{t}_ban{i}"]]
            for key in (META, ("team", team), ("against", game[f"team{other}"])):
                self.bans[key][banned] += w
                self.ban_games[key] += w

    def pick_counts(self, day, team, coach, players):
        """Hitungan pick (level, lane, hero) dari yang paling umum: meta, coach, tim, player."""
        empty = np.zeros((len(LANES), len(self.heroes)))
        rows = [self.picks.get(key, empty) for key in (META, ("coach", coach), ("team", team))]
        rows.append(np.stack([self.picks.get(("player", p), empty)[i] for i, p in enumerate(players)]))
        return np.stack(rows) / self.weight(day)

    def ban_counts(self, day, team, opponent):
        """Hitungan ban (level, hero) dan jumlah gamenya: meta, oleh tim, terhadap lawan."""
        keys = (META, ("team", team), ("against", opponent))
        empty = np.zeros(len(self.heroes))
        w = self.weight(day)
        return (np.stack([self.bans.get(k, empty) for k in keys]) / w,
                np.array([self.ban_games.get(k, 0.0) for k in keys]) / w)


def walk(games, history):
    """Hasilkan tiap game sebelum ia (dan game lain di hari yang sama) masuk ke history."""
    for _, day in games.groupby("date", sort=True):
        rows = day.to_dict("records")
        yield from rows
        for row in rows:
            history.add(row)
