"""Most picked heroes of a player or team. These are counts from matches, not predictions."""

import pandas as pd

from mlbb.heroes import LANES

RECENT_DAYS = 60


class PickStats:
    def __init__(self, games):
        """One row per pick."""
        self.picks = pd.concat([
            pd.DataFrame({"game": games.index, "date": games.date, "team": games[f"team{t}"], "lane": lane,
                          "player": games[f"t{t}_{lane}_player"], "hero": games[f"t{t}_{lane}"], "won": games.winner == t})
            for t in (1, 2) for lane in LANES], ignore_index=True)
        self.recent_from = str((pd.Timestamp(games.date.max()) - pd.Timedelta(days=RECENT_DAYS)).date())

    def top(self, *, team=None, player=None, lane=None, recent=True, n=10):
        """Top heroes of one team (optionally per role) or one player (across all their teams)."""
        rows = self.picks[self.picks.player == player] if player else self.picks[self.picks.team == team]
        if recent:
            rows = rows[rows.date >= self.recent_from]
        # Percentages are out of all games of the team or player, not the number of picks.
        total = int(rows.game.nunique())
        if lane:
            rows = rows[rows.lane == lane]
        heroes = rows.groupby("hero").agg(games=("game", "size"), wins=("won", "sum"), last=("date", "max"),
                                          lane=("lane", lambda lanes: lanes.mode()[0])).reset_index()
        heroes = heroes.sort_values(["games", "last", "hero"], ascending=[False, False, True])
        return {"games": total, "teams": list(rows.sort_values("date").team.iloc[::-1].unique()) if player else [],
                "heroes": [{**row, "games": int(row["games"]), "wins": int(row["wins"])}
                           for row in heroes.head(n).to_dict("records")]}
