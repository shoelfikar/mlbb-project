"""Chance of winning a series, from the win chance per game, the current score, and the format."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from mlbb.analysis import Matches, compare, monthly_fits, reliability, sigmoid

FORMATS = (1, 3, 5, 7)
# Games in a series are not independent: the leading team wins the next game more often than its strength predicts.
# Log-odds per game of lead, chosen on the validation data.
CARRY = 0.3


def series_chance(now, later, won, lost, best_of, carry=CARRY):
    """Chance that the blue team wins the series, or None if the score has already decided it.

    `now` and `later` are its log-odds for the current game (with side and draft) and for the games after it.
    """
    need = best_of // 2 + 1
    if max(won, lost) >= need:
        return None

    def chance(a, b, odds):
        if a == need or b == need:
            return float(a == need)
        p = sigmoid(odds + carry * (a - b))
        return p * chance(a + 1, b, later) + (1 - p) * chance(a, b + 1, later)

    return float(chance(won, lost, now))


# ---------- evaluation ----------

def complete_series(games):
    """Row positions of each best of 3, 5, or 7 whose games are all known and that ended with a winner."""
    for rows in games.groupby(["page", "match"], sort=False).indices.values():
        series = games.iloc[rows]
        best_of, winner = str(series.bestof.iloc[0]), series.winner.iloc[-1]
        need = int(best_of) // 2 + 1 if best_of in ("3", "5", "7") else 0
        wins = (series.winner == winner).sum()
        if list(series.game) == list(range(1, len(series) + 1)) and wins == need and len(series) - wins < need:
            yield rows, int(best_of)


def evaluate(games, heroes, since, until):
    """Before each game: who wins the series, and does the score help beyond team strength?

    Returns the comparisons, how often the leading team wins the next game, and the calibration at 0-0 and later.
    Team strength comes from earlier months only.
    """
    m = Matches(games, heroes)
    plain, size = m.plain(), len(m.won)
    team, both, later = (np.full(size, np.nan) for _ in range(3))
    for rows, coef in monthly_fits(m, plain[:, :2]):
        team[rows], later[rows] = plain[rows][:, :2] @ coef, plain[rows][:, 0] * coef[0]
    for rows, coef in monthly_fits(m, plain):
        both[rows] = plain[rows] @ coef

    separate, linked = np.full(size, np.nan), np.full(size, np.nan)
    lead, won, started = np.zeros(size), np.zeros(size, bool), np.zeros(size, bool)
    for rows, best_of in complete_series(m.games):
        if not since <= m.games.date[rows[0]] < until:
            continue
        a = b = 0
        for i in rows:
            separate[i], linked[i] = (series_chance(team[i], later[i], a, b, best_of, carry) for carry in (0, CARRY))
            lead[i], won[i], started[i] = a - b, m.won[rows[-1]], a + b > 0
            a, b = a + m.won[i], b + (not m.won[i])

    known = ~np.isnan(linked)
    outcome = SimpleNamespace(games=m.games, won=won)
    table = pd.DataFrame({
        "pemenang seri, semua game": compare(outcome, linked, separate, known),
        "pemenang seri, skor tidak 0-0": compare(outcome, linked, separate, known & started),
        "pemenang game berikutnya": compare(m, sigmoid(both + CARRY * lead), sigmoid(both), known & started),
    }).T

    ahead = known & (lead != 0)
    leads = pd.DataFrame({"unggul": np.abs(lead[ahead]).astype(int),
                          "perkiraan": np.where(lead > 0, sigmoid(team), 1 - sigmoid(team))[ahead],
                          "menang": ((lead > 0) == m.won)[ahead]}).groupby("unggul")
    leads = leads.agg(game=("menang", "size"), perkiraan=("perkiraan", "mean"), menang=("menang", "mean")).round(3)
    return table, leads, *(reliability(won[rows], linked[rows]) for rows in (known & ~started, known & started))
