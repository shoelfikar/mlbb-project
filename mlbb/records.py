"""Saved predictions, matched with the real results once Liquipedia has them.

The file is kept outside `data/` because, unlike everything in there, it cannot be rebuilt.
"""

import json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from mlbb.analysis import reliability
from mlbb.heroes import LANES

RECORDS = Path("records/predictions.jsonl")
# A prediction can be saved a few days ahead. The same teams often meet again within a week, so the first match wins.
DAYS_AHEAD = 7


def save(path, stage, draft, until, win, teams=None):
    """Append one prediction. `win` is for the blue team; `until` is the last game date the model has seen."""
    record = {"saved": datetime.now().astimezone().isoformat(timespec="seconds"), "stage": stage, "until": until,
              "draft": draft, "win": win, "teams": teams}
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line] if path.exists() else []


def series_by_pair(games):
    """{both teams: [{game number: game}]}, one entry per series."""
    series = defaultdict(dict)
    for game in games.to_dict("records"):
        series[game["page"], game["match"]][game["game"]] = game
    pairs = defaultdict(list)
    for played in series.values():
        game = next(iter(played.values()))
        pairs[frozenset((game["team1"], game["team2"]))].append(played)
    return pairs


def number_of(game, team):
    return 1 if game["team1"] == team else 2


def find(record, pairs, last_day):
    """(status, note, game) for one record; the game is only given when it is safe to score."""
    draft, day = record["draft"], date.fromisoformat(record["saved"][:10])
    names, number = [side["team"] for side in draft["teams"]], len(draft["previous"]) + 1
    known = {i: game["picks"] for i, game in enumerate(draft["previous"], 1)}
    if record["stage"] == "full":
        known[number] = [list(side["picks"].values()) for side in draft["teams"]]

    def same_heroes(played):
        return all({game[f"t{number_of(game, team)}_{lane}"] for lane in LANES} == set(picks)
                   for i, sides in known.items() if (game := played.get(i)) for team, picks in zip(names, sides))

    first, last = str(day - timedelta(days=1)), str(day + timedelta(days=DAYS_AHEAD))
    found = [played for played in pairs.get(frozenset(names), []) if number in played and first <= played[number]["date"] <= last]
    if not found:
        return ("waiting", "Hasilnya belum ada di data", None) if last_day <= last else \
            ("missing", "Tidak ada match yang cocok di Liquipedia", None)

    def order(played):
        when = played[number]["date"]
        return not same_heroes(played), when <= record["until"], when < str(day), when

    found.sort(key=order)
    game = found[0][number]
    if game["date"] <= record["until"]:
        return "seen", "Match ini mungkin sudah dipakai melatih model", None
    if not same_heroes(found[0]):
        return "doubtful", "Hero yang disimpan berbeda dari Liquipedia", None
    if game["date"] < str(day):
        return "doubtful", "Match bertanggal sebelum catatan disimpan", None
    if len(found) > 1 and order(found[0]) == order(found[1]):
        return "doubtful", "Ada dua match yang cocok di hari itu", None
    notes = [text for text, applies in (
        ("disimpan di hari match", game["date"] == str(day)),
        ("side berbeda dari Liquipedia", (game["side1"] == "blue") != (number_of(game, names[0]) == 1))) if applies]
    return "scored", ", ".join(notes), game


def succeeded(strategy, names, game):
    """Whether the saved strategy got what it was after."""
    owner = strategy["me"] if strategy["kind"] != "deny" else 1 - strategy["me"]
    t = number_of(game, names[owner])
    picks = {game[f"t{t}_{lane}"] for lane in LANES}
    if strategy["kind"] == "meta":
        return picks >= set(strategy["heroes"])
    found = not picks.isdisjoint(strategy["heroes"])
    return found != (strategy["kind"] == "deny")


def evaluate(records, games):
    """Every record with its status, newest first, and the scores per stage."""
    pairs, last_day = series_by_pair(games), games.date.max()
    rows, scored = [], {}
    for record in reversed(records):
        status, note, game = find(record, pairs, last_day)
        names = [side["team"] for side in record["draft"]["teams"]]
        strategy = record["draft"].get("strategy")
        won = done = None
        if game:
            done = succeeded(strategy, names, game) if strategy else None
            won = number_of(game, names[0]) == game["winner"]
            key = record["stage"], game["page"], game["match"], game["game"]
            if key in scored:
                status, note = "replaced", "Ada catatan lebih baru untuk game ini"
            else:
                scored[key] = record, game, won
        rows.append({"saved": record["saved"], "stage": record["stage"], "teams": names, "win": record["win"],
                     "game": len(record["draft"]["previous"]) + 1, "status": status, "note": note, "won": won,
                     "strategy": strategy, "done": done})
    return {"records": rows, "counts": Counter(row["status"] for row in rows),
            "stages": {stage: _scores([item for key, item in scored.items() if key[0] == stage]) for stage in ("empty", "full")}}


def _scores(items):
    """Counts instead of percentages, so a small sample is always visible."""
    picks, bans = [], []
    for record, game, _ in items:
        for side, tips in zip(record["draft"]["teams"], record["teams"] or []):
            t = number_of(game, side["team"])
            picks += [game[f"t{t}_{lane}"] in [tip["hero"] for tip in tips["picks"][lane]] for lane in LANES]
            real = [game[f"t{t}_ban{i}"] for i in range(1, 6)]
            if all(real):
                bans.append(len({tip["hero"] for tip in tips["bans"]} & set(real)))
    p, won = np.array([record["win"] for record, _, _ in items]), np.array([won for *_, won in items], bool)
    groups = reliability(won, p) if items else None
    return {
        "games": len(items),
        "same_day": sum(record["saved"][:10] == game["date"] for record, game, _ in items),
        "picks": [sum(picks), len(picks)], "bans": [sum(bans), len(bans)],
        "favorite": [int(((p > 0.5) == won).sum()), len(items)],
        "calibration": [{"from": max(round(group.left, 2), 0.5), "to": group.right, "games": int(row.game),
                         "expected": row.prediksi, "happened": round(row.terjadi * row.game)}
                        for group, row in groups.iterrows()] if items else [],
    }
