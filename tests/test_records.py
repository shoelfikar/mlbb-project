import copy

import pandas as pd
import pytest
from test_model import HEROES, make_games

from mlbb import records
from mlbb.heroes import LANES

SAVED = "2026-02-10T19:00:00+07:00"


def played(day="2026-02-11", match=1, games=2):
    """One series between a and b after the model's data ends; team b is blue in every game and wins."""
    rows = make_games().tail(games).copy()
    rows["date"], rows["page"], rows["match"], rows["game"] = day, "NEW", match, range(1, games + 1)
    rows["side1"], rows["winner"] = "red", 2
    return rows


def record(actual, stage="empty", number=1, saved=SAVED, win=0.6, **change):
    """A prediction with b as blue, matching the real games up to `number`."""
    rows = actual.to_dict("records")
    picks = lambda game: [[game[f"t{t}_{lane}"] for lane in LANES] for t in (2, 1)]
    teams = [{"team": team, "coach": "", "players": [""] * 5, "bans": [],
              "picks": dict(zip(LANES, side)) if stage == "full" else {}}
             for team, side in zip("ba", picks(rows[number - 1]))]
    previous = [{"picks": picks(game), "bans": [[], []], "winner": 0} for game in rows[:number - 1]]
    tips = [{"picks": {lane: [{"hero": hero, "p": 1}] for lane, hero in zip(LANES, side)},
             "bans": [{"hero": rows[number - 1][f"t{t}_ban{i}"], "p": 1} for i in (1, 2, 3)]}
            for t, side in zip((2, 1), picks(rows[number - 1]))] if stage == "empty" else None
    return {"saved": saved, "stage": stage, "until": "2026-01-20", "win": win, "teams": tips,
            "draft": {"teams": teams, "previous": previous}} | change


def status(rec, *series):
    row = records.evaluate([rec], pd.concat([make_games(), *series]))["records"][0]
    return row["status"], row["note"]


def test_both_stages_are_scored_against_the_right_teams():
    actual = played()
    out = records.evaluate([record(actual), record(actual, "full", 2, win=0.4)], pd.concat([make_games(), actual]))
    assert [row["status"] for row in out["records"]] == ["scored", "scored"] and out["records"][0]["stage"] == "full"
    empty, full = out["stages"]["empty"], out["stages"]["full"]
    assert empty["picks"] == [10, 10] and empty["bans"] == [6, 2] and empty["favorite"] == [1, 1]
    assert empty["calibration"] == [{"from": 0.55, "to": 0.6, "games": 1, "expected": 0.6, "happened": 1}]
    assert full["favorite"] == [0, 1] and full["picks"] == [0, 0]


@pytest.mark.parametrize("me, kind, done", [(0, "get", True), (1, "get", False), (0, "deny", True), (1, "deny", False)])
def test_saved_strategy_is_checked(me, kind, done):
    actual = played()
    rec = record(actual)
    rec["draft"]["strategy"] = {"me": me, "kind": kind, "heroes": [actual.iloc[0].t2_mid]}  # b, the first team, has it
    row = records.evaluate([rec, record(actual, number=2)], pd.concat([make_games(), actual]))["records"]
    assert row[1]["done"] is done and row[0]["strategy"] is None and row[0]["done"] is None


def test_waiting_missing_and_seen_records_are_not_scored():
    actual = played()
    assert status(record(actual))[0] == "waiting"
    assert status(record(actual), played("2026-03-10"))[0] == "missing"
    assert status(record(actual, until="2026-02-11"), actual)[0] == "seen"


def test_doubtful_matches_are_shown_with_a_reason():
    actual = played()
    other = copy.deepcopy(record(actual, "full"))
    other["draft"]["teams"][0]["picks"]["mid"] = HEROES[-1]
    assert status(other, actual) == ("doubtful", "Hero yang disimpan berbeda dari Liquipedia")
    assert status(record(actual, saved="2026-02-12T01:00:00+07:00"), actual)[0] == "doubtful"
    assert status(record(actual), actual, played(match=2))[1] == "Ada dua match yang cocok di hari itu"


def test_a_rematch_does_not_take_over_the_record():
    actual = played()
    rematch = played("2026-02-13", match=2)
    assert status(record(actual), rematch, actual)[0] == "scored"
    # Known heroes decide when both series are close: this is game 2 of the rematch.
    rematch[["t1_mid", "t1_exp"]] = [[HEROES[-1], HEROES[-2]]] * 2
    out = records.evaluate([record(rematch, "full", 2)], pd.concat([make_games(), actual, rematch]))
    assert out["records"][0]["status"] == "scored"


def test_marks_and_replaced_records():
    actual = played()
    same_day = record(actual, saved="2026-02-11T08:00:00+07:00")
    out = records.evaluate([record(actual, win=0.3), same_day], pd.concat([make_games(), actual.assign(side1="blue")]))
    assert [row["status"] for row in out["records"]] == ["scored", "replaced"]
    assert out["records"][0]["note"] == "disimpan di hari match, side berbeda dari Liquipedia"
    assert out["stages"]["empty"]["games"] == 1 and out["stages"]["empty"]["same_day"] == 1


def test_records_survive_a_restart(tmp_path):
    path = tmp_path / "records" / "p.jsonl"
    assert records.load(path) == []
    for win in (0.4, 0.6):
        records.save(path, "empty", {"teams": []}, "2026-01-20", win)
    assert [r["win"] for r in records.load(path)] == [0.4, 0.6]


def test_a_trade_needs_every_hero():
    names, game = ["a", "b"], {"team1": "a", "team2": "b", **{f"t{t}_{lane}": f"{t}{lane}" for t in (1, 2) for lane in LANES}}
    trade = lambda *heroes: records.succeeded({"me": 1, "kind": "meta", "heroes": heroes}, names, game)
    assert trade("2mid", "2exp") and not trade("2mid", "1exp")
