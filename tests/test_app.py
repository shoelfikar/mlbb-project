import copy

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_analysis import make_info
from test_model import HEROES, make_games

from mlbb import model
from mlbb.analysis import Analyst
from mlbb.app import create_app
from mlbb.heroes import LANES
from mlbb.predict import Predictor

EMPTY = {"teams": [{"team": "a", "coach": "ca", "players": [f"p1{i}" for i in range(5)]},
                   {"team": "b", "coach": "cb", "players": [""] * 5}]}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    games = make_games()
    # Last game: team a's roam player is not recorded, so the last known one is used.
    games.loc[games.index[-1], "t1_roam_player"] = ""
    pick, ban = model.build(model.draft_states(games, HEROES, "2026-01-05", "9999", 2))
    bundle = {"pick": model.fit(pick, max_iter=5), "ban": model.fit(ban, max_iter=5), "heroes": HEROES}
    rosters = pd.DataFrame([("R", "a", "p10", "Pemain Satu", "exp", True), ("R", "a", "sub", "Cadangan", "", False),
                            ("R", "a", "ca", "Pelatih", "head coach", False)],
                           columns=["root", "team", "player", "name", "role", "starter"])
    return TestClient(create_app(Predictor(bundle, games), Analyst(games, make_info(), HEROES), games, rosters,
                                 tmp_path_factory.mktemp("app") / "records" / "p.jsonl"))


def test_page_and_options(client):
    assert "<title>" in client.get("/").text
    options = client.get("/api/options").json()
    team = next(t for t in options["teams"] if t["team"] == "a")
    assert team["players"] == [f"p1{i}" for i in range(5)] and team["coach"] == "ca" and team["games"] == 60
    assert {"id": "p10", "name": "Pemain Satu"} in team["roster"] and {"id": "sub", "name": "Cadangan"} in team["roster"]
    assert "ca" not in [p["id"] for p in team["roster"]]
    assert len(options["heroes"]) == len(HEROES) and set(options["heroes"][0]["lanes"]) == set(LANES)


def test_most_picked(client):
    team = client.get("/api/most-picked", params={"team": "a", "lane": "mid"}).json()
    assert team["games"] == 60 and {h["lane"] for h in team["heroes"]} == {"mid"}
    player = client.get("/api/most-picked", params={"player": "p10", "recent": False}).json()
    assert player["teams"] == ["a"] and len(player["heroes"]) == 10
    assert client.get("/api/most-picked").status_code == 422
    assert client.get("/api/most-picked", params={"team": "a", "lane": "tengah"}).status_code == 422


def test_predict_follows_the_draft(client):
    body = client.post("/api/predict", json=EMPTY).json()
    assert 0 < body["analysis"]["win"] < 1 and not body["analysis"]["complete"]
    empty = body["teams"]
    assert [len(side["bans"]) for side in empty] == [10, 10]
    assert all(len(tips) == 5 for side in empty for tips in side["picks"].values())

    draft = copy.deepcopy(EMPTY)
    draft["teams"][0] |= {"picks": {"mid": "H01"}, "bans": ["H02"]}
    draft["teams"][1] |= {"bans": ["H03", "H04", "H05", "H06", "H07"]}
    draft["previous"] = [{"picks": [HEROES[:5], HEROES[5:10]], "bans": [HEROES[10:15], HEROES[15:20]], "winner": 1}]
    blue, red = client.post("/api/predict", json=draft).json()["teams"]
    assert set(blue["picks"]) == set(LANES) - {"mid"} and set(red["picks"]) == set(LANES)
    assert red["bans"] == []
    assert set(blue["recommend"]["picks"]) == set(blue["picks"]) and red["recommend"]["bans"] == []
    shown = {tip["hero"] for side in (blue, red) for kind in (side, side["recommend"])
             for tips in [*kind["picks"].values(), kind["bans"]] for tip in tips}
    assert not shown & set(HEROES[1:8])


def test_series_chance_follows_score_and_format(client):
    def series(**change):
        return client.post("/api/predict", json=EMPTY | change).json()["analysis"]

    game = {"picks": [HEROES[:5], HEROES[5:10]], "bans": [[], []], "winner": 0}
    single = series(best_of=1)
    assert single["series"] == pytest.approx(single["win"])
    assert series(previous=[game])["series"] > series()["series"] > series(previous=[game | {"winner": 1}])["series"]
    assert series(previous=[game] * 2)["series"] is None and series(previous=[game] * 2, best_of=5)["series"] > 0.5
    assert client.post("/api/predict", json=EMPTY | {"best_of": 4}).status_code == 422


def test_strategies_ignore_the_current_draft(client):
    ask = lambda **change: client.post("/api/strategy", json={"draft": EMPTY, "me": 0} | change)
    started = copy.deepcopy(EMPTY)
    started["teams"][1]["bans"] = ["H01"]
    empty = ask().json()
    assert set(empty["pool"]) == set(LANES) and ask(draft=started).json() == empty
    game = ask(priority_added=["H03"], fixed={"H04": "take"}).json()["game"]
    assert "H03" in [x["hero"] for x in game["heroes"]] and [plan["first"] for plan in game["plans"]] == ["H04"]
    goal = ask(goal={"kind": "deny", "hero": "H03"}).json()["plans"]
    assert goal and all(plan["kind"] == "deny" and plan["heroes"] == ["H03"] for plan in goal)
    flow = lambda **change: client.post("/api/strategy/flow", json={"draft": started, "me": 0, "plan": {"how": "ban", "heroes": ["H03"]}} | change)
    body = flow(locked={"2": "H05"}).json()
    assert [step["hero"] for step in body["steps"][:2]] == ["H03", "H05"] and 0 < body["win"] < 1 and 0 < body["draft"] < 1
    for bad in ({"locked": {"21": "H05"}}, {"locked": {"2": "Zilong"}}, {"plan": {"how": "ban", "heroes": ["Zilong"]}},
                {"region": "zz"}):
        assert flow(**bad).status_code == 422
    for bad in ({"goal": {"kind": "get", "hero": "Zilong"}}, {"out": {"mid": ["Zilong"]}}, {"me": 2}, {"priority_added": ["Zilong"]},
                {"fixed": {"Zilong": "ban"}}, {"fixed": {"H01": "pick"}}, {"fixed": {f"H0{n}": "ban" for n in range(4)}}):
        assert ask(**bad).status_code == 422


def test_predictions_are_saved_at_two_stages(client):
    full = copy.deepcopy(EMPTY)
    for t, side in enumerate(full["teams"]):
        side["picks"] = dict(zip(LANES, HEROES[5 * t:]))
    half = copy.deepcopy(EMPTY)
    half["teams"][0]["bans"] = ["H01"]
    assert client.get("/api/records").json()["records"] == []
    assert [client.post("/api/records", json=draft).status_code for draft in (EMPTY, half, full)] == [201, 422, 201]
    out = client.get("/api/records").json()
    assert [row["stage"] for row in out["records"]] == ["full", "empty"]
    assert out["records"][1]["win"] == round(client.post("/api/predict", json=EMPTY).json()["analysis"]["win"], 4)


@pytest.mark.parametrize("change, message", [
    ({"team": "zzz"}, "Tim tidak dikenal: zzz"),
    ({"team": "b"}, "tidak boleh sama"),
    ({"bans": ["Zilong"]}, "Hero tidak dikenal: Zilong"),
    ({"bans": ["H01"], "picks": {"exp": "H01"}}, "H01 dipakai dua kali"),
    ({"bans": HEROES[:6]}, "at most 5"),
    ({"picks": {"tengah": "H01"}}, "Input should be"),
    ({"players": ["p10"]}, "at least 5"),
])
def test_invalid_drafts_are_rejected(client, change, message):
    draft = copy.deepcopy(EMPTY)
    draft["teams"][0] |= change
    response = client.post("/api/predict", json=draft)
    assert response.status_code == 422 and message in response.text
