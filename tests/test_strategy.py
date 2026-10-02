from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from test_analysis import games  # noqa: F401 (fixture)
from test_model import HEROES

from mlbb import model
from mlbb.heroes import LANES
from mlbb.meta import PRIORITY
from mlbb.strategy import ORDER, Simulation, Strategist, evaluate, first_shares

SIZE = len(HEROES)


def chances(favorite, p=0.4):
    """Every lane has four regular heroes; everyone also likes `favorite` in the first lane."""
    picks = np.full((2, 5, SIZE), 0.2 / SIZE)
    for lane in range(5):
        picks[:, lane, 10 + 4 * lane:14 + 4 * lane] = 0.2
    picks[:, 0, 10:14] = (1 - p) / 4
    picks[:, 0, favorite] = p
    return picks / picks.sum(-1, keepdims=True), np.full((2, SIZE), 5 / SIZE)


def results(picks, bans):
    return [{"picks": {lane: dict(zip(HEROES, row)) for lane, row in zip(LANES, side)}, "bans": dict(zip(HEROES, ban))}
            for side, ban in zip(picks, bans)]


@pytest.fixture(scope="module")
def strategist(games):  # noqa: F811
    weight = np.zeros(SIZE)
    weight[[0, 1]] = 0.2, 0.1
    return Strategist(games, HEROES, weight)


def test_every_run_is_a_legal_draft():
    owner, banned, gone = Simulation(*chances(3), np.full(SIZE, 0.6), runs=50).run()
    assert (owner == 1).sum(1).tolist() == (owner == 2).sum(1).tolist() == [5] * 50
    assert (banned == 1).sum(1).tolist() == (banned == 2).sum(1).tolist() == [5] * 50
    assert not ((owner > 0) & (banned > 0)).any()
    assert all(sorted(run[run < len(ORDER)]) == list(range(len(ORDER))) for run in gone)


def test_a_plan_is_followed():
    sim = Simulation(*chances(3), np.full(SIZE, 0.6), runs=200)
    owner, banned, gone = sim.run(me=1, ban=[5], take=[(3, 0)], leave=[3])
    assert (banned[:, 5] > 0).all() and not (banned[:, 3] == 2).any()
    # Red picks second, so it gets the hero whenever it is still open at turn 8.
    assert ((owner[:, 3] == 2) == (gone[:, 3] >= 7)).all() and 0 < (owner[:, 3] == 2).mean() < 1
    blue = sim.run(me=0, take=[(3, 0)], leave=[3])
    assert (blue[0][:, 3] == 1).mean() > (owner[:, 3] == 2).mean()


def test_first_phase_shares_use_earlier_days_only(games):  # noqa: F811
    day = "2026-02-01"
    changed = games.copy()
    changed.loc[changed.date >= day, "t1_ban1"] = HEROES[0]
    before, after = (first_shares(g, HEROES, [day])[day] for g in (games, changed))
    assert np.array_equal(before, after) and ((before > 0) & (before < 1)).all()


def test_late_bans_avoid_filled_roles():
    sim = Simulation(*chances(3), np.full(SIZE, 0.6), runs=50)
    free, lanes = np.ones(SIZE, bool), np.ones((2, 5), bool)
    before = sim.next(12, free, lanes)[0]  # turn 13: red bans
    lanes[0, 1] = False  # blue has filled its jungle, where heroes 14-17 are played
    after = sim.next(12, free, lanes)[0]
    assert (after[14:18] < before[14:18] / 4).all() and after[18:22].min() > before[18:22].max()
    first = sim.next(1, free, lanes)[0]
    assert np.isclose(first[14], first[18]) and np.isclose(first.sum(), 1)


def test_plans_respect_the_pool(strategist):
    out = strategist.plan(results(*chances(0)), 0)
    get = next(plan for plan in out["plans"] if plan["kind"] == "get")
    assert get["heroes"] == ["H00"] and get["points"] > 0 and get["evidence"] == "data"
    assert get["chance"] == get["open"][0] > get["usual"] and get["open"] == sorted(get["open"], reverse=True)
    assert "H00" in out["pool"]["exp"]

    removed = strategist.plan(results(*chances(0)), 0, out={lane: ["H00"] for lane in LANES})
    assert "H00" in removed["pool"]["exp"]  # still listed, so it can be put back
    mine = [plan["heroes"] for plan in removed["plans"] if plan["how"] == "take"]
    assert "H00" not in sum(mine, [])


PLAN = {"how": "take", "heroes": ["H00"], "leave": ["H00"]}


@pytest.mark.parametrize("me", [0, 1])
def test_flow_covers_both_teams(strategist, me):
    flow = strategist.flow(results(*chances(0)), me, PLAN)
    steps = flow["steps"]
    assert [(step["turn"], step["kind"], step["side"]) for step in steps] == [(n, *turn) for n, turn in enumerate(ORDER, 1)]
    assert len({step["hero"] for step in steps}) == 20
    for side in (0, 1):
        assert sorted(step["lane"] for step in steps if step["side"] == side and step["kind"] == "pick") == sorted(LANES)
    for step in steps:
        assert step["hero"] == step["options"][0]["hero"] and ("p" in step or step["side"] == me)
    assert not any(step["hero"] == "H00" for step in steps if step["side"] == me and step["kind"] != "pick")
    assert flow["first"]["bans"] and all(0 < move["p"] <= 1 for moves in flow["first"].values() for move in moves)


@pytest.mark.parametrize("me", [0, 1])
def test_trades_for_priority_heroes(games, me):  # noqa: F811
    weight = np.zeros(SIZE)
    weight[[0, 14, 18, 22]] = 0.3, 0.05, 0.05, 0.05  # EXP, jungle, mid, gold
    strategist, data = Strategist(games, HEROES, weight), results(*chances(0))
    rows = strategist.plan(data, me, priority={"added": ["H00", "H01"]})["meta"]["rows"]
    assert {"H00", "H01"} <= {row["hero"] for row in rows}
    # H00 is worth most and everyone wants it, so banning it beats letting the opponent open with it.
    row = next(row for row in rows if row["hero"] == "H00")
    assert row["playable"] and 0 < row["open"] <= 1 and row["options"]
    assert (row["options"][0]["points"] > row["ban_points"]) == (me == 0)
    for plan in row["options"]:
        pair = [x["hero"] for x in plan["pair"]]
        assert "H00" not in pair and len({x["lane"] for x in plan["pair"]}) == 2
        assert plan["heroes"] == (pair if me else ["H00", *pair]) and plan["foe"] == ("H00" if me else None)
        steps = strategist.flow(data, me, {**plan, "spared": plan["leave"]})["steps"]
        opening = steps[6]
        assert opening["hero"] == "H00" and opening["side"] == 0 and opening["lane"] == "exp"
        assert not {"H00", *pair} & {step["hero"] for step in steps if step["kind"] != "pick"}
        if me:
            assert opening["scenario"] and [step["hero"] for step in steps[7:9]] == pair


def test_priority_list_can_be_changed(strategist):
    data = results(*chances(0))
    listed = lambda **change: [row["hero"] for row in strategist.plan(data, 1, priority=change)["meta"]["rows"]]
    top = listed()
    assert len(top) == PRIORITY and top[0] not in listed(out=[top[0]])
    assert strategist.plan(data, 1, goal=("deny", "H00"))["meta"] is None


def test_surprises_need_a_player_who_knows_the_hero(games):  # noqa: F811
    weight = np.zeros(SIZE)
    weight[SIZE - 1] = 0.2
    strategist = Strategist(games, HEROES, weight)
    strategist.meta.presence[SIZE - 1] = 0.01
    lane = strategist.usual_lane[SIZE - 1]
    players = ["", "", "", "", ""]
    ask = lambda: [x["hero"] for x in strategist.plan(results(*chances(0)), 0, lineup=("a team", players))["meta"]["surprises"]]
    assert ask() == []
    players[lane] = "someone"
    strategist.meta.habits["someone"] = np.where(np.arange(SIZE) == SIZE - 1, 3.0, 0)
    assert ask() == [HEROES[-1]]


def test_flow_adapts_to_the_opponent(strategist):
    data = results(*chances(0))
    lost = strategist.flow(data, 0, PLAN, locked={2: "H00"})["steps"]
    assert lost[1]["locked"] and lost[1]["hero"] == "H00" and not any(step["main"] for step in lost)
    # Only the turns after the change are different.
    kept = strategist.flow(data, 0, PLAN, locked={2: "H49"})["steps"]
    assert kept[0] == lost[0] and next(step for step in kept if step["main"])["turn"] == 7
    # A hero that is already gone cannot be chosen again.
    assert not strategist.flow(data, 0, PLAN, locked={2: "H00", 4: "H00"})["steps"][3]["locked"]


def test_flow_never_uses_heroes_outside_my_pool(strategist):
    out = {lane: ["H00", "H10", "H14"] for lane in LANES}
    steps = strategist.flow(results(*chances(0)), 1, PLAN, out=out)["steps"]
    assert not {"H00", "H10", "H14"} & {step["hero"] for step in steps if step["side"] == 1 and step["kind"] == "pick"}


def test_parallel_requests_do_not_mix(strategist):
    data = [results(*chances(hero)) for hero in (0, 1)]
    alone = [strategist.plan(request, me) for me, request in enumerate(data)]
    with ThreadPoolExecutor(4) as pool:
        together = list(pool.map(lambda i: strategist.plan(data[i % 2], i % 2), range(12)))
    assert all(plan == alone[i % 2] for i, plan in enumerate(together))


def test_own_goals(strategist):
    data = results(*chances(0))
    ban, take = strategist.plan(data, 1, goal=("deny", "H00"))["plans"]
    assert {ban["how"], take["how"]} == {"ban", "take"} and max(ban["chance"], take["chance"]) == 1
    [rare] = strategist.plan(data, 1, goal=("get", "H09"))["plans"]
    assert rare["heroes"] == ["H09"] and rare["p"] < 0.05 and rare["evidence"] == "bukti lemah"
    [added] = strategist.plan(data, 1, added={"mid": ["H09"]}, goal=("get", "H09"))["plans"]
    assert added["lane"] == ["mid"] and added["p"] > 0.05
    assert strategist.plan(data, 1, out={lane: ["H00"] for lane in LANES}, goal=("get", "H00"))["plans"] == []


def test_evaluation_ignores_later_results(games, monkeypatch):  # noqa: F811
    monkeypatch.setattr("mlbb.strategy.CONTESTED", 0.3)  # heroes are random in the fixture, so none stands out
    until = "2026-04-01"
    games = games.assign(page=games.date)  # the fixture repeats the same match numbers every month
    tables = model.build(model.draft_states(games, HEROES, "2026-01-05", "2026-03-01", 1))
    fitted = [model.fit(table, max_iter=3) for table in tables]
    changed = games.copy()
    changed.loc[changed.date >= until, "winner"] = 1
    before, after = (evaluate(g, HEROES, *fitted, "2026-03-01", until) for g in (games, changed))
    assert all(a.equals(b) for a, b in zip(before, after))
    assert len(before[0]) == 7 and before[1].kasus.sum() == before[2].kasus.sum() > 0
    assert ((0 < before[3].tertebak) & (before[3].tertebak <= before[3].ban)).all()
