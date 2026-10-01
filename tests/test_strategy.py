from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from test_analysis import games  # noqa: F401 (fixture)
from test_model import HEROES

from mlbb import model
from mlbb.heroes import LANES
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


def test_plans_have_ten_turns_and_respect_the_pool(strategist):
    out = strategist.plan(results(*chances(0)), 0)
    get = next(plan for plan in out["plans"] if plan["kind"] == "get")
    assert get["heroes"] == ["H00"] and get["points"] > 0 and get["evidence"] == "data"
    assert get["chance"] == get["open"][0] > get["usual"] and get["open"] == sorted(get["open"], reverse=True)
    assert [step["turn"] for step in get["turns"]] == [turn for turn, (_, side) in enumerate(ORDER, 1) if side == 0]
    first_pick = next(step for step in get["turns"] if step["kind"] == "pick")
    assert first_pick == {"turn": 7, "kind": "pick", "hero": "H00", "lane": "exp", "main": True}
    assert not {"H00"} & {step["hero"] for step in get["turns"] if step["kind"] != "pick"}
    assert "H00" in out["pool"]["exp"]

    removed = strategist.plan(results(*chances(0)), 0, out={lane: ["H00"] for lane in LANES})
    assert "H00" in removed["pool"]["exp"]  # still listed, so it can be put back
    mine = [plan["heroes"] for plan in removed["plans"] if plan["how"] == "take"]
    picks = [step["hero"] for plan in removed["plans"] for step in plan["turns"] if step["kind"] == "pick"]
    assert "H00" not in sum(mine, []) + picks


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
    assert len(before[0]) == 4 and before[1].kasus.sum() == before[2].kasus.sum() > 0
