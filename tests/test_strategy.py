from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_analysis import games  # noqa: F401 (fixture)
from test_model import HEROES

from mlbb import model
from mlbb.heroes import LANES
from mlbb.analysis import RUBRIC
from mlbb.meta import Drafts, Records, Reference, regions, replies
from mlbb.strategy import ORDER, PRIORITY, Simulation, Strategist, evaluate, first_shares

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


def build(games, **values):  # noqa: F811
    """A strategist where only the heroes in `values` are better than average."""
    weight = np.zeros(SIZE)
    for hero, value in values.items():
        weight[HEROES.index(hero)] = value
    return Strategist(games, HEROES, SimpleNamespace(
        hero_weight=weight, rubric=np.zeros((len(RUBRIC), SIZE)), magic=np.zeros(SIZE), phase_weight={"early": weight, "late": weight}))


@pytest.fixture(scope="module")
def strategist(games):  # noqa: F811
    return build(games, H00=0.2, H01=0.1)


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


def heroes_of(moves):
    return [x["hero"] for x in moves]


@pytest.mark.parametrize("me", [0, 1])
def test_game_plans_are_legal_and_match_the_flow(strategist, me):
    data = results(*chances(0))
    game = strategist.game(data, me)
    assert len(game["heroes"]) == PRIORITY and 1 <= len(game["plans"]) <= 3
    for plan in game["plans"]:
        assert len(plan["bans"]) == len(plan["foe_bans"]) == 3 and (plan["first"] is None) == (me == 1)
        assert plan["goal"] == heroes_of(plan["branches"][0]["answers"][0]["heroes"])
        for branch in plan["branches"]:
            foe = heroes_of(branch["foe"])
            assert len(foe) == 2 - me and 0 < branch["p"] <= 1
            for answer in branch["answers"]:
                pair = heroes_of(answer["heroes"])
                used = [*plan["bans"], *plan["foe_bans"], *foe, *pair, *([plan["first"]] if me == 0 else [])]
                assert len({*used}) == len(used) == 11 - 2 * me and len({x["lane"] for x in answer["heroes"]}) == 2
        for other in plan["backup"]:
            assert other["hero"] in plan["goal"] and other["hero"] not in other["heroes"]
    # The flow plays the plan as given and fills in the rest.
    plan = game["plans"][0]
    branch = plan["branches"][0]
    foe, pair = heroes_of(branch["foe"]), heroes_of(branch["answers"][0]["heroes"])
    opening = [plan["first"], *foe, *pair] if me == 0 else [*foe, *pair]
    bans = [plan["bans"], plan["foe_bans"]] if me == 0 else [plan["foe_bans"], plan["bans"]]
    script = {2 * i + t + 1: hero for t in (0, 1) for i, hero in enumerate(bans[t])} | dict(enumerate(opening, 7))
    steps = strategist.flow(data, me, locked=script)["steps"]
    assert [steps[turn - 1]["hero"] for turn in script] == list(script.values())
    assert sorted(step["lane"] for step in steps if step["side"] == me and step["kind"] == "pick") == sorted(LANES)


def test_the_user_decides_about_heroes(strategist):
    data = results(*chances(0))
    fixed = {"H20": "ban", "H21": "foe ban", "H22": "open", "H24": "take", "H25": "foe"}
    [plan] = strategist.game(data, 1, fixed=fixed)["plans"]
    assert "H20" in plan["bans"] and "H21" in plan["foe_bans"] and "H22" not in plan["bans"] + plan["foe_bans"]
    assert [heroes_of(branch["foe"]) for branch in plan["branches"]] == [["H25"]]
    assert all("H24" in heroes_of(answer["heroes"]) for answer in plan["branches"][0]["answers"])
    # Blue: the hero to take is the first pick, and the opponent answers with the given one.
    [plan] = strategist.game(data, 0, fixed={"H24": "take", "H25": "foe"})["plans"]
    assert plan["first"] == "H24" and all("H25" in heroes_of(branch["foe"]) for branch in plan["branches"])
    # A crossed-out hero is never suggested, also when top teams like it.
    goal = strategist.game(data, 1)["plans"][0]["goal"]
    without = strategist.game(data, 1, out={lane: goal for lane in LANES})["plans"]
    assert not {*goal} & {hero for plan in without for branch in plan["branches"] for answer in branch["answers"] for hero in answer["team"]}


def test_priority_list_can_be_changed(strategist):
    data = results(*chances(0))
    listed = lambda **change: heroes_of(strategist.game(data, 1, priority=change)["heroes"])
    top = listed()
    extra = next(hero for hero in HEROES if hero not in top)
    assert top[0] not in listed(out=[top[0]]) and listed(added=[extra]) == [*top, extra]


def test_surprises_need_a_player_who_knows_the_hero(games):  # noqa: F811
    strategist = build(games, H49=0.2)
    ready = strategist._prepare(results(*chances(0)), 0, {}, {})
    ready.ref.presence[-1] = 0.01
    lane = strategist.usual_lane[-1]
    players = ["", "", "", "", ""]
    assert ready._surprises("a team", players) == []
    players[lane] = "someone"
    strategist.habits.played["someone"] = np.where(np.arange(SIZE) == SIZE - 1, 3.0, 0)
    assert [x["hero"] for _, x in ready._surprises("a team", players)] == ["H49"]


def test_reference_learns_replies():
    """Red answers H00 with H05 whenever it is open; blue never had the choice."""
    row = lambda n, ban: {
        "date": f"2026-03-{n + 1:02d}", "tournament": "MPL Indonesia Season 1", "team1": "a", "team2": "b", "side1": "blue", "winner": 2,
        **{f"t1_{lane}": hero for lane, hero in zip(LANES, HEROES[:5])}, **{f"t{t}_ban{i}": "" for t in (1, 2) for i in range(1, 6)},
        **{f"t2_{lane}": hero for lane, hero in zip(LANES, ["H06" if ban else "H05", *HEROES[7:11]])}, "t1_ban1": "H05" if ban else ""}
    games = pd.DataFrame([row(n, n % 2) for n in range(20)])  # noqa: F811
    drafts, rows = Drafts(games, HEROES), regions(games)
    assert set(rows) == {"semua", "id"} and rows["id"].all()
    ref = Reference(drafts, rows["id"])
    assert ref.wanted(1, [0])[5] > 0.8 > ref.wanted(1, [0])[6] and ref.wanted(0, [0])[5] < 0.2
    assert replies(drafts, rows["id"])[1, :, 0, 5].tolist() == [10, 10]
    records = Records(drafts)
    assert records.versus[:, 5, 0].tolist() == [10, 10] and records.versus[:, 0, 5].tolist() == [0, 10]
    assert records.together[:, 0, 1].tolist() == [0, 20]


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
    assert len(before[3]) == 4 and ((0 < before[3].tertebak) & (before[3].tertebak <= before[3].asli)).all()
