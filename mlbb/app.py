"""Local draft board: run `uv run python -m mlbb.app`, then open http://127.0.0.1:8000."""

from functools import lru_cache
from math import log
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from mlbb import records
from mlbb.analysis import Analyst
from mlbb.heroes import LANES
from mlbb.parse import GAMES, HERO_INFO, ROSTERS
from mlbb.predict import Predictor
from mlbb.recommend import recommend
from mlbb.series import FORMATS, series_chance
from mlbb.stats import RECENT_DAYS, PickStats
from mlbb.strategy import Strategist

PAGE = Path(__file__).parent / "static" / "index.html"
STAFF = "coach|analyst|manager"

Lane = Literal["exp", "jungle", "mid", "gold", "roam"]
Five = Annotated[list[str], Field(min_length=5, max_length=5)]
Bans = Annotated[list[str], Field(max_length=5)]


class TeamState(BaseModel):
    team: str
    coach: str = ""
    players: Five  # in lane order; "" if unknown
    picks: dict[Lane, str] = {}
    bans: Bans = []


class PlayedGame(BaseModel):
    picks: tuple[Five, Five]
    bans: tuple[Bans, Bans]
    winner: Literal[0, 1]


class ChosenStrategy(BaseModel):
    me: Literal[0, 1]
    kind: Literal["get", "trade", "deny", "flex", "meta"]
    heroes: Annotated[list[str], Field(min_length=1, max_length=3)]
    foe: str | None = None  # meta trade: the hero the opponent opens with


class Draft(BaseModel):
    teams: tuple[TeamState, TeamState]  # blue, red
    previous: Annotated[list[PlayedGame], Field(max_length=6)] = []
    best_of: Literal[FORMATS] = 3
    strategy: ChosenStrategy | None = None


class Goal(BaseModel):
    kind: Literal["get", "deny"]
    hero: str


class StrategyRequest(BaseModel):
    draft: Draft  # bans and picks are ignored: strategies are made before the draft starts
    me: Literal[0, 1]
    out: dict[Lane, list[str]] = {}  # heroes taken out of my players' pools
    added: dict[Lane, list[str]] = {}
    goal: Goal | None = None
    region: Literal["semua", "id", "ph"] = "semua"  # whose drafts are the example for the game plans
    fixed: Annotated[dict[str, Literal["ban", "foe ban", "open", "take", "foe"]], Field(max_length=20)] = {}  # hero -> what must happen
    priority_out: Annotated[list[str], Field(max_length=200)] = []  # changes to the list of meta heroes
    priority_added: Annotated[list[str], Field(max_length=12)] = []


class ShownPlan(BaseModel):
    how: Literal["ban", "take"]
    heroes: Annotated[list[str], Field(min_length=1, max_length=3)]
    leave: Annotated[list[str], Field(max_length=3)] = []


class FlowRequest(StrategyRequest):
    plan: ShownPlan | None = None  # a single goal; a game plan only has decided turns
    locked: dict[Annotated[int, Field(ge=1, le=20)], str] = {}  # turn -> hero decided by the user or a game plan


def team_options(games, rosters):
    """Teams, most recently active first, with the lineup of their last game; `games` must be sorted by date."""
    names = dict(zip(rosters.player, rosters.name))
    recent_from = str((pd.Timestamp(games.date.max()) - pd.Timedelta(days=RECENT_DAYS)).date())
    players = rosters[~rosters.role.str.contains(STAFF)]
    members = {key: list(group.player) for key, group in players.groupby(["root", "team"])}
    teams = {}
    for game in games.to_dict("records"):
        for t in (1, 2):
            team = teams.setdefault(game[f"team{t}"], {"games": 0, "recent": 0, "players": [""] * 5})
            lineup = [game[f"t{t}_{lane}_player"] for lane in LANES]
            team["games"] += 1
            team["recent"] += game["date"] >= recent_from
            team["last"], team["root"], team["coach"] = game["date"], game["root"], game[f"coach{t}"]
            team["players"] = [new or old for new, old in zip(lineup, team["players"])]
    out = []
    for name, team in sorted(teams.items(), key=lambda item: item[1]["last"], reverse=True):
        roster = dict.fromkeys([*filter(None, team["players"]), *members.get((team.pop("root"), name), [])])
        out.append({"team": name, **team, "roster": [{"id": p, "name": names.get(p, p)} for p in roster]})
    return out


def hero_options(heroes, games):
    """Heroes with their roles, most used first."""
    counts = {hero: [0] * 5 for hero in heroes}
    for i, lane in enumerate(LANES):
        for hero, n in pd.concat([games[f"t1_{lane}"], games[f"t2_{lane}"]]).value_counts().items():
            counts[hero][i] = int(n)
    return [{"name": hero, "lanes": [LANES[i] for i in sorted(range(5), key=lambda i: -counts[hero][i])]}
            for hero in sorted(heroes)]


def check(draft, teams, heroes):
    """Error message for an impossible draft, or None."""
    a, b = draft.teams
    for side in draft.teams:
        if side.team not in teams:
            return f"Tim tidak dikenal: {side.team}"
    if a.team == b.team:
        return "Kedua tim tidak boleh sama"
    drafts = [[*a.picks.values(), *b.picks.values(), *a.bans, *b.bans]]
    drafts += [[*g.picks[0], *g.picks[1], *g.bans[0], *g.bans[1]] for g in draft.previous]
    for used in drafts:
        for hero in used:
            if hero not in heroes:
                return f"Hero tidak dikenal: {hero}"
            if used.count(hero) > 1:
                return f"{hero} dipakai dua kali di draft yang sama"
    chosen = draft.strategy
    return unknown([*chosen.heroes, *([chosen.foe] if chosen.foe else [])] if chosen else [], heroes)


def unknown(names, heroes):
    return next((f"Hero tidak dikenal: {hero}" for hero in names if hero not in heroes), None)


def create_app(predictor, analyst, games, rosters, record_file=records.RECORDS):
    app = FastAPI(title="MLBB Draft Predictor")
    options = {"teams": team_options(games, rosters), "heroes": hero_options(predictor.heroes, games),
               "until": games.date.max()}
    stats = PickStats(games)
    strategist = Strategist(games, predictor.heroes, analyst)
    teams, heroes = {t["team"] for t in options["teams"]}, set(predictor.heroes)

    # The last game date seen by either the trained model or the history computed at startup.
    seen_until = max(predictor.bundle.get("trained_until", ""), options["until"])

    @app.get("/")
    def page():
        return FileResponse(PAGE)

    @app.get("/api/options")
    def get_options():
        return options

    @app.get("/api/most-picked")
    def most_picked(team: str = "", player: str = "", lane: Lane | None = None, recent: bool = True):
        if not team and not player:
            raise HTTPException(422, "Isi nama tim atau player")
        return stats.top(team=team, player=player, lane=lane, recent=recent)

    def chances(draft):
        """Predictions for blue and red."""
        sides = [predictor.side(s.team, s.coach, s.players, i == 0, s.picks, s.bans,
                                [(g.picks[i], g.bans[i], g.winner == i) for g in draft.previous])
                 for i, s in enumerate(draft.teams)]
        return [predictor.predict(me, foe) for me, foe in (sides, sides[::-1])]

    # The strategy page asks for the same pre-match prediction again on every click.
    empty_chances = lru_cache(maxsize=8)(lambda draft: chances(Draft.model_validate_json(draft)))

    def prematch(request):
        """Check a strategy request; returns the predictions for an empty draft."""
        names = [hero for pool in (request.out, request.added) for heroes_ in pool.values() for hero in heroes_]
        names += [*request.priority_out, *request.priority_added, *request.fixed, *([request.goal.hero] if request.goal else [])]
        if isinstance(request, FlowRequest):
            names += [*request.locked.values(), *([*request.plan.heroes, *request.plan.leave] if request.plan else [])]
        limits = {"ban": 3, "foe ban": 3, "take": 2, "foe": 2 - request.me}
        many = next((s for s, limit in limits.items() if list(request.fixed.values()).count(s) > limit), None)
        error = many and f"Terlalu banyak hero dengan pilihan ini, paling banyak {limits[many]}"
        if error := error or check(request.draft, teams, heroes) or unknown(names, heroes):
            raise HTTPException(422, error)
        sides = [side.model_copy(update={"picks": {}, "bans": []}) for side in request.draft.teams]
        return empty_chances(Draft(teams=sides, previous=request.draft.previous).model_dump_json())

    @app.post("/api/predict")
    def predict(draft: Draft):
        if error := check(draft, teams, heroes):
            raise HTTPException(422, error)
        top = lambda chances, n: [{"hero": h, "p": round(p, 4)} for h, p in list(chances.items())[:n]]
        out = []
        results = chances(draft)
        for mine, theirs in (results, results[::-1]):
            advice = recommend(mine["picks"], theirs["picks"], predictor.heroes, analyst.hero_weight)
            if not mine["bans"]:
                advice["bans"] = []
            out.append({"picks": {lane: top(p, 5) for lane, p in mine["picks"].items()},
                        "bans": top(mine["bans"], 10), "recommend": advice})
        won = sum(g.winner == 0 for g in draft.previous)
        lost = len(draft.previous) - won
        analysis = analyst.analyze(*((s.team, s.players, s.picks) for s in draft.teams), won - lost)
        analysis["series"] = series_chance(log(analysis["win"] / (1 - analysis["win"])),
                                           analyst.strength(*(s.team for s in draft.teams)),
                                           won, lost, draft.best_of)
        return {"teams": out, "analysis": analysis}

    @app.post("/api/strategy")
    def strategy(request: StrategyRequest):
        goal = (request.goal.kind, request.goal.hero) if request.goal else None
        results, mine = prematch(request), request.draft.teams[request.me]
        found = strategist.plan(results, request.me, request.out, request.added, goal)
        return found | {"game": strategist.game(
            results, request.me, request.out, request.added, request.region, request.fixed,
            {"out": request.priority_out, "added": request.priority_added}, (mine.team, mine.players))}

    @app.post("/api/strategy/flow")
    def strategy_flow(request: FlowRequest):
        out = strategist.flow(prematch(request), request.me, request.plan and request.plan.model_dump(), request.out, request.added,
                              request.locked, request.region)
        picks = [{step["lane"]: step["hero"] for step in out["steps"] if step["kind"] == "pick" and step["side"] == side} for side in (0, 1)]
        previous = request.draft.previous
        lead = 2 * sum(game.winner == 0 for game in previous) - len(previous)
        result = analyst.analyze(*((s.team, s.players, p) for s, p in zip(request.draft.teams, picks)), lead)
        return out | {"win": result["win"], "draft": result["draft"]}

    @app.post("/api/records", status_code=201)
    def save_record(draft: Draft):
        # Predicted again here, so the record never depends on what the page sends.
        result = predict(draft)
        if result["analysis"]["complete"]:
            stage, tips = "full", None
        elif not any(s.picks or s.bans for s in draft.teams):
            stage, tips = "empty", [{"picks": t["picks"], "bans": t["bans"]} for t in result["teams"]]
        else:
            raise HTTPException(422, "Prediksi hanya bisa disimpan saat draft kosong atau setelah 10 pick")
        record = records.save(record_file, stage, draft.model_dump(), seen_until, round(result["analysis"]["win"], 4), tips)
        return {"saved": record["saved"], "stage": stage}

    @app.get("/api/records")
    def get_records():
        return records.evaluate(records.load(record_file), games)

    return app


def main():
    games = pd.read_csv(GAMES, keep_default_na=False)
    rosters = pd.read_csv(ROSTERS, keep_default_na=False)
    predictor = Predictor(games=games)
    analyst = Analyst(games, pd.read_csv(HERO_INFO, keep_default_na=False), predictor.heroes)
    # For this computer only; there is no login.
    uvicorn.run(create_app(predictor, analyst, games, rosters), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
