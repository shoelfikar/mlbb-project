"""Pre-match draft strategies: simulate the draft many times, with and without a plan, and compare.

Liquipedia does not record the pick order. The simulation assumes the tournament turn order and that contested
heroes are picked first; `evaluate` checks the outcome (who ends up with a hero) against real drafts.
"""

from collections import defaultdict, deque
from copy import copy
from itertools import combinations, permutations, product
from math import prod

import numpy as np
import pandas as pd

from mlbb import model
from mlbb.analysis import HERO_SCALE, RUBRIC, Matches, compare, forward, monthly_fits
from mlbb.heroes import LANES
from mlbb.meta import HABIT_DECAY, MASTERED, OFF_META, UNUSED_GAMES, Drafts, Habits, Records, Reference, regions, replies
from mlbb.recommend import POINTS, REALISTIC, ban_gains, lane_chances, pick_gains

# Turn order, 0 = blue (first pick). The same order as ORDER on the draft board.
ORDER = ([("ban1", t) for t in (0, 1, 0, 1, 0, 1)] + [("pick", t) for t in (0, 1, 1, 0, 0, 1)]
         + [("ban2", t) for t in (1, 0, 1, 0)] + [("pick", t) for t in (1, 0, 0, 1)])
RUNS = 400
# Chosen on the validation data: how strongly contested heroes go first, and how much a ban chance
# rises when the other team leaves the hero open.
URGENCY = 8
BAN_ROLLOVER = 0.5
# Bans 4 and 5 aim at roles the other team has not filled yet; this is the weight left for filled roles.
FILLED_ROLE = 0.1
# A hero counts as contested from this many expected picks and bans per game.
CONTESTED = 0.5
# Pick chance given to a hero that the user adds to a player's pool: that of a regular alternative.
ADDED = 0.1
# Moves shown per turn.
OPTIONS = 4
# Leaving a second hero open must raise the chance by at least this much to be worth mentioning.
DISTRACTION = 0.03
# Result of `evaluate` on the validation and test data; "data" needs proof on both.
EVIDENCE = {"get": "data", "trade": "bukti lemah", "deny": "bukti lemah", "flex": "bukti lemah", "meta": "bukti lemah"}
FIRST_PICK = 6  # turn index of the first pick

# Game plans. How strongly the heroes of one team change what the other team picks. The guesses of `reality` are as good
# with it as without it; it is here because the scenario tree is about answers.
REACTION = 0.5
# How much a hero's win value counts next to how often top teams use it. Not measurable, because both teams of a real
# draft think about value too; at 5 the best and the worst meta hero differ by a factor of four.
TASTE = 5
PRIORITY = 10  # heroes on the priority list before the user changes it
SEAT = 0.12  # a hero fits a lane that has at least this share of its games
BRANCHES, ANSWERS, GAME_PLANS = 4, 2, 3
RARE = 0.75  # picked together less often than this share of what their popularity suggests
PHASE_POINTS = 1.5  # difference between early and late game that is worth mentioning, in points


def first_shares(games, heroes, days, half_life=10):
    """{day: share of each hero's bans made in the first ban phase}, from games before that day."""
    index, by_day = {hero: i for i, hero in enumerate(heroes)}, dict(tuple(games.groupby("date")))
    counts, out, last = np.zeros((2, len(heroes))), {}, None
    for day in sorted({*by_day, *days}):
        counts *= 0.5 ** ((pd.Timestamp(day) - pd.Timestamp(last or day)).days / half_life)
        last = day
        # Without data: 3 of the 5 bans are in the first phase.
        out[day] = (counts[0] + 0.6 * 2) / (counts.sum(0) + 2)
        for i in range(1, 6) if day in by_day else ():
            for t in (1, 2):
                np.add.at(counts[int(i > 3)], [index[hero] for hero in by_day[day][f"t{t}_ban{i}"] if hero], 1)
    return {day: out[day] for day in days}


class Simulation:
    """Many random drafts of one game. Every run keeps its luck, so two plans can be compared fairly.

    `picks` (side, lane, hero) and `bans` (side, hero) are pre-match chances with blue first.
    shortcut: chances do not react to heroes picked along the way, upgrade if the calibration in `evaluate` slips.
    """

    def __init__(self, picks, bans, first, runs=RUNS, seed=0):
        rng = np.random.default_rng(seed)
        size = picks.shape[-1]
        taken, wanted = bans.sum(0), picks.sum(1)
        self.contest = taken + wanted.sum(0)
        self.role = picks / np.maximum(wanted[:, None], 1e-9)  # (side, lane, hero): where a side would play the hero
        with np.errstate(divide="ignore"):
            # Pre-match chances include "it was gone"; here we need the chance while the hero is still open.
            chance = picks / np.clip(1 - taken - wanted[::-1, None], 0.05, 1)
            self.want = np.log(chance) + rng.gumbel(size=(runs, 2, len(LANES), size))
            phase = np.stack([bans * first, bans * (1 - first)])
            phase *= np.array([3, 2])[:, None, None] / np.maximum(phase.sum(-1, keepdims=True), 1e-9)
            phase[0] /= 1 - BAN_ROLLOVER * np.minimum(phase[0, ::-1], 0.9)
            phase[1] /= np.clip(1 - phase[0].sum(0) - 0.6 * wanted.sum(0), 0.05, 1)
            self.ban_rate = np.log(-np.log1p(-np.clip(phase, 0, 0.99)))  # (phase, side, hero)
            self.ban = self.ban_rate + rng.gumbel(size=(runs, 2, 2, size))
        self.lane_luck = rng.gumbel(size=(runs, len(ORDER), len(LANES)))

    def role_weight(self, side, open_lanes):
        """Log weight of each hero for the second-phase bans of `side`, given the opponent's open lanes."""
        return np.log(FILLED_ROLE + (1 - FILLED_ROLE) * open_lanes @ self.role[1 - side])

    def _pick(self, turn, side, free, open_lanes, react=0):
        """(hero, lane) per run: the favorite of each open lane, then the lane whose hero is contested most."""
        best = np.where(free[:, None], self.want[:, side] + react, -np.inf).argmax(-1)
        lane = np.where(open_lanes, URGENCY * self.contest[best] + self.lane_luck[:, turn], -np.inf).argmax(1)
        return best[np.arange(len(best)), lane], lane

    def next(self, turn, free, lanes, react=0):
        """Chances (lane, hero) of the next move, given the heroes and lanes still open; bans use a single row.

        `react` is a log weight per hero: how the heroes on the board change what this side picks."""
        kind, side = ORDER[turn]
        if kind != "pick":
            rate = self.ban_rate[int(kind == "ban2"), side]
            if kind == "ban2":
                rate = rate + self.role_weight(side, lanes[1 - side])
            p = np.where(free, np.exp(rate), 0)[None]
            return p / p.sum()
        hero, lane = self._pick(turn, side, free[None], lanes[side][None], react)
        p = np.zeros(self.want.shape[2:])
        np.add.at(p, (lane, hero), 1 / len(hero))
        return p

    def run(self, me=0, leave=(), skip=(), ban=(), take=()):
        """Side `me` follows a plan: heroes it will not ban, will not pick, bans first, and (hero, lane) picks in order.

        Returns (run, hero) arrays: who owns it (0 nobody, 1 blue, 2 red), who banned it, and the turn it was gone.
        """
        runs, size = len(self.want), len(self.contest)
        rows = np.arange(runs)
        owner, banned = np.zeros((2, runs, size), np.int8)
        gone = np.full((runs, size), len(ORDER))
        lanes = np.ones((runs, 2, len(LANES)), bool)
        for turn, (kind, side) in enumerate(ORDER):
            free = gone == len(ORDER)
            mine = side == me
            if kind != "pick":
                score = np.where(free, self.ban[:, int(kind == "ban2"), side], -np.inf)
                if kind == "ban2":
                    score = score + self.role_weight(side, lanes[:, 1 - side])
                score[:, list(leave if mine else ())] = -np.inf
                hero = score.argmax(1)
                for h in reversed(ban if mine else ()):
                    hero = np.where(free[:, h], h, hero)
                banned[rows, hero] = side + 1
            else:
                allowed = free.copy()
                if mine:
                    allowed[:, list(skip)] = False
                hero, lane = self._pick(turn, side, allowed, lanes[:, side])
                for h, wanted in reversed(take if mine else ()):
                    possible = free[:, h] & lanes[:, side, wanted]
                    hero, lane = np.where(possible, h, hero), np.where(possible, wanted, lane)
                owner[rows, hero] = side + 1
                lanes[rows, side, lane] = False
            gone[rows, hero] = turn
        return owner, banned, gone


class Strategist:
    def __init__(self, games, heroes, analyst):
        self.heroes, self.weight, self.analyst = heroes, analyst.hero_weight, analyst
        self.index = {hero: i for i, hero in enumerate(heroes)}
        tomorrow = str((pd.Timestamp(games.date.max()) + pd.Timedelta(days=1)).date())
        self.first = first_shares(games, heroes, [tomorrow])[tomorrow]
        drafts, groups = Drafts(games, heroes), regions(games)
        self.references = {name: Reference(drafts, rows) for name, rows in groups.items()}
        self.replies = {name: replies(drafts, rows) for name, rows in groups.items()}
        self.records, self.habits = Records(drafts), Habits(games, heroes)
        # Lane where each hero is usually played, for heroes that a team hardly ever uses.
        self.usual_lane = np.array([pd.concat([games[f"t{t}_{lane}"] for t in (1, 2)]).value_counts().reindex(heroes, fill_value=0)
                                    for lane in LANES]).argmax(0)

    def _array(self, chances):
        return np.array([chances.get(hero, 0.0) for hero in self.heroes])

    def plan(self, results, me, out=None, added=None, goal=None):
        """Single goals for side `me` (0 blue, 1 red), most promising first.

        `results` are the pre-match predictions of both teams, `out` and `added` are {lane: heroes} changes to my
        hero pool, and `goal` is ("get" or "deny", hero) to work out one goal instead of proposing strategies.
        """
        ready = self._prepare(results, me, out or {}, added or {})
        found = ready._goal(*goal) if goal else ready._proposals()
        return {"pool": ready.pool, "plans": sorted(found, key=lambda plan: -plan["points"])}

    def _prepare(self, results, me, out, added, region="semua"):
        """A copy of this object for one request, because the server answers requests in parallel."""
        self = copy(self)
        picks = np.array([[self._array(result["picks"][lane]) for lane in LANES] for result in results])
        bans = np.array([self._array(result["bans"]) for result in results])
        self.pool = {lane: [self.heroes[h] for h in np.argsort(-row, kind="stable") if row[h] >= REALISTIC]
                     for lane, row in zip(LANES, picks[me])}
        for i, lane in enumerate(LANES):
            for hero in added.get(lane, ()):
                picks[me, i, self.index[hero]] = max(picks[me, i, self.index[hero]], ADDED)
            picks[me, i, [self.index[hero] for hero in out.get(lane, ())]] = 0
        picks /= picks.sum(-1, keepdims=True)

        self.me, self.mine, self.theirs = me, picks[me], picks[1 - me]
        self.sim = Simulation(picks, bans, self.first)
        self.gains = pick_gains(self.mine, self.weight)  # (lane, hero)
        self.lane = np.where(np.isfinite(self.gains).any(0), self.gains.argmax(0), self.usual_lane)
        self.usual = self.sim.run(me)

        self.region = region if region in self.references else "semua"
        self.ref = self.references[self.region]
        # Heroes that no player of mine wants to use, whatever the lane.
        crossed = [{self.index[hero] for hero in out.get(lane, ())} for lane in LANES]
        self.seats = np.array([[self.ref.lanes[i, h] >= SEAT and h not in crossed[i] for h in range(len(self.heroes))]
                               for i in range(len(LANES))])
        for i, lane in enumerate(LANES):
            self.seats[i, [self.index[hero] for hero in added.get(lane, ())]] = True
        self.known_seats = {}  # `_seated` is asked for the same heroes many times
        return self

    def _goal(self, kind, hero):
        hero = self.index[hero]
        if kind == "get":
            return [self._get(hero)] if self.mine[self.lane[hero], hero] else []
        first = [self._get(hero, deny=True)] if (self.mine[:, hero] >= REALISTIC).any() else []
        return [self._deny(hero), *first]

    def _proposals(self):
        realistic = self.mine >= REALISTIC
        gain = self.gains.max(0)
        order = np.argsort(-gain, kind="stable")
        contested = [h for h in order if self.sim.contest[h] >= CONTESTED and realistic[:, h].any()]
        get = [self._get(h) for h in contested[:5] if gain[h] > 0]
        # Only worth a trade if the opponent would really take one of the two.
        pairs = [pair for pair in combinations(contested[:4], 2) if (self.theirs[:, pair] >= REALISTIC).any()]
        trade = [self._trade(*pair) for pair in pairs]
        value = ban_gains(self.theirs, self.weight)
        deny = [self._deny(h) for h in np.argsort(-value, kind="stable")[:3] if value[h] > 0]
        flex = [self._get(h, flex=True) for h in order if realistic[:, h].sum() >= 2][:2]
        best = lambda plans, n: sorted((p for p in plans if p["points"] > 0), key=lambda p: -p["points"])[:n]
        return best(get, 3) + best(trade, 2) + best(deny, 3) + flex

    def _get(self, hero, flex=False, deny=False):
        """Leave the hero open for my first pick, and see whether another open hero draws the opponent away."""
        turns = [turn for turn, (kind, side) in enumerate(ORDER) if kind == "pick" and side == self.me]
        open_at = lambda leave: (self.sim.run(self.me, leave=leave, skip=[hero])[2][:, hero, None] >= turns).mean(0)
        leave, chance = [hero], open_at([hero])
        others = [h for h in np.argsort(-self.sim.contest, kind="stable") if h != hero and self.sim.contest[h] >= CONTESTED]
        for other in others[:3]:
            if (better := open_at([hero, other]))[0] >= chance[0] + DISTRACTION:
                leave, chance = [hero, other], better
        run = self.sim.run(self.me, leave=leave, take=[(hero, self.lane[hero])])
        theirs = 2 - self.me
        done = (lambda owner: owner[:, hero] != theirs) if deny else (lambda owner: owner[:, hero] == self.me + 1)
        plan = self._describe("deny" if deny else "flex" if flex else "get", [hero], run, done, leave=leave, take=[hero])
        plan["open"] = [round(float(p), 3) for p in chance]
        # Only getting a contested hero that is worth more than the usual choice was proven.
        if self.sim.contest[hero] < CONTESTED or self.gains[self.lane[hero], hero] <= 0:
            plan["evidence"] = "bukti lemah"
        plan["p"] = round(float(self.mine[self.lane[hero], hero]), 4)
        plan["lanes"] = [LANES[i] for i in np.argsort(-self.mine[:, hero], kind="stable") if self.mine[i, hero] >= REALISTIC]
        return plan

    def _trade(self, a, b):
        """Leave both open; whoever picks first, the other team can answer with the other one."""
        run = self.sim.run(self.me, leave=[a, b], take=[(a, self.lane[a]), (b, self.lane[b])])
        return self._describe("trade", [a, b], run, lambda owner: (owner[:, [a, b]] == self.me + 1).any(1), leave=[a, b], take=[a, b])

    def _deny(self, hero):
        run = self.sim.run(self.me, ban=[hero])
        return self._describe("deny", [hero], run, lambda owner: owner[:, hero] != 2 - self.me, ban=[hero])

    def _points(self, run):
        """What a simulated plan adds to my win chance, compared with both teams drafting as usual."""
        value = lambda owner: ((owner == self.me + 1) @ self.weight - (owner == 2 - self.me) @ self.weight).mean()
        return round(float(POINTS * (value(run[0]) - value(self.usual[0]))), 1)

    def _describe(self, kind, heroes, run, done, leave=(), ban=(), take=()):
        names = lambda found: [self.heroes[h] for h in found]
        lane = self.lane if take else self.theirs.argmax(0)
        backup = {}
        for h in heroes:
            # Next options in that lane: mine if the hero is gone, or the opponent's once I ban it.
            score = self.gains[lane[h]] if take else self.theirs[lane[h]]
            backup[self.heroes[h]] = names([x for x in np.argsort(-score, kind="stable")[:len(heroes) + 2]
                                            if x not in heroes and (np.isfinite(score[x]) if take else score[x] > 0)][:2])
        return {
            "kind": kind, "how": "take" if take else "ban", "heroes": names(heroes), "lane": [LANES[lane[h]] for h in heroes],
            "chance": round(float(done(run[0]).mean()), 3), "usual": round(float(done(self.usual[0]).mean()), 3),
            "points": self._points(run), "evidence": EVIDENCE[kind],
            "leave": names(leave), "backup": backup}

    # ---------- game plans ----------

    def game(self, results, me, out=None, added=None, region="semua", fixed=None, priority=None, lineup=None):
        """Complete game plans for side `me`: who bans what, and a tree of the first picks of both teams.

        `region` names the teams whose habits are the example. `fixed` is {hero: status} set by the user, with status
        "ban" (I ban it), "foe ban", "open" (nobody bans it), "take" (I pick it early), or "foe" (the opponent does).
        `priority` holds the {"out", "added"} changes to the list, `lineup` is (my team, my players) to find a surprise.
        """
        self = self._prepare(results, me, out or {}, added or {}, region)
        self.fixed = {status: [self.index[hero] for hero, s in (fixed or {}).items() if s == status]
                      for status in ("ban", "foe ban", "open", "take", "foe")}
        change = {kind: [self.index[hero] for hero in (priority or {}).get(kind, ())] for kind in ("out", "added")}
        top = [h for h in np.argsort(-self.ref.presence, kind="stable") if h not in change["out"]][:PRIORITY]
        top += [h for h in dict.fromkeys([*change["added"], *sum(self.fixed.values(), [])]) if h not in top]
        # Chance that the opponent bans each hero in the first phase when I leave it open.
        _, banned, gone = self.usual
        self.risk = ((gone < FIRST_PICK) & (banned == 2 - me)).mean(0)
        self.surprises = self._surprises(*(lineup or ("", [""] * len(LANES))))

        never = {*self.fixed["ban"], *self.fixed["foe ban"]}
        openings = (self.fixed["take"][:1] if me == 0 else self.fixed["foe"][:1]) or [h for h in top if h not in never]
        plans, seen = [], set()
        for opening in openings:
            plan = self._game_plan(opening)
            # Plans with the same bans and the same opening are the same plan.
            key = plan and (frozenset(plan["bans"]), plan["first"] or plan["bait"])
            if plan and key not in seen:
                seen.add(key)
                plans.append(plan)
        plans.sort(key=lambda plan: -plan.pop("score"))
        # Three plans that open differently, because the same opening with another ban is hardly a plan B.
        names, shown = set(), []
        for plan in plans:
            if (name := plan["first"] or plan["bait"]) not in names:
                names.add(name)
                shown.append(plan)
        return {"region": self.region, "games": self.ref.games, "plans": shown[:GAME_PLANS], "heroes": [
            {"hero": self.heroes[h], "lanes": [LANES[i] for i in np.argsort(-self.ref.lanes[:, h]) if self.ref.lanes[i, h] >= SEAT],
             "pick": round(float(self.ref.pick[h]), 3), "ban": round(float(self.ref.ban[h]), 3)} for h in top]}

    def _game_plan(self, opening):
        """The plan built around one opening: my first pick when I am blue, the hero I leave to the opponent when red."""
        me, fixed = self.me, self.fixed
        free = np.ones(len(self.heroes), bool)
        free[[*fixed["ban"], *fixed["foe ban"]]] = False
        keep = {opening, *fixed["open"], *fixed["take"], *fixed["foe"]}
        likely = np.where(free, self.sim.next(1 - me, free, np.ones((2, len(LANES)), bool))[0], -1)
        theirs = fixed["foe ban"][:3]
        theirs += [h for h in np.argsort(-likely, kind="stable") if likely[h] > 0 and h not in keep][:3 - len(theirs)]
        free[theirs] = False
        start = ([opening], []) if me == 0 else ([], [opening])
        if me == 0 and not self._seated([opening]):
            return None
        # First the heroes I am after, then ban the most dangerous of the others.
        moves = self._opponent_moves(*start, free)
        goal = moves and self._pairs(*moves[0][1:], free)
        if not goal:
            return None
        mine = fixed["ban"][:3]
        threat = self._threat(free, start[0], [], np.ones(len(LANES), bool))
        mine += [h for h in np.argsort(-threat, kind="stable") if h not in {*keep, *goal[0], *mine} and free[h]][:3 - len(mine)]
        free[mine] = False

        branches, value = [], 0.0
        moves = [(*move, pairs) for move in self._opponent_moves(*start, free) if (pairs := self._pairs(*move[1:], free))]
        if not moves:
            return None
        for p, own, foe, pairs in moves:
            branches.append({"p": round(p, 3), "foe": [self._name(h) for h in foe],
                             "answers": [self._answer(own, foe, pair, free) for pair in pairs]})
            value += p * (self.weight[[*own, *pairs[0]]].sum() - self.weight[foe].sum())
        # A red plan is named after what the opponent will most likely open with.
        bait = None if me == 0 else branches[0]["foe"][0]["hero"]
        value /= sum(branch["p"] for branch in branches) or 1
        _, own, foe, (aim, *_) = moves[0]
        backup = []
        for hero in aim:
            free[hero] = False
            if other := self._pairs(own, foe, free)[:1]:
                backup.append({"hero": self.heroes[hero], "risk": round(float(self.risk[hero]), 3), "heroes": [self.heroes[h] for h in other[0]]})
            free[hero] = True
        lanes = self._seated([*own, *aim])
        surprise = next((x for h, x in self.surprises if free[h] and h not in {*own, *foe, *aim} and self.lane[h] not in lanes), None)
        names = lambda found: [self.heroes[h] for h in found]
        # When the opening is likely to be banned, a good outcome is less likely; a bad one is not better for it.
        risk = float(self.risk[opening]) if me == 0 and opening not in fixed["take"] else 0.0
        return {"score": value * (1 - risk) if value > 0 else value, "bans": names(mine), "foe_bans": names(theirs),
                "first": names([opening])[0] if me == 0 else None, "bait": bait, "risk": round(risk, 3),
                "goal": names(aim), "branches": branches, "backup": backup, "surprise": surprise}

    def _opponent_moves(self, own, foe, free):
        """[(chance, my heroes, opponent heroes)] until my next two picks: one pick when I am red, two when blue."""
        lanes = np.ones((2, len(LANES)), bool)
        lanes[self.me, list(self._seated(own) or ())] = False
        wanted = self.fixed["foe"][:2 - self.me]
        out = []
        p = self._next(FIRST_PICK + 1 - self.me, own, [], free, lanes)
        first = wanted[:1] or [h for h in np.argsort(-p.sum(0), kind="stable")[:BRANCHES] if p[:, h].any()]
        # The bait of a plan is always worth a branch.
        first += [h for h in foe if h not in first and p[:, h].any() and not wanted]
        for h in first:
            theirs = [h]
            if self.me == 0:
                left, seats = free.copy(), lanes.copy()
                left[h] = False
                seats[1, p[:, h].argmax() if p[:, h].any() else self.usual_lane[h]] = False
                theirs += wanted[1:] or [int(self._next(FIRST_PICK + 2, own, [h], left, seats).sum(0).argmax())]
            # The same two heroes in the other order are the same scenario.
            same = next((move for move in out if {*move[2]} == {*theirs}), None)
            if same:
                same[0] += float(p[:, h].sum())
            else:
                out.append([float(p[:, h].sum()), own, theirs])
        return sorted(out, key=lambda move: -move[0])

    def _next(self, turn, own, foe, free, lanes):
        """Chances of the opponent's next pick, given the heroes of both teams."""
        left = free.copy()
        left[[*own, *foe, *(h for h in self.fixed["take"] if h not in own)]] = False
        react = REACTION * np.log(self.ref.lift[1 - self.me][own]).sum(0) if own else 0
        return self.sim.next(turn, left, lanes, react)

    def _seated(self, heroes):
        """The best lane for each of my heroes, or None when they do not fit together."""
        key = tuple(heroes)
        if key not in self.known_seats:
            options = [[(lane, self.ref.lanes[lane, h] + 0.01) for lane in np.flatnonzero(self.seats[:, h])] for h in heroes]
            fits = [seats for seats in product(*options) if len({lane for lane, _ in seats}) == len(seats)]
            best = max(fits, key=lambda seats: prod(share for _, share in seats), default=None)
            self.known_seats[key] = None if best is None else tuple(int(lane) for lane, _ in best)
        return self.known_seats[key]

    def _appeal(self, side, own, foe):
        """How attractive each hero is for a side: how often top teams end up with it in this position, and its win value."""
        most = sorted(foe, key=lambda h: -self.ref.presence[h])
        return np.log(self.ref.wanted(side, most, own)) + TASTE * self.weight

    def _pairs(self, own, foe, free):
        """My best two heroes to add, for up to ANSWERS different answers."""
        appeal = np.where(free, self._appeal(self.me, own, foe), -np.inf)
        appeal[[*own, *foe]] = -np.inf
        must = [h for h in self.fixed["take"] if np.isfinite(appeal[h])][:2]
        likely = [h for h in np.argsort(-appeal, kind="stable")[:14] if np.isfinite(appeal[h])]
        score = lambda pair: appeal[list(pair)].sum() + np.log(self.ref.mates[pair])
        found = sorted((pair for pair in combinations(dict.fromkeys([*must, *likely]), 2)
                        if set(must) <= {*pair} and self._seated([*own, *pair])), key=lambda pair: -score(pair))
        if not found:
            return []
        # The second answer should help when the first is not available, so it shares at most one hero.
        return [found[0], *[pair for pair in found[1:] if len({*pair} & {*found[0]}) < 2][:ANSWERS - 1]]

    def _threat(self, free, own, foe, open_lanes):
        """How much I want each hero gone: wanted by top teams on the other side and by this opponent, and valuable."""
        team = np.maximum(self.sim.role[1 - self.me] * self.theirs.sum(0), 1e-4)[open_lanes].sum(0)
        fits = open_lanes @ self.ref.lanes
        return np.where(free, 0.5 * (self._appeal(1 - self.me, foe, own) + np.log(team)) + 0.5 * TASTE * self.weight
                        + np.log(FILLED_ROLE + (1 - FILLED_ROLE) * fits), -np.inf)

    def _name(self, h):
        return {"hero": self.heroes[h], "lane": LANES[self.ref.lanes[:, h].argmax()]}

    def _answer(self, own, foe, pair, free):
        """My two picks with the facts behind them, and how the draft probably continues."""
        me, team = self.me, [*own, *pair]
        lanes = dict(zip(team, self._seated(team)))
        record = lambda table, a, b: [int(table[0, a, b]), int(table[1, a, b])]
        rival = max(foe, key=lambda h: self.ref.presence[h])
        left = free.copy()
        left[[*own, *foe]] = False
        open_lanes = np.ones((2, len(LANES)), bool)
        for h in foe:
            open_lanes[1 - me, self.theirs[:, h].argmax()] = False
        # What the opponent would do with these heroes if I left them.
        turn = FIRST_PICK + 3 + 2 * (1 - me)
        target = self._next(turn if ORDER[turn][1] != me else turn + 1, own, foe, left, open_lanes).sum(0)
        heroes = [{"hero": self.heroes[h], "lane": LANES[lanes[h]], "known": bool(self.mine[lanes[h], h] >= REALISTIC),
                   "rival": self.heroes[rival], "reply": [int(n) for n in self.replies[self.region][me, :, rival, h]],
                   "versus": record(self.records.versus, h, rival), "target": round(float(target[h]), 3)} for h in pair]
        points = POINTS * np.array([self.analyst.phase_weight[phase][team].sum() for phase in ("early", "late")])
        front = self.analyst.rubric[list(RUBRIC).index("frontline")]
        names = lambda found: [self.heroes[h] for h in found]
        return {
            "heroes": heroes, "together": record(self.records.together, *pair), "rare": bool(self.ref.mates[pair] < RARE),
            "team": names(team), "frontline": names([h for h in team if front[h] >= 2]),
            "magic": names([h for h in team if self.analyst.magic[h] > 0.5]),
            "phase": None if abs(points[1] - points[0]) < PHASE_POINTS else "late" if points[1] > points[0] else "early"}

    def _surprises(self, team, players):
        """[(hero, facts)]: valuable heroes my players know, but that the opponent will not expect."""
        everyone = np.arange(len(self.heroes))
        ready = np.array([self.habits.mastered(player) for player in players])[self.lane, everyone]
        reasons = np.array([self.ref.presence < OFF_META, self.habits.unused(team)])
        found = [h for h in np.argsort(-self.weight, kind="stable")
                 if self.weight[h] > 0 and ready[h] and self.mine[self.lane[h], h] and reasons[:, h].any()]
        return [(h, {"hero": self.heroes[h], "lane": LANES[self.lane[h]],
                     "why": [name for name, true in zip(("meta", "kebiasaan"), reasons[:, h]) if true]}) for h in found]

    def flow(self, results, me, plan=None, out=None, added=None, locked=None, region="semua"):
        """The whole draft turn by turn: what the opponent will most likely do, and how I answer.

        `plan` holds "how", "heroes", and "leave" of a single goal from `plan()`. `locked` is {turn: hero}, decided by
        a game plan or the user. Every turn assumes that the turns before it went as shown.
        """
        self = self._prepare(results, me, out or {}, added or {}, region)
        self.fixed = {"take": []}
        plan, locked = plan or {"how": "take", "heroes": [], "leave": []}, {n - 1: self.index[hero] for n, hero in (locked or {}).items()}
        heroes, leave = ([self.index[hero] for hero in plan[key]] for key in ("heroes", "leave"))
        ban, take = (heroes, []) if plan["how"] == "ban" else ([], heroes)
        free, lanes, steps = np.ones(len(self.heroes), bool), np.ones((2, len(LANES)), bool), []
        own, foe = [], []
        for turn, (kind, side) in enumerate(ORDER):
            pick, chosen = kind == "pick", locked.get(turn)
            fixed = chosen is not None and free[chosen]
            if side != me:
                p = self._next(turn, own, foe, free, lanes) if pick else self.sim.next(turn, free, lanes)
                facts = lambda h: {"p": round(float(p[:, h].sum()), 3)}
                options = [h for h in np.argsort(-p.sum(0), kind="stable")[:OPTIONS] if p[:, h].any()]
            else:
                facts = lambda h: {}
                # Nothing that this draft still needs later is banned now.
                options = self._my_picks(free, own, foe, take) if pick else self._my_bans(
                    free, own, foe, lanes[1 - me], ban, {*take, *leave, *(h for n, h in locked.items() if n > turn and ORDER[n][0] == "pick")})
            hero = chosen if fixed else options[0]
            lane = None
            if pick and side != me:
                lane = p[:, hero].argmax() if p[:, hero].any() else self._lane_for(hero, lanes[side])
                lanes[side, lane] = False
            steps.append({"turn": turn + 1, "kind": kind, "side": side, "hero": self.heroes[hero],
                          "lane": LANES[lane] if lane is not None else None, "locked": bool(fixed), "main": side == me and hero in heroes,
                          **facts(hero), "options": [{"hero": self.heroes[h], **facts(h)} for h in options]})
            free[hero] = False
            if pick:
                (own if side == me else foe).append(hero)
        # My lanes stay open until the end, because a flexible hero can still move.
        seats = dict(zip(own, self._seated(own) or self._any_seats(own)))
        for step in steps:
            if step["kind"] == "pick" and step["side"] == me:
                step["lane"] = LANES[seats[self.index[step["hero"]]]]
        return {"steps": steps, "first": self._first_moves(ban, take, leave)}

    def _lane_for(self, hero, open_lanes):
        """The open lane where the opponent would most likely play the hero."""
        chance = self.theirs[:, hero] + 1e-6 * (np.arange(len(LANES)) == self.usual_lane[hero])
        return int(np.where(open_lanes, chance, -1).argmax())

    def _any_seats(self, heroes):
        """Lanes for a set of heroes that the user forced together although they do not fit."""
        return max(permutations(range(len(LANES)), len(heroes)), key=lambda lanes: sum(self.ref.lanes[lane, h] for lane, h in zip(lanes, heroes)))

    def _my_picks(self, free, own, foe, take):
        """My next pick: the goal first, then the most attractive heroes that still fit."""
        appeal = np.where(free, self._appeal(self.me, own, foe), -np.inf)
        fits = lambda h: free[h] and self._seated([*own, h])
        order = [h for h in take if fits(h)]
        for h in np.argsort(-appeal, kind="stable"):
            if len(order) >= OPTIONS:
                break
            if h not in order and fits(h):
                order.append(h)
        # The user can force heroes that leave no lane for anyone else.
        return order or [int(appeal.argmax())]

    def _my_bans(self, free, own, foe, open_lanes, ban, keep):
        """My next ban: the goal first, then the biggest threat for the opponent's open lanes."""
        threat = self._threat(free, own, foe, open_lanes)
        threat[list(keep)] = -np.inf
        order = [h for h in ban if free[h]]
        return (order + [h for h in np.argsort(-threat, kind="stable")[:OPTIONS] if h not in order])[:OPTIONS]

    def _first_moves(self, ban, take, leave):
        """Chance of each hero in the opponent's first ban phase and in its first pick turns, over all simulated drafts."""
        foe = 1 - self.me
        owner, banned, gone = self.sim.run(self.me, leave=leave, ban=ban, take=[(h, self.lane[h]) for h in take])
        first = [6] if foe == 0 else [7, 8]
        return {"bans": self._top(((gone < FIRST_PICK) & (banned == foe + 1)).mean(0)),
                "picks": self._top((np.isin(gone, first) & (owner == foe + 1)).mean(0))}

    def _top(self, p, count=5):
        return [{"hero": self.heroes[h], "p": round(float(p[h]), 3)} for h in np.argsort(-p, kind="stable")[:count] if p[h] > 0]


# ---------- evaluation ----------

def ban_chances(games, heroes, fitted, since, until):
    """Ban chances (game, team, hero) for an empty draft."""
    x, candidates, base = [], [], []
    for _, _, draft, _, _ in model.draft_states(games, heroes, since, until, {"draft kosong": (0, 0)}):
        features, p = draft.ban()
        c = model.top_candidates(p, model.BAN_CANDIDATES)
        x.append(features[c])
        candidates.append(c)
        base.append(np.zeros(len(heroes)))
    p = np.array(base)
    np.put_along_axis(p, np.array(candidates), model.share_out(model.score(fitted, np.array(x)), 5), -1)
    return p.reshape(-1, 2, len(heroes))


def signals(matches, heroes):
    """How much more each strategy was used by team 1 than by team 2, from what was known before the match day."""
    m, size = matches, len(heroes)
    index = {hero: i for i, hero in enumerate(heroes)}
    column = lambda name: [m.games[[f"t{t}_{part}" for part in name]] for t in (1, 2)]
    banned = [[[index[hero] for hero in row if hero] for row in frame.to_numpy()]
              for frame in column([f"ban{i}" for i in range(1, 6)])]
    players = [frame.to_numpy() for frame in column([f"{lane}_player" for lane in LANES])]
    weight = np.zeros((len(m.won), size))
    for rows, coef in monthly_fits(m, m.plain()):
        weight[rows] = coef[2:] * HERO_SCALE

    out = {kind: np.zeros(len(m.won)) for kind in (*EVIDENCE, "off meta", "unused")}
    both = np.zeros(len(m.won), bool)
    lanes, presence, total, last = np.zeros((size, len(LANES))), np.zeros(size), 0.0, None
    habits, recent = defaultdict(lambda: np.zeros(size)), defaultdict(lambda: deque(maxlen=UNUSED_GAMES))
    teams = [m.games[f"team{t}"].to_numpy() for t in (1, 2)]
    for day, rows in sorted(m.games.groupby("date").indices.items()):
        age = (pd.Timestamp(day) - pd.Timestamp(last or day)).days
        presence, total, lanes, last = presence * 0.5 ** (age / 10), total * 0.5 ** (age / 10), lanes * 0.5 ** (age / 30), day
        contested = presence / max(total, 1) >= CONTESTED
        off_meta = presence / max(total, 1) < OFF_META
        top = np.isin(np.arange(size), np.argsort(-presence, kind="stable")[:10])
        played = lanes.sum(1)
        flexible = ((lanes >= 0.2 * played[:, None]).sum(1) >= 2) & (played >= 8)
        for i in rows:
            mine = [m.picks[t][i] for t in (0, 1)]
            both[i] = all(contested[picks].any() for picks in mine)
            for t, sign in ((0, 1), (1, -1)):
                out["get"][i] += sign * (weight[i] * contested)[mine[t]].sum()
                out["flex"][i] += sign * flexible[mine[t]].sum()
                out["meta"][i] += sign * (weight[i] * top)[mine[t]].sum()
                # Surprises: valuable heroes that the player knows, but that are rare now or new for this team.
                safe = [h for p, h in zip(players[t][i], mine[t]) if p and habits[p][h] >= MASTERED and weight[i][h] > 0]
                out["off meta"][i] += sign * off_meta[safe].sum()
                out["unused"][i] += sign * (~np.isin(safe, list(recent[teams[t][i]]))).sum()
                # How much the opposing players rely on the heroes this team banned.
                out["deny"][i] += sign * sum(habits[p][banned[t][i]].sum() / habits[p].sum()
                                             for p in players[1 - t][i] if p and habits[p].sum() >= 15)
        for i in rows:
            total += 1
            for t in (0, 1):
                presence[[*m.picks[t][i], *banned[t][i]]] += 1
                lanes[m.picks[t][i], np.arange(len(LANES))] += 1
                recent[teams[t][i]].append(m.picks[t][i])
                for player, hero in zip(players[t][i], m.picks[t][i]):
                    if player:
                        habits[player] *= HABIT_DECAY
                        habits[player][hero] += 1
    out["trade"] = np.where(both, out["get"], 0)
    return out, both


def reality(games, heroes, pick_model, ban_model, since, until):
    """Simulated chances and what happened, one row per game, side, and contested hero the side did not ban in phase 1.

    Also returns how many real bans were among the five most likely ones of the simulation, per ban phase, and how many
    real picks were among five guesses once the most contested hero of the other team is known.
    """
    keys, chances = lane_chances(games, heroes, pick_model, since, until)
    bans = ban_chances(games, heroes, ban_model, since, until)
    index = {hero: i for i, hero in enumerate(heroes)}
    lookup = {(game["page"], game["match"], game["game"]): game for game in games.to_dict("records")}
    shares = first_shares(games, heroes, {lookup[key]["date"] for key in keys})
    drafts, (group, *_) = Drafts(games, heroes), regions(games).values()
    day_of = {key: np.datetime64(lookup[key]["date"]) for key in keys}
    references = {day: Reference(drafts, rows) for day in {*day_of.values()} if (rows := group & (drafts.day < day)).any()}
    out, hits = [], []
    for key, picks, ban in zip(keys, chances[:, 0], bans):
        game = lookup[key]
        sides = [1, 2] if game["side1"] == "blue" else [2, 1]
        order = [t - 1 for t in sides]
        sim = Simulation(picks[order], ban[order], shares[game["date"]], runs=200)
        owner, banned, gone = sim.run()
        early = gone < 6
        real_ban = [{index[h] for i in (1, 2, 3) if (h := game[f"t{t}_ban{i}"])} for t in sides]
        real_pick = [{index[game[f"t{t}_{lane}"]] for lane in LANES} for t in sides]
        for t, side in zip(sides, (1, 2)):
            for phase, turns, slots in (("ban 1-3", range(0, 6), (1, 2, 3)), ("ban 4-5", range(12, 16), (4, 5))):
                likely = np.argsort(-(np.isin(gone, turns) & (banned == side)).mean(0), kind="stable")[:5]
                actual = [index[h] for i in slots if (h := game[f"t{t}_ban{i}"])]
                hits.append((phase, len(actual), np.isin(actual, likely).sum()))
        gone_for_all = [index[h] for t in (1, 2) for i in range(1, 6) if (h := game[f"t{t}_ban{i}"])]
        for me in (0, 1) if (ref := references.get(day_of[key])) else ():
            foe, mine = list(real_pick[1 - me]), list(real_pick[me])
            rival = max(foe, key=lambda h: ref.presence[h])
            usual = picks[order[me]].sum(0) / np.clip(1 - ban.sum(0) - picks[order[1 - me]].sum(0), 0.05, 1)
            usual[[*gone_for_all, *foe]] = 0
            for name, score in (("pick, kebiasaan tim", usual), ("pick, ditambah balasan PH/ID", usual * ref.lift[me][rival] ** REACTION)):
                hits.append((name, 5, np.isin(mine, np.argsort(-score, kind="stable")[:5]).sum()))
        for h in np.flatnonzero(sim.contest >= CONTESTED):
            for me in (0, 1):
                free = ~(early[:, h] & (banned[:, h] == me + 1))
                if h in real_ban[me] or free.sum() < 20:
                    continue
                out.append(("biru" if me == 0 else "merah", (early[:, h] & free).sum() / free.sum(), h in real_ban[1 - me],
                            (owner[:, h] == me + 1).sum() / free.sum(), h in real_pick[me]))
    hits = pd.DataFrame(hits, columns=["langkah", "asli", "tertebak"]).groupby("langkah").sum()
    return pd.DataFrame(out, columns=["side", "p_ban", "ban", "p_dapat", "dapat"]), hits.assign(porsi=(hits.tertebak / hits.asli).round(3))


def evaluate(games, heroes, pick_model, ban_model, since, until):
    """Do the simulated chances come true, and do teams that use a strategy win more than their strength predicts?"""
    games = games.reset_index(drop=True)
    real, hits = reality(games, heroes, pick_model, ban_model, since, until)
    tables = []
    for p, happened, edges in (("p_ban", "ban", (0, 0.1, 0.2, 0.3, 0.5, 0.7, 1)), ("p_dapat", "dapat", (0, 0.1, 0.2, 0.3, 0.4, 1))):
        groups = real.groupby(pd.cut(real[p], edges, include_lowest=True), observed=True)
        tables.append(groups.agg(kasus=(p, "size"), simulasi=(p, "mean"), terjadi=(happened, "mean")).round(3))

    m = Matches(games, heroes)
    test, past = (m.games.date >= since) & (m.games.date < until), (m.games.date < since).to_numpy()
    plain = m.plain()[:, :2]
    team = forward(m, plain)
    used, both = signals(m, heroes)
    table = {}
    for kind, name in (("get", "dapatkan hero"), ("trade", "tukar hero kuat"), ("deny", "deny dan target ban"), ("flex", "flex pick"),
                       ("meta", "tukar hero meta"), ("off meta", "kejutan di luar meta"), ("unused", "kejutan di luar kebiasaan")):
        score = 0.3 * used[kind] / (used[kind][past].std() or 1)
        rows = test.to_numpy() & (both | (kind != "trade"))
        table[name] = compare(m, forward(m, np.column_stack([plain, score])), team, rows)
    return pd.DataFrame(table).T, *tables, hits
