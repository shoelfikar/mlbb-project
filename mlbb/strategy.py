"""Pre-match draft strategies: simulate the draft many times, with and without a plan, and compare.

Liquipedia does not record the pick order. The simulation assumes the tournament turn order and that contested
heroes are picked first; `evaluate` checks the outcome (who ends up with a hero) against real drafts.
"""

from collections import defaultdict, deque
from copy import copy
from itertools import combinations

import numpy as np
import pandas as pd

from mlbb import model
from mlbb.analysis import HERO_SCALE, Matches, compare, forward, monthly_fits
from mlbb.heroes import LANES
from mlbb.meta import HABIT_DECAY, MASTERED, OFF_META, UNUSED_GAMES, Meta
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

    def _pick(self, turn, side, free, open_lanes):
        """(hero, lane) per run: the favorite of each open lane, then the lane whose hero is contested most."""
        best = np.where(free[:, None], self.want[:, side], -np.inf).argmax(-1)
        lane = np.where(open_lanes, URGENCY * self.contest[best] + self.lane_luck[:, turn], -np.inf).argmax(1)
        return best[np.arange(len(best)), lane], lane

    def next(self, turn, free, lanes):
        """Chances (lane, hero) of the next move, given the heroes and lanes still open; bans use a single row."""
        kind, side = ORDER[turn]
        if kind != "pick":
            rate = self.ban_rate[int(kind == "ban2"), side]
            if kind == "ban2":
                rate = rate + self.role_weight(side, lanes[1 - side])
            p = np.where(free, np.exp(rate), 0)[None]
            return p / p.sum()
        hero, lane = self._pick(turn, side, free[None], lanes[side][None])
        p = np.zeros(self.want.shape[2:])
        np.add.at(p, (lane, hero), 1 / len(hero))
        return p

    def run(self, me=0, leave=(), skip=(), ban=(), take=(), spared=(), foe=None):
        """Side `me` follows a plan: heroes it will not ban, will not pick, bans first, and (hero, lane) picks in order.

        For a what-if, nobody bans the `spared` heroes, and the opponent opens its picks with `foe` (hero, lane).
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
                score[:, [*spared, *(leave if mine else ())]] = -np.inf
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
                if foe and not mine and lanes[0, side].all():
                    possible = free[:, foe[0]]
                    hero, lane = np.where(possible, foe[0], hero), np.where(possible, foe[1], lane)
                owner[rows, hero] = side + 1
                lanes[rows, side, lane] = False
            gone[rows, hero] = turn
        return owner, banned, gone


class Strategist:
    def __init__(self, games, heroes, weight):
        self.heroes, self.weight = heroes, weight
        self.index = {hero: i for i, hero in enumerate(heroes)}
        tomorrow = str((pd.Timestamp(games.date.max()) + pd.Timedelta(days=1)).date())
        self.first = first_shares(games, heroes, [tomorrow])[tomorrow]
        self.meta = Meta(games, heroes)
        # Lane where each hero is usually played, for heroes that a team hardly ever uses.
        self.usual_lane = np.array([pd.concat([games[f"t{t}_{lane}"] for t in (1, 2)]).value_counts().reindex(heroes, fill_value=0)
                                    for lane in LANES]).argmax(0)

    def _array(self, chances):
        return np.array([chances.get(hero, 0.0) for hero in self.heroes])

    def plan(self, results, me, out=None, added=None, goal=None, lineup=None, priority=None):
        """Strategies for side `me` (0 blue, 1 red), most promising first.

        `results` are the pre-match predictions of both teams, `out` and `added` are {lane: heroes} changes to my
        hero pool, and `goal` is ("get" or "deny", hero) to work out one goal instead of proposing strategies.
        `lineup` is (my team, my players) to find surprises, `priority` the {"out", "added"} changes to the meta list.
        """
        ready = self._prepare(results, me, out or {}, added or {})
        found = ready._goal(*goal) if goal else ready._proposals()
        return {"pool": ready.pool, "plans": sorted(found, key=lambda plan: -plan["points"]),
                "meta": None if goal else ready._meta(*(lineup or ("", [""] * len(LANES))), **(priority or {}))}

    def _prepare(self, results, me, out, added):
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

    def _meta(self, team, players, out=(), added=()):
        """For every priority hero: what to answer when the opponent opens with it, or what to add when I do."""
        meta, everyone = self.meta, np.arange(len(self.heroes))
        # Every lane has a realistic hero, so its best gain shows the value of the usual choice.
        best = self.gains.argmax(1)
        gain = self.weight - (self.weight[best] - self.gains[np.arange(len(LANES)), best])[self.lane]
        chance = self.mine[self.lane, everyone]
        reasons = np.array([meta.presence < OFF_META, meta.unused(team)])
        ready = np.array([meta.mastered(player) for player in players])[self.lane, everyone]
        order = [h for h in np.argsort(-gain, kind="stable") if gain[h] > 0 and chance[h]]
        surprises = [h for h in order if ready[h] and reasons[:, h].any()][:6]
        regular = [h for h in order if chance[h] >= REALISTIC][:7]
        why = lambda h: [name for name, true in zip(("meta", "kebiasaan"), reasons[:, h]) if true] if h in surprises else []
        info = lambda h: {"hero": self.heroes[h], "lane": LANES[self.lane[h]], "points": round(float(POINTS * gain[h]), 1), "why": why(h)}

        rows = []
        for hero in meta.priority(*([self.index[name] for name in names] for names in (out, added))):
            gone = self.sim.run(self.me, leave=[hero], skip=[hero])
            is_open = gone[2][:, hero] >= FIRST_PICK
            lane = self.lane[hero] if self.me == 0 else self.theirs[:, hero].argmax()
            row = {"hero": self.heroes[hero], "lane": LANES[lane], "pick": round(float(meta.pick[hero]), 3),
                   "ban": round(float(meta.ban[hero]), 3), "open": round(float(is_open.mean()), 3),
                   "ban_points": None, "options": []}
            if self.me == 0:
                row["playable"] = bool(chance[hero] >= REALISTIC)
                take, foe = [(hero, lane)], None
                owner, _, turn = self.sim.run(0, leave=[hero], take=take, spared=[hero])
                row["replies"] = self._top(((owner == 2) & np.isin(turn, (FIRST_PICK + 1, FIRST_PICK + 2))).mean(0), 3)
            else:
                row["playable"] = True
                take, foe = [], (hero, lane)
                row["taken"] = round(float((gone[2][is_open, hero] == FIRST_PICK).mean()), 3) if is_open.any() else 0.0
            used = {self.lane[hero]} if self.me == 0 else set()
            fits = lambda pair: hero not in pair and len({*used, *self.lane[list(pair)]}) == len(used) + 2
            ranked = lambda pairs, n: sorted(filter(fits, pairs), key=lambda pair: -gain[list(pair)].sum())[:n]
            pairs = ranked(combinations(regular, 2), 6)
            pairs += [pair for pair in ranked([(s, r) for s in surprises[:4] for r in regular if r != s], 3)
                      if set(pair) not in map(set, pairs)]
            for pair in pairs if row["playable"] else ():
                goal = [h for h, _ in take] + list(pair)
                run = self.sim.run(self.me, leave=[hero, *pair], take=take + [(h, self.lane[h]) for h in pair], spared=[hero], foe=foe)
                plan = self._describe("meta", goal, run, lambda owner: (owner[:, goal] == self.me + 1).all(1), leave=[hero, *pair], take=goal)
                row["options"].append(plan | {"foe": self.heroes[hero] if foe else None, "pair": [info(h) for h in pair],
                                              "surprise": meta.rare(*pair) or any(map(why, pair))})
            row["options"].sort(key=lambda plan: -plan["points"])
            if row["options"]:
                # Banning the hero and still going for the same two heroes, so that only the ban differs.
                pair = [self.index[x["hero"]] for x in row["options"][0]["pair"]]
                row["ban_points"] = self._points(self.sim.run(self.me, ban=[hero], leave=pair, take=[(h, self.lane[h]) for h in pair]))
            # The two best answers, and the best one the opponent will not expect.
            best, rest = row["options"][:2], sorted(row["options"][2:], key=lambda plan: not any(x["why"] for x in plan["pair"]))
            known = any(x["why"] for plan in best for x in plan["pair"])
            row["options"] = best + ([] if known else [plan for plan in rest if plan["surprise"]][:1])
            rows.append(row)
        return {"rows": rows, "surprises": [info(h) for h in surprises]}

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

    def flow(self, results, me, plan, out=None, added=None, locked=None):
        """The whole draft turn by turn: what the opponent will most likely do, and how my plan answers.

        `plan` holds "how", "heroes", "leave", and "foe" from `plan()`. A meta trade also has "spared": the heroes
        that nobody bans in this scenario. `locked` is {turn: hero} for turns the user decided. Every turn assumes that the turns before it went as shown.
        """
        self = self._prepare(results, me, out or {}, added or {})
        heroes, leave = ([self.index[hero] for hero in plan[key]] for key in ("heroes", "leave"))
        spared, foe = [self.index[hero] for hero in plan.get("spared", ())], self.index.get(plan.get("foe"))
        ban, take = (heroes, []) if plan["how"] == "ban" else ([], heroes)
        free, lanes, steps = np.ones(len(self.heroes), bool), np.ones((2, len(LANES)), bool), []
        for turn, (kind, side) in enumerate(ORDER):
            if side != me:
                can = free.copy()
                if kind != "pick":
                    can[spared] = False
                p = self.sim.next(turn, can, lanes)
                chance = lambda h: {"p": round(float(p[:, h].sum()), 3)}
                options = [(h, p[:, h].argmax(), chance(h)) for h in np.argsort(-p.sum(0), kind="stable")[:OPTIONS] if p[:, h].any()]
                if foe is not None and kind == "pick" and lanes[side].all() and free[foe]:
                    options = [(foe, self.theirs[:, foe].argmax(), chance(foe) | {"scenario": True}), *(o for o in options if o[0] != foe)]
            elif kind == "pick":
                options = self._my_picks(free, lanes[me], take)
            else:
                options = self._my_bans(free, lanes[1 - me], ban, {*take, *leave})
            chosen = self.index.get((locked or {}).get(turn + 1))
            fixed = chosen is not None and free[chosen]
            if fixed:
                known = [option for option in options if option[0] == chosen]
                hero, lane, facts = known[0] if known else (chosen, self._lane_for(chosen, side, lanes[side]), {} if side == me else chance(chosen))
            else:
                hero, lane, facts = options[0]
            pick = kind == "pick"
            steps.append({"turn": turn + 1, "kind": kind, "side": side, "hero": self.heroes[hero],
                          "lane": LANES[lane] if pick else None, "locked": bool(fixed), "main": side == me and hero in heroes,
                          **facts, "options": [{"hero": self.heroes[h], "lane": LANES[l] if pick else None, **more}
                                               for h, l, more in options]})
            free[hero] = False
            if pick:
                lanes[side, lane] = False
        return {"steps": steps, "first": self._first_moves(ban, take, leave)}

    def _lane_for(self, hero, side, open_lanes):
        """The open lane where this side would most likely play the hero."""
        chance = (self.mine if side == self.me else self.theirs)[:, hero] + 1e-6 * (np.arange(len(LANES)) == self.usual_lane[hero])
        return int(np.where(open_lanes, chance, -1).argmax())

    def _my_picks(self, free, open_lanes, take):
        """My next pick: the plan first, then the best hero per open lane, most contested hero first."""
        chance = self.mine * free
        gains = pick_gains(chance / np.maximum(chance.sum(-1, keepdims=True), 1e-9), self.weight)
        # Without a realistic hero left in a lane, fall back to the most likely one.
        score = np.where(np.isfinite(gains).any(-1, keepdims=True), gains, chance)
        points = lambda h, lane: {"points": round(float(POINTS * gains[lane, h]), 1)} if np.isfinite(gains[lane, h]) else {}
        plan = [(h, self.lane[h]) for h in take if chance[self.lane[h], h] and open_lanes[self.lane[h]]]
        best = [(score[lane].argmax(), lane) for lane in np.flatnonzero(open_lanes)]
        best = plan + sorted((item for item in best if item not in plan), key=lambda item: -self.sim.contest[item[0]])
        # When few lanes are left, fill up with other heroes for the lane of the first choice.
        lane = best[0][1]
        best += [(h, lane) for h in np.argsort(-gains[lane], kind="stable")[:OPTIONS + 1] if np.isfinite(gains[lane, h]) and (h, lane) not in best]
        return [(h, lane, points(h, lane)) for h, lane in best[:OPTIONS]]

    def _my_bans(self, free, open_lanes, ban, leave):
        """My next ban: the plan first, then what hurts the opponent's open lanes most."""
        chance = (self.theirs * free)[open_lanes]
        value = ban_gains(chance / np.maximum(chance.sum(-1, keepdims=True), 1e-9), self.weight)
        value[~free] = -np.inf
        value[list(leave)] = -np.inf
        order = [h for h in ban if free[h]]
        order += [h for h in np.argsort(-value, kind="stable")[:OPTIONS] if h not in order]
        return [(h, None, {"points": round(float(POINTS * value[h]), 1)}) for h in order[:OPTIONS]]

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

    Also returns, per ban phase, how many real bans were among the five most likely ones of the simulation.
    """
    keys, chances = lane_chances(games, heroes, pick_model, since, until)
    bans = ban_chances(games, heroes, ban_model, since, until)
    index = {hero: i for i, hero in enumerate(heroes)}
    lookup = {(game["page"], game["match"], game["game"]): game for game in games.to_dict("records")}
    shares = first_shares(games, heroes, {lookup[key]["date"] for key in keys})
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
        for h in np.flatnonzero(sim.contest >= CONTESTED):
            for me in (0, 1):
                free = ~(early[:, h] & (banned[:, h] == me + 1))
                if h in real_ban[me] or free.sum() < 20:
                    continue
                out.append(("biru" if me == 0 else "merah", (early[:, h] & free).sum() / free.sum(), h in real_ban[1 - me],
                            (owner[:, h] == me + 1).sum() / free.sum(), h in real_pick[me]))
    hits = pd.DataFrame(hits, columns=["fase", "ban", "tertebak"]).groupby("fase").sum()
    return pd.DataFrame(out, columns=["side", "p_ban", "ban", "p_dapat", "dapat"]), hits.assign(porsi=(hits.tertebak / hits.ban).round(3))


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
