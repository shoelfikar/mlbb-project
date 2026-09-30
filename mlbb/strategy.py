"""Pre-match draft strategies: simulate the draft many times, with and without a plan, and compare.

Liquipedia does not record the pick order. The simulation assumes the tournament turn order and that contested
heroes are picked first; `evaluate` checks the outcome (who ends up with a hero) against real drafts.
"""

from collections import defaultdict
from copy import copy
from itertools import combinations

import numpy as np
import pandas as pd

from mlbb import model
from mlbb.analysis import HERO_SCALE, Matches, compare, forward, monthly_fits
from mlbb.heroes import LANES
from mlbb.recommend import POINTS, REALISTIC, ban_gains, lane_chances, pick_gains

# Turn order, 0 = blue (first pick). The same order as ORDER on the draft board.
ORDER = ([("ban1", t) for t in (0, 1, 0, 1, 0, 1)] + [("pick", t) for t in (0, 1, 1, 0, 0, 1)]
         + [("ban2", t) for t in (1, 0, 1, 0)] + [("pick", t) for t in (1, 0, 0, 1)])
RUNS = 400
# Chosen on the validation data: how strongly contested heroes go first, and how much a ban chance
# rises when the other team leaves the hero open.
URGENCY = 8
BAN_ROLLOVER = 0.5
# A hero counts as contested from this many expected picks and bans per game.
CONTESTED = 0.5
# Pick chance given to a hero that the user adds to a player's pool: that of a regular alternative.
ADDED = 0.1
# Leaving a second hero open must raise the chance by at least this much to be worth mentioning.
DISTRACTION = 0.03
# Result of `evaluate` on the validation and test data; "data" needs proof on both.
EVIDENCE = {"get": "data", "trade": "bukti lemah", "deny": "bukti lemah", "flex": "bukti lemah"}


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
        with np.errstate(divide="ignore"):
            # Pre-match chances include "it was gone"; here we need the chance while the hero is still open.
            chance = picks / np.clip(1 - taken - wanted[::-1, None], 0.05, 1)
            self.want = np.log(chance) + rng.gumbel(size=(runs, 2, len(LANES), size))
            phase = np.stack([bans * first, bans * (1 - first)])
            phase *= np.array([3, 2])[:, None, None] / np.maximum(phase.sum(-1, keepdims=True), 1e-9)
            phase[0] /= 1 - BAN_ROLLOVER * np.minimum(phase[0, ::-1], 0.9)
            phase[1] /= np.clip(1 - phase[0].sum(0) - 0.6 * wanted.sum(0), 0.05, 1)
            rate = np.log(-np.log1p(-np.clip(phase, 0, 0.99)))
            self.ban = rate + rng.gumbel(size=(runs, 2, 2, size))
        self.lane_luck = rng.gumbel(size=(runs, len(ORDER), len(LANES)))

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
                if mine:
                    score[:, list(leave)] = -np.inf
                hero = score.argmax(1)
                for h in reversed(ban if mine else ()):
                    hero = np.where(free[:, h], h, hero)
                banned[rows, hero] = side + 1
            else:
                allowed = free.copy()
                if mine:
                    allowed[:, list(skip)] = False
                best = np.where(allowed[:, None], self.want[:, side], -np.inf).argmax(-1)
                lane = np.where(lanes[:, side], URGENCY * self.contest[best] + self.lane_luck[:, turn], -np.inf).argmax(1)
                hero = best[rows, lane]
                for h, wanted in reversed(take if mine else ()):
                    possible = free[:, h] & lanes[:, side, wanted]
                    hero, lane = np.where(possible, h, hero), np.where(possible, wanted, lane)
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
        # Lane where each hero is usually played, for heroes that a team hardly ever uses.
        self.usual_lane = np.array([pd.concat([games[f"t{t}_{lane}"] for t in (1, 2)]).value_counts().reindex(heroes, fill_value=0)
                                    for lane in LANES]).argmax(0)

    def _array(self, chances):
        return np.array([chances.get(hero, 0.0) for hero in self.heroes])

    def plan(self, results, me, out=None, added=None, goal=None):
        """Strategies for side `me` (0 blue, 1 red), most promising first.

        `results` are the pre-match predictions of both teams, `out` and `added` are {lane: heroes} changes to my
        hero pool, and `goal` is ("get" or "deny", hero) to work out one goal instead of proposing strategies.
        """
        # The server answers requests in parallel, so each one works on its own copy.
        return copy(self)._plan(results, me, out or {}, added or {}, goal)

    def _plan(self, results, me, out, added, goal):
        picks = np.array([[self._array(result["picks"][lane]) for lane in LANES] for result in results])
        bans = np.array([self._array(result["bans"]) for result in results])
        pool = [[self.heroes[h] for h in np.argsort(-row, kind="stable") if row[h] >= REALISTIC] for row in picks[me]]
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
        found = self._goal(*goal) if goal else self._proposals()
        found.sort(key=lambda plan: -plan["points"])
        return {"pool": dict(zip(LANES, pool)), "plans": found}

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

    def _describe(self, kind, heroes, run, done, leave=(), ban=(), take=()):
        value = lambda owner: ((owner == self.me + 1) @ self.weight - (owner == 2 - self.me) @ self.weight).mean()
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
            "points": round(float(POINTS * (value(run[0]) - value(self.usual[0]))), 1), "evidence": EVIDENCE[kind],
            "leave": names(leave), "turns": self._turns(ban, take, leave), "backup": backup}

    def _turns(self, ban, take, leave):
        """My ten turns. Turns the strategy does not need are filled with the recommendations."""
        used = {*ban, *take, *leave}
        advice = ban_gains(self.theirs, self.weight)
        spare = iter([h for h in np.argsort(-advice, kind="stable") if advice[h] > 0 and h not in used][:5 - len(ban)])
        bans = [(h, True) for h in ban] + [(h, False) for h in spare]
        used |= {h for h, _ in bans}
        # Two of my lanes can be meant for the same plan; the second hero then has to wait for a free lane.
        lanes = {}
        for h in take:
            lanes.setdefault(int(self.lane[h]), h)
        picks = [(h, lane, True) for lane, h in lanes.items()]
        rest = []
        for lane in set(range(len(LANES))) - set(lanes):
            h = next((h for h in np.argsort(-self.gains[lane], kind="stable") if h not in used and np.isfinite(self.gains[lane, h])), None)
            used.add(h)
            rest.append((h, lane, False))
        picks += sorted(rest, key=lambda item: -self.sim.contest[item[0]] if item[0] is not None else 0)
        steps = {"ban": iter([(h, None, main) for h, main in bans]), "pick": iter(picks)}
        out = []
        for turn, (kind, side) in enumerate(ORDER, 1):
            if side == self.me:
                h, lane, main = next(steps[kind.rstrip("12")], (None, None, False))
                out.append({"turn": turn, "kind": kind, "hero": None if h is None else self.heroes[h],
                            "lane": None if lane is None else LANES[lane], "main": main})
        return out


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

    out = {kind: np.zeros(len(m.won)) for kind in EVIDENCE}
    both = np.zeros(len(m.won), bool)
    lanes, presence, total, last = np.zeros((size, len(LANES))), np.zeros(size), 0.0, None
    habits = defaultdict(lambda: np.zeros(size))
    for day, rows in sorted(m.games.groupby("date").indices.items()):
        age = (pd.Timestamp(day) - pd.Timestamp(last or day)).days
        presence, total, lanes, last = presence * 0.5 ** (age / 10), total * 0.5 ** (age / 10), lanes * 0.5 ** (age / 30), day
        contested = presence / max(total, 1) >= CONTESTED
        played = lanes.sum(1)
        flexible = ((lanes >= 0.2 * played[:, None]).sum(1) >= 2) & (played >= 8)
        for i in rows:
            mine = [m.picks[t][i] for t in (0, 1)]
            both[i] = all(contested[picks].any() for picks in mine)
            for t, sign in ((0, 1), (1, -1)):
                out["get"][i] += sign * (weight[i] * contested)[mine[t]].sum()
                out["flex"][i] += sign * flexible[mine[t]].sum()
                # How much the opposing players rely on the heroes this team banned.
                out["deny"][i] += sign * sum(habits[p][banned[t][i]].sum() / habits[p].sum()
                                             for p in players[1 - t][i] if p and habits[p].sum() >= 15)
        for i in rows:
            total += 1
            for t in (0, 1):
                presence[[*m.picks[t][i], *banned[t][i]]] += 1
                lanes[m.picks[t][i], np.arange(len(LANES))] += 1
                for player, hero in zip(players[t][i], m.picks[t][i]):
                    if player:
                        habits[player] *= 0.97
                        habits[player][hero] += 1
    out["trade"] = np.where(both, out["get"], 0)
    return out, both


def reality(games, heroes, pick_model, ban_model, since, until):
    """One row per game, side, and contested hero the side did not ban in phase 1: simulated chances and what happened."""
    keys, chances = lane_chances(games, heroes, pick_model, since, until)
    bans = ban_chances(games, heroes, ban_model, since, until)
    index = {hero: i for i, hero in enumerate(heroes)}
    lookup = {(game["page"], game["match"], game["game"]): game for game in games.to_dict("records")}
    shares = first_shares(games, heroes, {lookup[key]["date"] for key in keys})
    out = []
    for key, picks, ban in zip(keys, chances[:, 0], bans):
        game = lookup[key]
        sides = [1, 2] if game["side1"] == "blue" else [2, 1]
        order = [t - 1 for t in sides]
        sim = Simulation(picks[order], ban[order], shares[game["date"]], runs=200)
        owner, banned, gone = sim.run()
        early = gone < 6
        real_ban = [{index[h] for i in (1, 2, 3) if (h := game[f"t{t}_ban{i}"])} for t in sides]
        real_pick = [{index[game[f"t{t}_{lane}"]] for lane in LANES} for t in sides]
        for h in np.flatnonzero(sim.contest >= CONTESTED):
            for me in (0, 1):
                free = ~(early[:, h] & (banned[:, h] == me + 1))
                if h in real_ban[me] or free.sum() < 20:
                    continue
                out.append(("biru" if me == 0 else "merah", (early[:, h] & free).sum() / free.sum(), h in real_ban[1 - me],
                            (owner[:, h] == me + 1).sum() / free.sum(), h in real_pick[me]))
    return pd.DataFrame(out, columns=["side", "p_ban", "ban", "p_dapat", "dapat"])


def evaluate(games, heroes, pick_model, ban_model, since, until):
    """Do the simulated chances come true, and do teams that use a strategy win more than their strength predicts?"""
    games = games.reset_index(drop=True)
    real = reality(games, heroes, pick_model, ban_model, since, until)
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
    for kind, name in (("get", "dapatkan hero"), ("trade", "tukar hero kuat"), ("deny", "deny dan target ban"), ("flex", "flex pick")):
        score = 0.3 * used[kind] / (used[kind][past].std() or 1)
        rows = test.to_numpy() & (both | (kind != "trade"))
        table[name] = compare(m, forward(m, np.column_stack([plain, score])), team, rows)
    return pd.DataFrame(table).T, *tables
