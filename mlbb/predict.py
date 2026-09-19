"""Ubah kondisi draft menjadi persentase pick per role dan ban untuk kedua tim."""

from datetime import date

import joblib
import pandas as pd

from mlbb import model
from mlbb.features import DraftFeatures, History, Side
from mlbb.heroes import LANES
from mlbb.parse import GAMES


class Predictor:
    def __init__(self, bundle=None, games=None):
        self.bundle = joblib.load(model.MODEL) if bundle is None else bundle
        games = pd.read_csv(GAMES, keep_default_na=False) if games is None else games
        self.heroes = self.bundle["heroes"]
        self.histories = [History(self.heroes, h) for h in model.HALF_LIVES]
        for game in games.to_dict("records"):
            for history in self.histories:
                history.add(game)

    def side(self, team, coach, players, blue, picks=None, bans=(), previous=()):
        """`picks` lane -> hero; `previous` berisi (lima pick urut lane, ban, menang) per game di seri ini."""
        index = self.histories[0].index
        return Side(team, coach, list(players), blue,
                    {LANES.index(lane): index[hero] for lane, hero in (picks or {}).items()},
                    [index[h] for h in bans],
                    [([index[h] for h in p], [index[h] for h in b], won) for p, b, won in previous])

    def predict(self, me, foe, day=None):
        """Peluang untuk tim `me`: {"picks": {lane: {hero: p}}, "bans": {hero: p}}, urut dari yang tertinggi."""
        draft = DraftFeatures(*self.histories, day or date.today().isoformat(), me, foe)
        out = {"picks": {}, "bans": {}}
        if draft.open_lanes:
            x, base = draft.pick()
            c = model.top_candidates(base[draft.open_lanes], model.PICK_CANDIDATES)
            for lane, candidates in zip(draft.open_lanes, c):
                raw = model.score(self.bundle["pick"], x[lane, candidates][None])
                p = base[lane].copy()
                p[candidates] = model.pick_shares(raw, base[lane, candidates][None])[0]
                out["picks"][LANES[lane]] = self._ranked(p, draft.used)
        left = 5 - len(me.bans)
        if left > 0:
            x, base = draft.ban()
            candidates = model.top_candidates(base, model.BAN_CANDIDATES)
            raw = model.score(self.bundle["ban"], x[candidates][None])
            # Hero terpakai bisa ikut jadi kandidat jika hero yang tersedia sedikit.
            raw[0, draft.used[candidates]] = 0
            p = base * 0
            p[candidates] = model.share_out(raw, left)[0]
            out["bans"] = self._ranked(p, draft.used)
        return out

    def _ranked(self, p, used):
        return {self.heroes[i]: float(p[i]) for i in (-p).argsort(kind="stable") if not used[i]}
