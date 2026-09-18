"""Baseline prediksi pick/ban dan evaluasinya menurut waktu."""

import json

import numpy as np
import pandas as pd

from mlbb.features import History, walk
from mlbb.fetch import HEROES
from mlbb.heroes import LANES
from mlbb.parse import GAMES

# Validasi memilih parameter; data uji (musim terbaru) hanya untuk angka akhir.
VALID_FROM = "2026-03-01"
TEST_FROM = "2026-08-01"

HALF_LIVES = [5, 10, 15, 30, 60]
STRENGTHS = [1, 3, 10, 30, 100, 300]
LEVELS = {
    "meta": [0],
    "coach": [0, 1],
    "tim": [0, 2],
    "player": [0, 3],
    "player + tim + coach": [0, 1, 2, 3],
}
BAN_LEVELS = {"meta": [], "tim": [1], "lawan": [2], "tim + lawan": [1, 2]}


def load():
    games = pd.read_csv(GAMES, keep_default_na=False)
    heroes = sorted(set(json.loads(HEROES.read_text(encoding="utf-8")).values()))
    return games, heroes


def collect(games, heroes, half_life):
    """Hitungan history dan jawaban asli untuk tiap tim di periode validasi dan uji."""
    history = History(heroes, half_life)
    out = {k: [] for k in ("picks", "bans", "ban_games", "y", "banned", "row")}
    for game in walk(games, history):
        if game["date"] < VALID_FROM:
            continue
        banned = {t: [history.index[h] for i in range(1, 6) if (h := game[f"t{t}_ban{i}"])] for t in "12"}
        for t, o in (("1", "2"), ("2", "1")):
            players = [game[f"t{t}_{lane}_player"] for lane in LANES]
            out["picks"].append(history.pick_counts(game["date"], game[f"team{t}"], game[f"coach{t}"], players))
            bans, ban_games = history.ban_counts(game["date"], game[f"team{t}"], game[f"team{o}"])
            out["bans"].append(bans)
            out["ban_games"].append(ban_games)
            out["y"].append([history.index[game[f"t{t}_{lane}"]] for lane in LANES])
            mask = np.zeros((2, len(heroes)), bool)
            mask[0, banned[t]] = mask[1, banned[o]] = True
            out["banned"].append(mask)
            out["row"].append((game["date"], game["root"]))
    data = {k: np.array(v, dtype=np.float32 if k in ("picks", "bans", "ban_games") else None)
            for k, v in out.items() if k != "row"}
    data["row"] = pd.DataFrame(out["row"], columns=["date", "root"])
    data["test"] = (data["row"].date >= TEST_FROM).to_numpy()
    return data


def subset(data, mask):
    return {k: v[mask] for k, v in data.items()}


def pick_probs(counts, levels, strengths):
    """Mulai dari meta, lalu tiap level yang lebih khusus menggeser sesuai banyaknya data."""
    size = counts.shape[-1]
    meta = counts[..., 0, :, :]
    p = (meta + 1 / size) / (meta.sum(-1, keepdims=True) + 1)
    for level in levels[1:]:
        c, k = counts[..., level, :, :], strengths[level]
        p = (c + k * p) / (c.sum(-1, keepdims=True) + k)
    return p


def without(p, unavailable):
    """Buang hero yang sudah tidak tersedia, lalu normalkan lagi per lane."""
    p = np.where(unavailable[..., None, :], 0, p)
    return p / p.sum(-1, keepdims=True)


def ban_probs(counts, games, levels, strengths):
    """Peluang tiap hero di-ban oleh satu tim; jumlahnya 5."""
    size = counts.shape[-1]
    meta = (counts[..., 0, :] + 5 / size) / (games[..., 0, None] + 1)
    p = meta
    for level in levels:
        k = strengths[level]
        p = p * (counts[..., level, :] + k * meta) / (games[..., level, None] + k) / meta
    full = np.zeros(p.shape, bool)
    for _ in range(5):  # hero yang mencapai peluang 1 ditahan, sisa jatah dibagi ke yang lain
        rest = np.where(full, 0, p)
        scale = (5 - full.sum(-1, keepdims=True)) / rest.sum(-1, keepdims=True)
        p = np.where(full, 1, np.minimum(rest * scale, 1))
        full = p >= 1
    return p


def pick_loss(p, y):
    return -np.log(np.maximum(np.take_along_axis(p, y[..., None], -1)[..., 0], 1e-9))


def ban_loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(np.where(y, np.log(p), np.log(1 - p))).sum(-1)


def hits(p, y, k):
    """Apakah jawaban asli termasuk k saran teratas."""
    top = np.argpartition(-p, k, axis=-1)[..., :k]
    return (top == y[..., None]).any(-1)


def tune(levels, loss):
    """Cari kekuatan penarikan tiap level satu per satu, dua putaran."""
    strengths = dict.fromkeys(levels, 10)
    for _ in range(2):
        for level in levels:
            strengths[level] = min(STRENGTHS, key=lambda k: loss({**strengths, level: k}))
    return strengths, loss(strengths)


def fit_baselines(collected):
    """Pilih half-life dan kekuatan penarikan terbaik di data validasi untuk tiap baseline."""
    picks, bans = {}, {}
    for half_life, data in collected.items():
        valid = subset(data, ~data["test"])
        full = valid["banned"][:, 0].sum(-1) == 5
        for name, levels in LEVELS.items():
            found = tune(levels[1:], lambda s: pick_loss(pick_probs(valid["picks"], levels, s), valid["y"]).mean())
            if name not in picks or found[1] < picks[name][2]:
                picks[name] = (half_life, *found)
        for name, levels in BAN_LEVELS.items():
            found = tune(levels, lambda s: ban_loss(ban_probs(valid["bans"], valid["ban_games"], levels, s),
                                                    valid["banned"][:, 0])[full].mean())
            if name not in bans or found[1] < bans[name][2]:
                bans[name] = (half_life, *found)
    return picks, bans


def predict_test(collected, picks, bans):
    """Prediksi tiap baseline di data uji: nama -> (peluang, data)."""
    pick_out, ban_out = {}, {}
    for name, (half_life, strengths, _) in picks.items():
        data = subset(collected[half_life], collected[half_life]["test"])
        pick_out[name] = pick_probs(data["picks"], LEVELS[name], strengths), data
    for name, (half_life, strengths, _) in bans.items():
        data = subset(collected[half_life], collected[half_life]["test"])
        data = subset(data, data["banned"][:, 0].sum(-1) == 5)
        ban_out[name] = ban_probs(data["bans"], data["ban_games"], BAN_LEVELS[name], strengths), data
    return pick_out, ban_out


def pick_table(pick_out, rows=lambda row: slice(None)):
    out = []
    for name, (p, data) in pick_out.items():
        keep = rows(data["row"])
        for stage, q in (("sebelum match", p), ("setelah semua ban", without(p, data["banned"].any(1)))):
            q, y = q[keep], data["y"][keep]
            top = hits(q, y, 5)
            out.append({"tahap": stage, "baseline": name, "top-5": top.mean(),
                        **{lane: top[:, i].mean() for i, lane in enumerate(LANES)},
                        "log loss": pick_loss(q, y).mean(), "tim-game": len(y)})
    return pd.DataFrame(out).sort_values("tahap", kind="stable").set_index(["tahap", "baseline"]).round(3)


def ban_table(ban_out, rows=lambda row: slice(None)):
    out = []
    for name, (p, data) in ban_out.items():
        keep = rows(data["row"])
        q, y = p[keep], data["banned"][keep][:, 0]
        top = np.argpartition(-q, 10, axis=-1)[:, :10]
        out.append({"baseline": name, "ban tertangkap (dari 5)": np.take_along_axis(y, top, -1).sum(-1).mean(),
                    "log loss": ban_loss(q, y).mean(), "tim-game": len(y)})
    return pd.DataFrame(out).set_index("baseline").round(3)


def calibration(p, y, edges=(0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1)):
    """Bandingkan peluang yang ditulis dengan seberapa sering benar terjadi."""
    frame = pd.DataFrame({"prediksi": p.ravel(), "terjadi": y.ravel()})
    groups = frame.groupby(pd.cut(frame.prediksi, edges, include_lowest=True), observed=True)
    return groups.agg(jumlah=("terjadi", "size"), prediksi=("prediksi", "mean"), terjadi=("terjadi", "mean")).round(3)


def main():
    games, heroes = load()
    collected = {h: collect(games, heroes, h) for h in HALF_LIVES}
    picks, bans = fit_baselines(collected)
    pick_out, ban_out = predict_test(collected, picks, bans)
    print("Parameter pick:", {k: (v[0], v[1]) for k, v in picks.items()})
    print("Parameter ban:", {k: (v[0], v[1]) for k, v in bans.items()})
    print(pick_table(pick_out).to_string())
    print(ban_table(ban_out).to_string())


if __name__ == "__main__":
    main()
