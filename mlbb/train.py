"""Train the baselines and the pick/ban models, evaluate them over time, then save the final model."""

import json
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

from mlbb import model
from mlbb.features import PICK_FEATURES, History, ban_probs, pick_probs, walk, without
from mlbb.fetch import HEROES
from mlbb.heroes import LANES
from mlbb.model import MODEL
from mlbb.parse import GAMES

# Validation chooses the parameters; the test data (latest season) is only for the final numbers.
# Games before TRAIN_FROM only fill the history, which is still too thin at that point.
TRAIN_FROM = "2025-05-01"
VALID_FROM = "2026-03-01"
TEST_FROM = "2026-08-01"
END = "9999"
BASELINE_HALF_LIVES = (10, 60)  # best baseline half-life; the baseline does not use the second number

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
    """History counts and actual answers for each team in the validation and test periods."""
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


def pick_loss(p, y):
    return -np.log(np.maximum(np.take_along_axis(p, y[..., None], -1)[..., 0], 1e-9))


def ban_loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(np.where(y, np.log(p), np.log(1 - p))).sum(-1)


def hits(p, y, k):
    """Whether the actual answer is among the top k suggestions."""
    top = np.argpartition(-p, k, axis=-1)[..., :k]
    return (top == y[..., None]).any(-1)


def tune(levels, loss):
    """Search the shrinkage strength of each level one at a time, in two rounds."""
    strengths = dict.fromkeys(levels, 10)
    for _ in range(2):
        for level in levels:
            strengths[level] = min(STRENGTHS, key=lambda k: loss({**strengths, level: k}))
    return strengths, loss(strengths)


def fit_baselines(collected):
    """Choose the best half-life and shrinkage strength on the validation data for each baseline."""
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
    """Predictions of each baseline on the test data: name -> (probabilities, data)."""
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
    """Compare the stated probability with how often it actually happens."""
    frame = pd.DataFrame({"prediksi": p.ravel(), "terjadi": y.ravel()})
    groups = frame.groupby(pd.cut(frame.prediksi, edges, include_lowest=True), observed=True)
    return groups.agg(jumlah=("terjadi", "size"), prediksi=("prediksi", "mean"), terjadi=("terjadi", "mean")).round(3)


# ---------- model ----------

SIGNALS = {
    "player": ["p_player", "p_player_lama", "winrate_player", "game_player"],
    "tim": ["p_tim", "p_tim_lama", "winrate_tim"],
    "coach": ["p_coach"],
    "game sebelumnya di seri": [f for f in PICK_FEATURES if f.startswith("seri_")],
    "sinergi dan counter": ["sinergi", "counter"],
    "side": ["blue"],
}


def _build(job):
    games, heroes, args = job
    return model.build(model.draft_states(games, heroes, **args))


def build_all(games, heroes, jobs):
    """Build several tables at once, one process per table."""
    with ProcessPoolExecutor(min(len(jobs), 4)) as pool:
        return list(pool.map(_build, [(games, heroes, job) for job in jobs]))


def evaluation_tables(games, heroes):
    test = {"since": TEST_FROM, "until": END, "stages": model.STAGES, "seed": 3}
    return build_all(games, heroes, [
        {"since": TRAIN_FROM, "until": TEST_FROM, "stages": 2, "seed": 1}, test,
        {**test, "half_lives": BASELINE_HALF_LIVES}])


def model_results(tables):
    """Scores of the best Phase 2 baseline and the model on the exact same draft states, plus the model's probabilities."""
    (train_pick, train_ban), (pick, ban), (base_pick, base_ban) = tables
    pick_p = model.pick_shares(model.score(model.fit_pick(train_pick), pick["x"]), pick["base"])
    ban_p = model.ban_shares(model.score(model.fit_ban(train_ban), ban["x"]), ban["base"], ban["left"])
    scores = {
        "baseline": (model.pick_scores(base_pick["base"], base_pick), model.ban_scores(base_ban["base"], base_ban)),
        "model": (model.pick_scores(pick_p, pick), model.ban_scores(ban_p, ban)),
    }
    return pick, ban, scores, (pick_p, ban_p)


def model_table(pick, ban, scores, by="stage"):
    out = []
    for name, ((top, loss), (caught, ban_loss_)) in scores.items():
        for group in pd.unique(pick[by]):
            rows, ban_rows = pick[by] == group, (ban[by] == group) & ban["full"]
            row = {by: group, "": name, "top-5": top[rows].mean(), "log loss pick": loss[rows].mean()}
            if ban_rows.any():
                row |= {"ban tertangkap (dari 5)": caught[ban_rows].mean(), "log loss ban": ban_loss_[ban_rows].mean()}
            out.append(row)
    return pd.DataFrame(out).set_index([by, ""]).sort_index(level=0, sort_remaining=False).round(3)


def signal_table(tables):
    """How much pick results drop when one signal is removed and the model is retrained."""
    (train, _), (test, _), _ = tables
    # Half of the training data is enough to compare variants.
    train = {k: train[k][::2] for k in ("x", "y")}
    out = []
    # p_gabungan (blended) already mixes player, team, and coach, so it is removed in every variant.
    for name, dropped in {"semua sinyal": [], **SIGNALS}.items():
        keep = [i for i, f in enumerate(PICK_FEATURES) if f not in ("p_gabungan", *dropped)]
        fitted = model.fit({"x": train["x"][..., keep], "y": train["y"]}, max_iter=150, max_leaf_nodes=31)
        top, loss = model.pick_scores(model.pick_shares(model.score(fitted, test["x"][..., keep]), test["base"]), test)
        out.append({"tanpa": name if dropped else "(tidak ada)", "top-5": top.mean(), "log loss": loss.mean()})
    frame = pd.DataFrame(out).set_index("tanpa")
    return frame.assign(**{"turun top-5": frame["top-5"].iloc[0] - frame["top-5"],
                           "naik log loss": frame["log loss"] - frame["log loss"].iloc[0]}).round(4)


def save_final(games, heroes):
    """The model used by the app: retrained on all games, including the test period."""
    # Split into two periods so they can be built in parallel; each process still computes the history from the start.
    parts = build_all(games, heroes, [
        {"since": TRAIN_FROM, "until": VALID_FROM, "stages": 2, "seed": 1},
        {"since": VALID_FROM, "until": END, "stages": 2, "seed": 2}])
    pick, ban = ({k: np.concatenate([p[n][k] for p in parts]) for k in ("x", "y")} for n in (0, 1))
    joblib.dump({"pick": model.fit_pick(pick), "ban": model.fit_ban(ban), "heroes": heroes,
                 "trained_until": games.date.max()}, MODEL)


def main():
    games, heroes = load()
    save_final(games, heroes)
    print(f"Model dilatih dengan {len(games)} game sampai {games.date.max()} -> {MODEL}")
    print("Evaluasinya ada di notebooks/evaluasi.ipynb")


if __name__ == "__main__":
    main()
