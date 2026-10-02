# MLBB Draft Predictor

Predicts which heroes will be picked and banned in Mobile Legends: Bang Bang tournaments, for both teams, before the match and while the draft is running. Once the draft is complete, it compares the strength of both drafts.

Predictions are learned from tournament draft history: the latest meta, the habits of players, teams, and coaches, and the heroes already used in the same series.

![Draft board for NAVI vs Bigetron, with pick suggestions per role and ban suggestions for both teams](docs/papan-draft.jpg)

## Accuracy

Tested on 2,047 games since August 1, 2026 that were not used to train the evaluation model. "Baseline" combines the history of players, teams, coaches, and the meta without machine learning.

| Measured | Baseline | Model |
|---|---|---|
| Actual hero is in the top 5 suggestions, before the match | 64.6% | **66.3%** |
| Actual hero is in the top 5 suggestions, after all bans | 73.7% | **77.9%** |
| Actual hero is in the top 5 suggestions, 3 picks per team visible | 76.9% | **82.2%** |
| Actual bans found in the top 10 suggestions, empty draft | 2.66 of 5 | **3.05 of 5** |

Win chances were tested on the same games:

| Prediction based on | Winner guessed correctly |
|---|---|
| Team strength only | 65.3% |
| Draft only | 55.2% |
| Team strength + draft | 65.6% |
| Team strength + draft + series score | **67.1%** |

Team strength matters far more than the draft. The draft and the series score add little, but both are proven to make the percentages more accurate. When the board says 60-65%, that team wins 66% of the time.

Details, including results per tournament and how well the percentages are calibrated, are in [notebooks/evaluasi.ipynb](notebooks/evaluasi.ipynb).

## Getting started

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.12 and the libraries for you. The data and model are not included in the repo, so build them on your computer first:

```bash
git clone https://github.com/shoelfikar/mlbb-project.git
cd mlbb-project
uv sync
```

1. **Fetch the data.** Liquipedia requires a contact on every request, so fill in your own URL or email. The first run takes a few minutes because it is limited to 1 request per 2 seconds.

   ```bash
   LIQUIPEDIA_CONTACT="https://github.com/username/repo" uv run python -m mlbb.fetch
   ```

2. **Build the game and roster tables.**

   ```bash
   uv run python -m mlbb.parse
   ```

3. **Train the model** (about 1 minute on an Apple Silicon MacBook).

   ```bash
   uv run python -m mlbb.train
   ```

4. **Open the draft board** at http://127.0.0.1:8000.

   ```bash
   uv run python -m mlbb.app
   ```

The meta changes quickly, so repeat steps 1 to 3 and restart the draft board before an important match. Finished tournaments are not downloaded again.

## Draft board

The board and the command line messages are in Indonesian. The labels you need are translated below.

1. **Choose two teams.** The lineups come from their last game; change a player if a substitute is playing.
2. **Enter bans and picks** by clicking a suggestion, or type a hero name and press Enter. The turn order is only a hint; you can fill any slot at any time.
3. **Read the analysis.** After 10 picks, a comparison of both drafts appears below the board.
4. **Choose the winner** (the "menang" buttons) to move on to the next game. Heroes already used in the series affect the suggestions.

The role of a pick is guessed from how the hero is usually played. If it is wrong, click the slot and choose "Pindah ke" (move to). Ctrl+Z or Cmd+Z undoes the last step. The draft is saved in your browser, so reloading the page is safe.

### Series odds

Choose the format below the score: best of 1, 3, 5, or 7 (`Bo1` to `Bo7`). Each team then shows two chances: "menang" for the current game, and "seri" for the whole series from the current score.

Games in a series are not independent. In the test period, teams that led by one game won the next one 62% of the time, while team strength alone predicted 57%. Both chances include this effect, so enter the result of every game in the series.

When the board gave the favored team a series chance of 70-80%, that team won 76% of the time after the first game, and 77% before it.

### Recommendations

![Draft board showing recommended picks and bans with their estimated gain in win chance](docs/rekomendasi.jpg)

The switch above the bans chooses what the suggestions show. "Kebiasaan" (habits) is how likely a team is to ban or pick a hero. "Rekomendasi" (recommendations) is what would help the team most:

- **Picks** show the estimated gain in win chance, in percentage points, compared with what that player usually picks in the role. Only heroes with at least a 5% chance of being used are listed.
- **Bans** show how much the opponent would lose without that hero. They are marked "bukti lemah" (weak evidence), because teams that followed them did not win more often in the tests.

In the test period, teams that picked more of the top 3 recommendations than their opponent won 58% of those games, while team strength alone predicted 52%. This is a relationship, not proof that the hero caused the win, and the gain from one hero is small, usually under 3 points. The recommendations do not look at synergy or counters.

### Draft strategies

![Game plans for the second pick, and a tree with an answer to every likely first pick](docs/game-plan.jpg)

The "Strategi" menu prepares a draft before the match. Choose your team, and the page proposes up to three complete game plans. The examples come from teams in Indonesia, the Philippines, and the world events (M-series and Mid Season Cup); "Contoh dari" limits them to one region.

#### Game plans and the scenario tree

- **Priority heroes** ("Hero prioritas") are the ten heroes those teams pick and ban most, with recent games counting more. You decide what happens to each: you ban it, the opponent bans it, nobody bans it, you take it, or the opponent takes it. The rest is filled in, and every plan adapts. You can add and remove heroes.
- **A game plan** lists your bans, the hero you leave open ("Lepas") or first-pick, the two heroes you are after, what to take when one of them is gone, and a surprise for picks 4-5. A surprise is a hero your player knows well, but that is rare in the meta or that your team has not picked in its last 20 games.
- **The tree** shows the most likely first picks of the opponent and your two best answers to each. If you pick first, it shows how the opponent may answer and what you take next.
- **The reasons** behind an answer: how often top teams take these heroes in that position, their record against the opponent's hero (counter), their record together (synergy), what they add to the team, and whether the opponent wants them too. Records cover every tournament of the last 120 days and show the number of games, because many are small.

Heroes are ranked by how often top teams take them in that position and by their win value. Whether your players use a hero does not change the ranking, but heroes they rarely play are marked and can be crossed out.

What is known about the quality of these plans:

- It is not proven that following them wins more games.
- Counter and synergy records are only shown, not used in the ranking, because they did not improve predictions in the test period.
- Adding the replies of top teams does not make guesses about the opponent better or worse. In the test period, five guesses contained 47% of the heroes the opponent really picked with it, and 48% without it.

#### The draft turn by turn

![The draft of both teams, turn by turn, with other options next to each turn](docs/strategi.jpg)

- **The draft flow** ("Alur draft kedua tim") shows all 20 turns of both teams. Opponent turns show the most likely move and its chance at that turn. Yellow turns are the core of the plan, and your other turns are recommendations.
- **How far to trust the opponent turns:** in the test period, the five most likely heroes covered 64% of the real bans 1-3, but only 26% of bans 4-5. Pick turns cannot be checked, because the pick order is not recorded.
- **What if:** click another option, or click a turn and choose any hero. The turns after it are worked out again, so you can see how your plan holds up when the opponent does something else.
- **Hero pool:** cross out heroes your players are not ready to use, or add new ones. These changes stay in your browser.

#### Going after a single hero

"Kejar atau cegah satu hero" lists smaller strategies, and "Dapatkan" (get) or "Cegah lawan" (deny) next to the hero list works out your own goal.

| Strategy | Idea | Evidence |
|---|---|---|
| **Dapatkan** (get) | Leave a contested hero open and take it with your first pick | Supported by data |
| **Buka** (trade) | Leave two strong heroes open; the opponent can usually take only one | Weak |
| **Ban**, or **Ambil lebih dulu** (take first) | Keep a hero away from the opponent | Weak |
| **Flex** | Take a hero that fits two roles and decide its role last | Weak |

- **"Berhasil"** (success) is how often the plan works in 400 simulated drafts. In the test period the simulated chances were close to what happened. For heroes that are banned often, success can be about 5 points too high.
- **"Poin"** (points) is the estimated gain in win chance, compared with both teams drafting as usual.

"Pakai strategi ini" (use this strategy) shows the plan on the draft board, and saves it with your prediction so you can see later whether it worked.

### Saved predictions

"Simpan prediksi" (save prediction) keeps a prediction so it can be compared with the real result later. The button appears at two stages:

- **While the draft is empty:** pick suggestions, ban suggestions, and the win chance.
- **After 10 picks:** the win chance and the full draft.

Once the match is on Liquipedia, repeat the `fetch`, `parse`, and `train` steps and restart the board. "Catatan" (records) then shows how many actual picks and bans were suggested, and how often the favored team won. No results need to be entered by hand.

- A record is not scored if the model may already have seen that match, or if its heroes differ from Liquipedia. The list shows the reason.
- Liquipedia only gives the match date. Records saved on that same day are scored, but marked, because they may not have been saved before the match.
- Records are stored in `records/predictions.jsonl` on your computer. Unlike `data/`, this file cannot be rebuilt.

### Most picked heroes

![Most picked heroes of a team, with game counts, wins, and the heroes that are no longer available](docs/hero-andalan.jpg)

The "Hero andalan" (most picked heroes) button below a team name, or the icon next to a player name, opens the 10 heroes they use most. Heroes already banned or picked in the current draft are crossed out.

- Choose the last 60 days ("60 hari terakhir") or all games since 2025 ("Sejak 2025"). For a team, you can filter the list by role.
- These are counts from matches, not predictions. For a player, games with former teams are included.
- Under 5 games, wins are shown as a count ("2 dari 3" means 2 of 3), because a percentage would be misleading.

### Reading the draft analysis

![Draft analysis with the verdict, percentages from match results, and the rubric](docs/analisa-draft.jpg)

- **Menang** (win) combines team strength, side, draft, and the series score. **Draft saja** (draft only) treats both teams as equally strong, so it is usually close to 50%.
- **Bukti lemah** (weak evidence) marks aspects that are calculated from match results but not proven to help predict the winner. They do not affect the verdict.
- **Rubrik** (rubric: objective, teamfight, pick-off, frontline, damage) comes from hero roles and specialties on Liquipedia, not from match results. It does not affect the percentages.
- Past matches were part of the training data, so their analysis looks more accurate than it will be for new matches.

## Using it from Python

```python
from mlbb.predict import Predictor

predictor = Predictor()

navi = predictor.side(
    "natus vincere", "ynot",
    ["karss", "coolfire", "jizeezeze", "zeonn", "aprho"],
    blue=True,
    picks={"jungle": "Hirara"},
    bans=["Fanny", "Kalea", "Marcel"],
)
bigetron = predictor.side(
    "bigetron by vitality", "k dot",
    ["shogun", "nnael", "morenoo", "emann", "finn"],
    blue=False,
    bans=["Freya", "Zhuxin", "Atlas"],
)

result = predictor.predict(navi, bigetron)
for lane, heroes in result["picks"].items():
    print(lane, [f"{hero} {p:.0%}" for hero, p in list(heroes.items())[:3]])
print("ban", [f"{hero} {p:.0%}" for hero, p in list(result["bans"].items())[:3]])
```

Output, with data up to December 20, 2026:

```
exp ['Uranus 31%', 'Lukas 14%', 'Alice 9%']
mid ['Xavier 26%', 'Valir 17%', 'Selena 14%']
gold ['Bruno 37%', 'Melissa 15%', 'Clint 14%']
roam ['Belerick 31%', 'Carmilla 21%', 'Masha 11%']
ban ['Aulus 10%', 'Valir 9%', 'Esmeralda 9%']
```

- List players in this order: EXP, Jungle, Mid, Gold, Roam. Team, player, and coach names follow the spelling in `data/rosters.csv`.
- For a prediction before the match, leave out `picks` and `bans`.
- From the second game on, set `previous` to the earlier games in the series. This is the strongest signal for picks.

## How it works

```
Liquipedia API -> fetch -> parse -> features -> model -> predict -> app
```

| Module | Purpose |
|---|---|
| [`fetch.py`](mlbb/fetch.py) | Downloads S-Tier and A-Tier tournament pages since 2025 |
| [`parse.py`](mlbb/parse.py) | Turns wikitext into tables of games, rosters, and hero attributes, and drops drafts that cannot be trusted |
| [`features.py`](mlbb/features.py) | Computes history that fades over time, without leaking match results |
| [`model.py`](mlbb/model.py) | Rescores the baseline's candidates with gradient boosting |
| [`train.py`](mlbb/train.py) | Evaluates and trains the final model |
| [`predict.py`](mlbb/predict.py) | Turns a draft state into percentages |
| [`analysis.py`](mlbb/analysis.py) | Computes win chances, draft strength, and the rubric |
| [`recommend.py`](mlbb/recommend.py) | Ranks picks and bans by their estimated effect on the win chance |
| [`meta.py`](mlbb/meta.py) | Learns how teams in Indonesia, the Philippines, and the world events draft right now |
| [`strategy.py`](mlbb/strategy.py) | Builds game plans and simulates drafts to propose pre-match strategies |
| [`records.py`](mlbb/records.py) | Saves predictions and scores them once the results are known |
| [`series.py`](mlbb/series.py) | Computes the chance of winning a series from the score and format |
| [`stats.py`](mlbb/stats.py) | Counts the most picked heroes of players and teams |
| [`app.py`](mlbb/app.py) | Draft board in the browser, for your own computer only |

Run the tests with `uv run pytest`.

## Limitations

- **Pick order is unknown.** Liquipedia records picks by role, not by turn, so first picks cannot be predicted. Strategies assume the usual tournament turn order and that contested heroes are picked first, so the pick turns in the draft flow are an estimate that cannot be checked.
- **Lineups are derived from rosters** and recorded substitutions, because the players of each game are not listed. Some may be wrong.
- **Habit percentages are not advice.** They show how likely a hero is to be picked, not how good it is. For that, use the recommendations.

## License

Copyright (C) 2026 sulfikardi

The code in this repo is licensed under the [GNU General Public License version 3](LICENSE). You may use, modify, and share it, but any version you distribute must include its source code under the same license. The program comes with no warranty of any kind.

This license does not cover the Liquipedia data, which has its own license.

## Data source

Tournament data comes from [Liquipedia Mobile Legends](https://liquipedia.net/mobilelegends/Main_Page) under the [CC-BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) license. Follow [their API terms](https://liquipedia.net/api-terms-of-use) when running `fetch`; using the MediaWiki API for anything other than editing is not officially supported, and access may be limited.

This project is not affiliated with Moonton or Liquipedia.
