import pytest
from test_model import make_games

from mlbb.stats import PickStats


@pytest.fixture(scope="module")
def games():
    games = make_games()
    games["date"] = ["2025-06-01"] * 40 + ["2026-01-10"] * 20  # two periods
    for i, hero in enumerate(["Fanny"] * 30 + ["Ling"] * 30):
        games.loc[i, "t1_jungle"] = hero
    games.loc[50:, "team1"] = "c"  # p11 changes teams
    return games


def test_player_counts_cover_all_teams(games):
    result = PickStats(games).top(player="p11", recent=False)
    assert result["games"] == 60 and result["teams"] == ["c", "a"]
    ling, fanny = result["heroes"]
    assert ling == {"hero": "Ling", "lane": "jungle", "games": 30, "wins": int((games.winner[30:] == 1).sum()),
                    "last": "2026-01-10"}
    assert (fanny["hero"], fanny["games"], fanny["last"]) == ("Fanny", 30, "2025-06-01")


def test_recent_period(games):
    result = PickStats(games).top(player="p11")
    assert result["games"] == 20 and [h["hero"] for h in result["heroes"]] == ["Ling"]


def test_team_counts_and_lane_filter(games):
    stats = PickStats(games)
    everything = stats.top(team="a", recent=False, n=None)
    assert everything["games"] == 50 and sum(h["games"] for h in everything["heroes"]) == 250
    jungle = stats.top(team="a", lane="jungle", recent=False)
    assert jungle["games"] == 50 and [(h["hero"], h["games"]) for h in jungle["heroes"]] == [("Fanny", 30), ("Ling", 20)]
    assert len(stats.top(team="a", recent=False)["heroes"]) == 10


def test_unknown_names_are_empty(games):
    stats = PickStats(games)
    assert stats.top(player="siapa") == stats.top(team="siapa") == {"games": 0, "teams": [], "heroes": []}
