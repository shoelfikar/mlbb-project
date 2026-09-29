from collections import Counter

import pytest

from mlbb.heroes import HeroNames, parse_aliases
from mlbb.parse import LANES, parse_date, parse_hero, parse_length, parse_matches, parse_rosters, parse_wiki, problems, separate_women

LUA = """return {
	['phoveus'] = 'Phoveus', ['phove'] = 'Phoveus', ['suyou'] = 'Suyou', ['yve'] = 'Yve',
	['granger'] = 'Granger', ['chou'] = 'Chou', ['cici'] = 'Cici', ['joy'] = 'Joy', ['pharsa'] = 'Pharsa',
	['moskov'] = 'Moskov', ['gatot'] = 'Gatotkaca', ['yss'] = 'Yi Sun-shin', ['yz'] = 'Yu Zhong',
	['luoyi'] = 'Luo Yi', ['valen'] = 'Valentina', ['x.borg'] = 'X.Borg', ['fanny'] = 'Fanny',
	['hylos'] = 'Hylos', ['harith'] = 'Harith', ['mathil'] = 'Mathilda', ['chang\\'e'] = 'Chang\\'e',
	['default'] = 'default', ['none'] = ''
}"""
HEROES = parse_aliases(LUA)

ROSTER = """
{{TeamCard
|team=EVOS
|p1=A1|p1link=false|p2=A2|p3=A3|p4=A4|p4link=A4 (Indonesian player)|p5=A5
|t2p1=SubJgl|t2pos1=jgl|t2p1dnp=true
|t3p1=Boss|t3pos1=Head Coach
|t3p2=Data|t3pos2=Analyst
}}
{{TeamParticipants
|{{Opponent|RRQ Hoshi
|players={{Persons
|{{Person|B1}}|{{Person|B2}}|{{Person|B3}}|{{Person|B4}}|{{Person|B5|role=roam, captain}}
|{{Person|B6|role=jg|played=false|status=sub}}
|{{Person|Khez|type=staff|role=Head Coach}}
}}}}
}}
"""

MATCH = """
{{Matchlist|id=X
|M1={{Match
    |bestof=3|mvp=A1
    |opponent1={{TeamOpponent|evos|substitutes={{PlayerSubstitutions
        |{{Substitution|in={{OpponentPlayer|SubJgl|flag=id}}|out=A2}}
    }}}}
    |opponent2={{TeamOpponent|rrq hoshi}}
    |date=March 7, 2025 - 15:15{{abbr/ICT}}
    |map1={{Map|vod=https://youtu.be/x?a=1
        |team1side=red |team2side=blue |length=13:13 |winner=2
        <!-- Hero picks -->
        |t1h1=phove |t1h2=suyou |t1h3=yve |t1h4=granger |t1h5=chou
        |t2h1=cici |t2h2=joy |t2h3=pharsa |t2h4=moskov |t2h5=gatot
        |t1b1=yss |t1b2=yz |t1b3=luoyi |t1b4=valen |t1b5=x.borg
        |t2b1=fanny |t2b2=hylos |t2b3=harith |t2b4=mathil |t2b5=
    }}
    |map2={{Map|finished=skip}}
}}
}}
"""


def parse(match=MATCH):
    stats = Counter()
    rows = parse_matches(parse_wiki(match), HeroNames(HEROES), parse_rosters(parse_wiki(ROSTER)), "P", stats)
    return rows, stats


def test_match_with_skip_and_substitute():
    (row,), stats = parse()
    assert stats == {"map kosong/skip": 1}
    assert (row["team1"], row["team2"], row["side1"], row["winner"]) == ("evos", "rrq hoshi", "red", "2")
    assert row["date"] == "2025-03-07" and row["minutes"] == 13.22 and row["bestof"] == "3"
    assert [row[f"t1_{lane}"] for lane in LANES] == ["Phoveus", "Suyou", "Yve", "Granger", "Chou"]
    assert [row[f"t1_ban{i}"] for i in range(1, 6)] == ["Yi Sun-shin", "Yu Zhong", "Luo Yi", "Valentina", "X.Borg"]
    assert row["t2_ban5"] == ""
    assert [row[f"t1_{lane}_player"] for lane in LANES] == ["a1 (tanpa halaman)", "subjgl", "a3", "a4 (indonesian player)", "a5"]
    assert [row[f"t2_{lane}_player"] for lane in LANES] == ["b1", "b2", "b3", "b4", "b5"]
    assert (row["coach1"], row["coach2"]) == ("boss", "khez")
    assert problems(row) == ""


def test_incomplete_and_duplicate_drafts_are_flagged():
    (row,), _ = parse(MATCH.replace("t1h5=chou", "t1h5="))
    assert problems(row) == "pick tidak lengkap"
    (row,), _ = parse(MATCH.replace("t1h5=chou", "t1h5=cici"))
    assert problems(row) == "hero ganda"
    (row,), _ = parse(MATCH.replace("t2b1=fanny", "t2b1=suyou"))
    assert problems(row) == "hero di-ban sekaligus di-pick"


def test_sub_and_staff_are_not_starters():
    roster = parse_rosters(parse_wiki(ROSTER))
    assert sum(r["starter"] for r in roster) == 10
    assert {r["role"] for r in roster if r["player"] in ("subjgl", "b6")} == {"jungle"}


TAKEOVER_ROSTER = """{{Opponent|Cyberhero|players={{Persons
|{{Person|Baru|role=exp}}|{{Person|Dobel|role=jgl}}|{{Person|Dobel|role=mid}}
|{{Person|Keluar Awal|role=exp|status=former}}|{{Person|Lama|role=exp|status=former}}
|{{Person|Tidak Main|role=exp|status=former|played=false}}}}}}"""


@pytest.mark.parametrize("page, date, exp", [
    ("BetBoom Rise of Legends/Season 10/Regular Season", "May 7, 2026", "lama"),
    ("BetBoom Rise of Legends/Season 10/Playoffs", "August 22, 2026", "baru"),
    ("P", "May 7, 2026", "baru"),
])
def test_lineup_before_and_after_a_takeover(page, date, exp):
    match = MATCH.replace("rrq hoshi", "Cyberhero").replace("March 7, 2025", date)
    (row,) = parse_matches(parse_wiki(match), HeroNames(HEROES), parse_rosters(parse_wiki(TAKEOVER_ROSTER)), page, Counter())
    assert (row["team2"], row["t2_exp_player"]) == ("cyberhero", exp)
    # A player listed in two roles is only counted once.
    assert (row["t2_jungle_player"], row["t2_mid_player"]) == (("dobel", "") if exp == "baru" else ("", ""))


def test_womens_teams_get_their_own_name():
    rows = [{"team": "indonesia"}]
    separate_women("Southeast Asian Games/2025/Men", rows, ["team"])
    assert rows == [{"team": "indonesia"}]
    separate_women("Southeast Asian Games/2025/Women", rows, ["team"])
    assert rows == [{"team": "indonesia (putri)"}]


@pytest.mark.parametrize("raw, expected", [
    ("August 4,2023 - 15:15", "2023-08-04"), ("Sep 9, 2026", "2026-09-09"),
    ("October 8 , 2026 - 16:00", "2026-10-08"), ("November 2nd, 2025 17:00", "2025-11-02"),
    ("2026-01-10", "2026-01-10"), ("TBA", ""),
])
def test_dates(raw, expected):
    assert parse_date(raw) == expected


@pytest.mark.parametrize("raw, minutes", [
    ("13:30", 13.5), ("9:15", 9.25), ("18.06", 18.1), ("", ""), ("Default", ""), ("0:00", ""), ("17:75", ""), ("1523", "")])
def test_game_length(raw, minutes):
    assert parse_length(raw) == minutes


def test_hero_attributes():
    page = """{{Infobox hero
|name=Fanny|primaryrole=Assassin|secondaryrole=
|specialty1=Chase|specialty2=Finisher|hp=2267}}
{{AbilityCard|desc=Deals {{bgcolortext|x|Physical Damage}} and {{bgcolortext|x|Physical Damage}}, then Magic Damage.}}"""
    assert parse_hero("Fanny", page) == {
        "hero": "Fanny", "roles": "assassin", "specialties": "chase|finisher", "hp": "2267", "physical": 2, "magic": 1}
    assert parse_hero("X", "") is None
