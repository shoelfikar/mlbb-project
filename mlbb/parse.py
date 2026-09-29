"""Turn the wikitext in data/raw/ into data/games.csv, data/rosters.csv, and data/heroes.csv."""

import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import mwparserfromhell
import pandas as pd

from mlbb.fetch import HEROES, INDEX, read_page
from mlbb.heroes import LANES, HeroNames

LANE_NAMES = {"exp": "exp", "jgl": "jungle", "jg": "jungle", "jungle": "jungle", "jungler": "jungle",
              "mid": "mid", "gold": "gold", "roam": "roam", "roamer": "roam"}
GAMES = Path("data/games.csv")
ROSTERS = Path("data/rosters.csv")
HERO_INFO = Path("data/heroes.csv")

# Old names or other spellings -> the name used across the data (from Liquipedia redirects and tournament rosters).
TEAM_ALIASES = {
    "act esports club": "act",
    "aurora ph": "aurora gaming ph",
    "aurora turkiye": "aurora gaming",
    "aurora türkiye": "aurora gaming",
    "axe okami": "axe",
    "bigetron alpha": "bigetron by vitality",
    "bigetron esports": "bigetron by vitality",
    "btr": "bigetron by vitality",
    "burmese ghouls": "tec bg",
    "dfyg": "dianfengyaoguai",
    "dgu esports": "dagon university",
    "divinity esports": "almghty",
    "dreammax e-sports": "dreammax",
    "evos esports": "evos",
    "fs": "full sense",
    "fut esports (male team)": "fut esports",
    "geek fam indonesia": "geek fam id",
    "gzg": "guangzhou gaming",
    "hb": "homebois",
    "hd": "hydra esports",
    "ig": "invictus gaming",
    "kbg": "keepbest gaming",
    "king of gamers club": "kog",
    "navi": "natus vincere",
    "navi ph": "natus vincere ph",
    "onic esports": "onic",
    "onic id": "onic",
    "onic ph": "onic philippines",
    "radiance legend gaming": "guangzhou gaming",
    "rrq": "rrq hoshi",
    "rsg": "rsg singapore",
    "rsg sg": "rsg singapore",
    "srg.og": "selangor red giants",
    "team ego (american team)": "team ego",
    "team liquid": "team liquid aqua",
    "team liquid (female team)": "team liquid aqua",
    "terror queens": "terror esports",
    "timor leste": "timor-leste",
    "tlg": "tidal legends gaming",
    "tlid": "team liquid id",
    "tyg": "the young gaming",
    "uncrowned kings (brazilian team)": "uncrowned kings",
    "yg (chinese team)": "yg",
    "yjg": "yao jing gaming",
    "yjn": "ying jiang nan",
}


def parse_wiki(text):
    return mwparserfromhell.parse(re.sub(r"<!--.*?-->", "", text, flags=re.S))


def name_of(template):
    return str(template.name).strip().lower().replace("_", " ")


def templates(code, *names):
    return [t for t in code.filter_templates() if name_of(t) in names]


def value(template, param):
    if not template.has(param):
        return ""
    return template.get(param).value.strip_code().strip()


def team_key(name):
    k = " ".join(name.replace("_", " ").lower().split())
    return TEAM_ALIASES.get(k, k)


def player_key(name, link=""):
    # link=false on the wiki: this player has no page, and is not the owner of a page with the same name.
    link = f"{name} (tanpa halaman)" if link.lower() == "false" else link
    return " ".join((link or name).replace("_", " ").lower().split())


def parse_date(raw):
    """Local tournament date; the time zone is ignored because features work at day level."""
    match = re.search(r"([A-Z][a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4})", raw)
    if match:
        for fmt in ("%B %d %Y", "%b %d %Y"):
            try:
                return datetime.strptime(" ".join(match.groups()), fmt).date().isoformat()
            except ValueError:
                pass
    match = re.search(r"\d{4}-\d{2}-\d{2}", raw)
    return match.group(0) if match else ""


# ---------- roster ----------

# Teams that took over another team's lineup mid-tournament (from notes on the wiki).
# The wiki lists the new lineup; before this date they played with the lineup marked "former".
TAKEOVERS = {
    "team yandex": ("BetBoom Rise of Legends/Season 10", "2026-08-27"),
    "cyberhero": ("BetBoom Rise of Legends/Season 10", "2026-07-29"),
}


def person(team, name, link, role, starter, former=False):
    """`role` can be "roam, captain"; the first part that is a lane wins."""
    role = next((LANE_NAMES[r.strip()] for r in role.split(",") if r.strip() in LANE_NAMES), role)
    return {"team": team, "player": player_key(name, link), "name": name, "role": role,
            "starter": starter and role in LANES, "former": former}


def parse_team_card(card):
    team = team_key(value(card, "team"))
    rows = []
    for param in card.params:
        match = re.fullmatch(r"(?:t(\d))?p(\d+)", str(param.name).strip())
        name = param.value.strip_code().strip()
        if not match or not name:
            continue
        tab, number = match.group(1) or "1", int(match.group(2))
        prefix = "" if tab == "1" else f"t{tab}"
        role = value(card, f"{prefix}pos{number}").lower()
        starter = tab == "1" and number <= 5
        if starter and not role:
            role = LANES[number - 1]
        rows.append(person(team, name, value(card, f"{prefix}p{number}link"), role, starter))
    return rows


def parse_participant(opponent):
    team = team_key(value(opponent, "1"))
    rows, starters = [], 0
    for p in templates(opponent.get("players").value, "person"):
        name = value(p, "1")
        role = value(p, "role").lower()
        starter = value(p, "type") != "staff" and value(p, "status") != "sub" and value(p, "played") != "false"
        if starter:
            if not role and starters < 5:
                role = LANES[starters]
            starters += 1
        rows.append(person(team, name, value(p, "link"), role, starter, value(p, "status") == "former"))
    return rows


def parse_rosters(code):
    rows = []
    for card in templates(code, "teamcard"):
        rows += parse_team_card(card)
    for opponent in templates(code, "opponent"):
        if opponent.has("players"):
            rows += parse_participant(opponent)
    return rows


def lineup_of(roster, team, former=False):
    """role -> player for the starters, plus the coach. `former` selects the lineup before it was replaced."""
    rows = [r for r in roster if r["team"] == team]
    players = {}
    for r in rows:
        if r["starter"] and not former:
            players.setdefault(r["role"], r["player"])
        elif r["starter"] and r["former"]:
            players[r["role"]] = r["player"]  # players who left earlier are listed higher up
    coaches = [r["player"] for r in rows if "coach" in r["role"]]
    head = [r["player"] for r in rows if r["role"] == "head coach"]
    return players, (head or coaches or [""])[0]


# ---------- match ----------

def opponent_of(match, n):
    if not match.has(f"opponent{n}"):
        return "", []
    code = match.get(f"opponent{n}").value
    found = templates(code, "teamopponent", "opponent")
    if not found:
        return "", []
    swaps = []
    for sub in templates(code, "substitution"):
        players = {}
        for side in ("in", "out"):
            inner = templates(sub.get(side).value, "opponentplayer") if sub.has(side) else []
            players[side] = (player_key(value(inner[0], "1"), value(inner[0], "link")) if inner
                             else player_key(value(sub, side)))
        swaps.append((players["in"], players["out"]))
    return team_key(value(found[0], "1")), swaps


def parse_matches(code, heroes, roster, page, stats):
    rows = []
    by_name = {player_key(r["name"]): r["player"] for r in roster}
    for index, match in enumerate(templates(code, "match")):
        raw_date = value(match, "date")
        teams = []
        for n in (1, 2):
            team, swaps = opponent_of(match, n)
            root, taken_over = TAKEOVERS.get(team, ("", ""))
            former = bool(root) and page.startswith(root) and parse_date(raw_date) < taken_over
            players, coach = lineup_of(roster, team, former)
            for incoming, outgoing in swaps:
                incoming, outgoing = by_name.get(incoming, incoming), by_name.get(outgoing, outgoing)
                lane = next((l for l, p in players.items() if p == outgoing), None)
                if lane:
                    players[lane] = incoming
                else:
                    stats["substitusi tidak cocok roster"] += 1
            # The wiki sometimes lists one player in two roles; the second one is treated as unknown.
            seen = [players.get(lane) for lane in LANES]
            players = {lane: p for i, (lane, p) in enumerate(zip(LANES, seen)) if p and p not in seen[:i]}
            teams.append((team, players, coach))
        for param in match.params:
            number = re.fullmatch(r"map(\d+)", str(param.name).strip())
            found = templates(param.value, "map") if number else []
            if not found:
                continue
            game = found[0]
            picks = {(t, i): value(game, f"t{t}h{i}") for t in (1, 2) for i in range(1, 6)}
            if value(game, "finished") == "skip" or not any(picks.values()):
                stats["map kosong/skip"] += 1
                continue
            row = {"page": page, "match": index, "game": int(number.group(1)), "date": parse_date(raw_date),
                   "side1": value(game, "team1side").lower(), "winner": value(game, "winner"),
                   "mvp": value(match, "mvp"), "bestof": value(match, "bestof"),
                   "minutes": parse_length(value(game, "length"))}
            for t, (team, players, coach) in enumerate(teams, 1):
                row[f"team{t}"], row[f"coach{t}"] = team, coach
                for i, lane in enumerate(LANES, 1):
                    row[f"t{t}_{lane}"] = heroes.resolve(picks[t, i])
                    row[f"t{t}_{lane}_player"] = players.get(lane, "")
                for i in range(1, 6):
                    row[f"t{t}_ban{i}"] = heroes.resolve(value(game, f"t{t}b{i}"))
            rows.append(row)
    return rows


def parse_length(raw):
    """"13:07" -> minutes; "" if empty, a default, or a typo."""
    match = re.fullmatch(r"(\d{1,2})[:.;]([0-5]\d)", raw)
    minutes = int(match[1]) + int(match[2]) / 60 if match else 0
    return round(minutes, 2) if minutes >= 4 else ""


def parse_hero(name, text):
    """Hero attributes from the infobox, plus how often each damage type is mentioned in the skill descriptions."""
    info = templates(parse_wiki(text), "infobox hero")
    if not info:
        return None
    roles = [r.strip().lower() for key in ("primaryrole", "secondaryrole") for r in [value(info[0], key)] if r]
    specialties = [s for n in ("", 1, 2, 3) for s in [value(info[0], f"specialty{n}").lower()] if s]
    return {"hero": name, "roles": "|".join(roles), "specialties": "|".join(specialties),
            "hp": value(info[0], "hp"), "physical": len(re.findall("physical damage", text, re.I)),
            "magic": len(re.findall("magic damage", text, re.I))}


def problems(row):
    picks = [row[f"t{t}_{lane}"] for t in (1, 2) for lane in LANES]
    if not all(picks):
        return "pick tidak lengkap"
    if len(set(picks)) < 10:
        return "hero ganda"
    if set(picks) & {row[f"t{t}_ban{i}"] for t in (1, 2) for i in range(1, 6)}:
        return "hero di-ban sekaligus di-pick"
    if row["winner"] not in ("1", "2"):
        return "tanpa pemenang"
    if row["side1"] not in ("blue", "red"):
        return "tanpa side"
    if not row["date"]:
        return "tanpa tanggal"
    if not row["team1"] or not row["team2"]:
        return "tanpa nama tim"
    return ""


def separate_women(root, rows, columns):
    """National teams and some organizations use the same name for their men's and women's teams."""
    if "women" in root.lower():
        for row in rows:
            for column in columns:
                row[column] += " (putri)"


def main():
    if not INDEX.exists():
        sys.exit("Jalankan dulu: uv run python -m mlbb.fetch")
    heroes = HeroNames(json.loads(HEROES.read_text(encoding="utf-8")))
    with INDEX.open(encoding="utf-8") as f:
        index = list(csv.DictReader(f))

    stats, dropped, games, rosters = Counter(), Counter(), [], {}
    for entry in index:
        root = entry["root"]
        if root not in rosters:
            rosters[root] = parse_rosters(parse_wiki(read_page(root)))
        try:
            rows = parse_matches(parse_wiki(read_page(entry["page"])), heroes, rosters[root], entry["page"], stats)
        except ValueError as error:
            sys.exit(f"{entry['page']}: {error}")
        separate_women(root, rows, ["team1", "team2"])
        for row in rows:
            reason = problems(row)
            if reason:
                dropped[reason] += 1
            else:
                games.append({"root": root, "tournament": entry["tournament"], "tier": entry["tier"], **row})

    games = pd.DataFrame(games).sort_values(["date", "page", "match", "game"])
    # Two games with the exact same 20 heroes are a copy-paste on the wiki; which one is right is unknown.
    copied = games.duplicated([c for c in games if re.fullmatch(r"t\d_(\w+)", c) and not c.endswith("_player")], keep=False)
    dropped["draft tersalin"] = int(copied.sum())
    games = games[~copied]
    games.to_csv(GAMES, index=False)
    for root, rows in rosters.items():
        separate_women(root, rows, ["team"])
    pd.DataFrame([{"root": root, **r} for root, rows in rosters.items() for r in rows]).to_csv(ROSTERS, index=False)
    info = {name: parse_hero(name, read_page(name) or "") for name in sorted(set(heroes.aliases.values()))}
    pd.DataFrame([row for row in info.values() if row]).to_csv(HERO_INFO, index=False)
    if missing := [name for name, row in info.items() if not row]:
        print("Hero tanpa halaman atribut:", ", ".join(missing))
    print(f"{len(games)} game dari {games.root.nunique()} turnamen -> {GAMES}")
    print("Tidak dipakai:", dict(dropped) or "tidak ada")
    print("Catatan:", dict(stats))
    known = {(root, r["team"]) for root, rows in rosters.items() for r in rows}
    unknown = Counter((root, team) for t in "12" for root, team in zip(games.root, games[f"team{t}"])
                      if (root, team) not in known)
    if unknown:
        print("Tim tanpa roster, mungkin ejaan baru untuk TEAM_ALIASES:")
        for (root, team), count in unknown.most_common():
            print(f"  {team} ({count} game) di {root}")
    picks = pd.concat([games[["date", f"team{t}", f"t{t}_{lane}_player"]].set_axis(["date", "team", "player"], axis=1)
                       for t in "12" for lane in LANES]).query("player != ''").drop_duplicates()
    if clashes := sorted(set(picks[picks.duplicated(["date", "player"])].player)):
        print("Player di dua tim pada hari yang sama; cek roster, TAKEOVERS, atau nama kembar:", ", ".join(clashes))


if __name__ == "__main__":
    main()
