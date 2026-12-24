"""Download Cricsheet JSON and load it into DuckDB as tidy match and ball tables."""

import json
import urllib.request
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

from .config import DATA_URL, DB_PATH, RAW_DIR

# Franchises that changed name but kept their identity.
TEAM_ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}
# A retired-hurt batter may return, so it does not cost the team a wicket.
NOT_A_WICKET = {"retired hurt", "retired not out"}
NOT_BOWLERS_WICKET = NOT_A_WICKET | {"run out", "retired out", "obstructing the field"}

ELO_K = 24
ELO_START = 1500.0
ELO_SEASON_CARRY = 0.67
PAR_WINDOW = 60  # recent first innings that define the current scoring level
VENUE_PRIOR = 10  # a venue's own history counts as much as this many average matches


def download(raw_dir: Path = RAW_DIR, url: str = DATA_URL) -> Path:
    """Fetch the match archive once and return the folder of JSON files."""
    target = raw_dir / "ipl"
    archive = raw_dir / "ipl_json.zip"
    if not any(target.glob("*.json")):
        target.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)
    return target


def canonical_team(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


def parse_match(match: dict, match_id: str) -> tuple[dict, list[dict], list[dict]]:
    """Turn one Cricsheet file into a match row, ball rows and squad rows."""
    info = match["info"]
    outcome = info["outcome"]
    people = info["registry"]["people"]
    venue_ids = info["registry"].get("venues", {})
    teams = [canonical_team(t) for t in info["teams"]]
    normal = [i for i in match["innings"] if not i.get("super_over")]
    date = info["dates"][0]
    batting_first = canonical_team(normal[0]["team"]) if normal else None
    winner = outcome.get("winner") or outcome.get("eliminator")

    row = {
        "match_id": match_id,
        "date": date,
        "season": int(date[:4]),
        "stage": info.get("event", {}).get("stage", "League"),
        "venue": info["venue"],
        "venue_id": venue_ids.get(info["venue"], info["venue"]),
        "city": info.get("city"),
        "team1": batting_first,
        "team2": next((t for t in teams if t != batting_first), None),
        "toss_winner": canonical_team(info["toss"]["winner"]),
        "toss_decision": info["toss"]["decision"],
        "winner": canonical_team(winner) if winner else None,
        "win_by_runs": outcome.get("by", {}).get("runs"),
        "win_by_wickets": outcome.get("by", {}).get("wickets"),
        "result": outcome.get("result", "win"),
        "method": outcome.get("method"),
        "player_of_match": ", ".join(info.get("player_of_match", [])),
    }

    balls = []
    for number, innings in enumerate(normal, start=1):
        batting = canonical_team(innings["team"])
        bowling = next(t for t in teams if t != batting)
        seq = 0
        for over in innings.get("overs", []):
            for ball in over["deliveries"]:
                extras = ball.get("extras", {})
                wickets = [w for w in ball.get("wickets", []) if w["kind"] not in NOT_A_WICKET]
                balls.append(
                    {
                        "match_id": match_id,
                        "innings": number,
                        "seq": seq,
                        "over": over["over"],
                        "batting_team": batting,
                        "bowling_team": bowling,
                        "batter": ball["batter"],
                        "batter_id": people[ball["batter"]],
                        "non_striker_id": people[ball["non_striker"]],
                        "bowler": ball["bowler"],
                        "bowler_id": people[ball["bowler"]],
                        "runs_batter": ball["runs"]["batter"],
                        "runs_total": ball["runs"]["total"],
                        "wides": extras.get("wides", 0),
                        "noballs": extras.get("noballs", 0),
                        "byes": extras.get("byes", 0),
                        "legbyes": extras.get("legbyes", 0),
                        "wickets": len(wickets),
                        "bowler_wickets": sum(w["kind"] not in NOT_BOWLERS_WICKET for w in wickets),
                        "wicket_kind": wickets[0]["kind"] if wickets else None,
                        "player_out_id": people.get(wickets[0]["player_out"]) if wickets else None,
                    }
                )
                seq += 1

    squads = [
        {"match_id": match_id, "team": canonical_team(team), "player": p, "player_id": people[p]}
        for team, players in info["players"].items()
        for p in players
    ]
    return row, balls, squads


def add_elo(matches: pd.DataFrame) -> pd.DataFrame:
    """Attach each team's rating as it stood BEFORE the match."""
    ratings: dict[str, float] = {}
    season = None
    before1, before2 = [], []
    for m in matches.itertuples():
        if m.season != season:
            ratings = {t: ELO_START + ELO_SEASON_CARRY * (r - ELO_START) for t, r in ratings.items()}
            season = m.season
        r1, r2 = ratings.get(m.team1, ELO_START), ratings.get(m.team2, ELO_START)
        before1.append(r1)
        before2.append(r2)
        if pd.notna(m.winner):
            expected = 1 / (1 + 10 ** ((r2 - r1) / 400))
            change = ELO_K * ((m.winner == m.team1) - expected)
            ratings[m.team1], ratings[m.team2] = r1 + change, r2 - change
    return matches.assign(elo1=before1, elo2=before2)


def add_par(matches: pd.DataFrame, first_totals: pd.Series) -> pd.DataFrame:
    """Expected first-innings score for this venue, using only earlier matches.

    par = recent league average + the venue's own deviation, shrunk towards zero.
    """
    recent: list[float] = []
    venue_dev: dict[str, list[float]] = {}
    pars = []
    for m in matches.itertuples():
        league = sum(recent[-PAR_WINDOW:]) / len(recent[-PAR_WINDOW:]) if recent else 160.0
        devs = venue_dev.get(m.venue_id, [])
        pars.append(league + sum(devs) / (len(devs) + VENUE_PRIOR))
        total = first_totals.get(m.match_id)
        if total is not None and m.method != "D/L" and m.result != "no result":
            recent.append(total)
            venue_dev.setdefault(m.venue_id, []).append(total - league)
    return matches.assign(par=pars)


SCHEMA_SQL = """
CREATE TABLE players AS
WITH seen AS (
    SELECT s.player_id, s.player, count(*) AS n, max(m.date) AS last_date
    FROM squads s JOIN matches m USING (match_id) GROUP BY ALL
)
SELECT player_id, arg_max(player, n) AS player, sum(n)::INT AS matches, max(last_date) AS last_match
FROM seen GROUP BY player_id;

CREATE TABLE batting AS
SELECT b.match_id, m.season, m.date, b.innings, b.batting_team AS team, b.bowling_team AS opponent,
       b.batter_id AS player_id, p.player,
       sum(runs_batter)::INT AS runs, count(*) FILTER (wides = 0)::INT AS balls,
       count(*) FILTER (runs_batter = 4)::INT AS fours, count(*) FILTER (runs_batter = 6)::INT AS sixes,
       EXISTS (SELECT 1 FROM balls o WHERE o.match_id = b.match_id AND o.innings = b.innings
               AND o.player_out_id = b.batter_id) AS dismissed
FROM balls b JOIN matches m USING (match_id) JOIN players p ON p.player_id = b.batter_id GROUP BY ALL;

CREATE TABLE bowling AS
SELECT b.match_id, m.season, m.date, b.innings, b.bowling_team AS team, b.batting_team AS opponent,
       b.bowler_id AS player_id, p.player,
       count(*) FILTER (wides = 0 AND noballs = 0)::INT AS balls,
       sum(runs_batter + wides + noballs)::INT AS runs_conceded, sum(bowler_wickets)::INT AS wickets
FROM balls b JOIN matches m USING (match_id) JOIN players p ON p.player_id = b.bowler_id GROUP BY ALL;
"""


def build_database(raw_dir: Path | None = None, db_path: Path = DB_PATH) -> dict[str, int]:
    raw_dir = raw_dir or download()
    matches, balls, squads = [], [], []
    for path in sorted(raw_dir.glob("*.json")):
        m, b, s = parse_match(json.loads(path.read_text()), path.stem)
        matches.append(m)
        balls.extend(b)
        squads.extend(s)

    ball_df, squad_df = pd.DataFrame(balls), pd.DataFrame(squads)
    match_df = pd.DataFrame(matches).sort_values(["date", "match_id"], ignore_index=True)
    first_totals = ball_df[ball_df.innings == 1].groupby("match_id").runs_total.sum()
    match_df = add_par(add_elo(match_df), first_totals)
    match_df["date"] = pd.to_datetime(match_df["date"])

    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    with duckdb.connect(str(db_path)) as con:
        for name, frame in {"matches": match_df, "balls": ball_df, "squads": squad_df}.items():
            con.register("frame", frame)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM frame")
            con.unregister("frame")
        con.execute("ALTER TABLE matches ALTER date TYPE DATE")
        con.execute(SCHEMA_SQL)
    return {"matches": len(match_df), "balls": len(ball_df)}


def connect(db_path: Path = DB_PATH) -> duckdb.DuckDBPyConnection:
    if not db_path.exists():
        raise FileNotFoundError("Database not built yet. Run: python -m criciq.build")
    # No writing, no reading other files, no network, and none of that can be switched back on by a query.
    config = {"enable_external_access": "false", "lock_configuration": "true"}
    return duckdb.connect(str(db_path), read_only=True, config=config)
