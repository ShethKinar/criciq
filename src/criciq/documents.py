"""Write the text library the assistant searches: match reports, player profiles, season summaries, notes."""

import re
from dataclasses import dataclass

import pandas as pd

from .config import KNOWLEDGE_DIR
from .win_model import WinModel, load_states


@dataclass
class Document:
    id: str
    kind: str
    title: str
    text: str


def day(d) -> str:
    return f"{d.day} {d:%b}, {d.year}"


def _knowledge() -> list[Document]:
    docs = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        for part in re.split(r"^## ", path.read_text(), flags=re.M)[1:]:
            title, body = part.split("\n", 1)
            slug = re.sub(r"\W+", "-", title.lower()).strip("-")
            docs.append(Document(f"note:{slug}", "note", title.strip(), body.strip()))
    return docs


def _turning_points(con, model: WinModel) -> dict[str, str]:
    """The over that moved the win probability most."""
    s = load_states(con)
    s["p"] = model.predict(s)
    s["p_first"] = s.p.where(s.innings == 1, 1 - s.p)  # always from the side that batted first
    starts = s.groupby(["match_id", "innings", "over"]).p_first.first().reset_index()
    starts["after"] = starts.groupby("match_id").p_first.shift(-1)
    starts["move"] = (starts.after - starts.p_first).abs()
    out = {}
    for r in starts.loc[starts.dropna(subset=["move"]).groupby("match_id").move.idxmax()].itertuples():
        half = "first" if r.innings == 1 else "second"
        out[r.match_id] = (
            f"Turning point: over {r.over + 1} of the {half} innings, when the model's win chance for the side "
            f"batting first went from {r.p_first:.0%} to {r.after:.0%}."
        )
    return out


def _matches(con, model) -> list[Document]:
    turning = _turning_points(con, model)
    totals = con.execute(
        """SELECT match_id, innings, batting_team, sum(runs_total)::INT AS r, sum(wickets)::INT AS w
           FROM balls WHERE innings <= 2 GROUP BY ALL ORDER BY innings"""
    ).df()
    totals = {k: list(g.itertuples()) for k, g in totals.groupby("match_id")}
    best_bat = (
        con.execute(
            """SELECT match_id, string_agg(player || ' ' || runs || ' (' || balls || ')', ', ' ORDER BY runs DESC) AS t
           FROM (SELECT * FROM batting WHERE innings <= 2
                 QUALIFY row_number() OVER (PARTITION BY match_id ORDER BY runs DESC, balls, player) <= 4)
           GROUP BY 1"""
        )
        .df()
        .set_index("match_id")
        .t
    )
    best_bowl = (
        con.execute(
            """SELECT match_id, string_agg(player || ' ' || wickets || '/' || runs_conceded, ', '
                  ORDER BY wickets DESC, runs_conceded) AS t
           FROM (SELECT * FROM bowling WHERE innings <= 2 AND wickets > 0
                 QUALIFY row_number() OVER (PARTITION BY match_id ORDER BY wickets DESC, runs_conceded, player) <= 3)
           GROUP BY 1"""
        )
        .df()
        .set_index("match_id")
        .t
    )
    docs = []
    for m in con.execute("SELECT * FROM matches ORDER BY date, match_id").df().itertuples():
        scores = ", ".join(f"{t.batting_team} {t.r}/{t.w}" for t in totals.get(m.match_id, []))
        if m.result == "no result":
            result = "No result."
        elif m.result == "tie":
            result = f"Match tied; {m.winner} won the Super Over."
        else:
            by_runs = pd.notna(m.win_by_runs)
            n = int(m.win_by_runs if by_runs else m.win_by_wickets)
            unit = "run" if by_runs else "wicket"
            result = f"{m.winner} won by {n} {unit}{'' if n == 1 else 's'}."
            if pd.notna(m.method):
                result += " Rain-affected (DLS)."
        name = "league match" if m.stage == "League" else m.stage
        parts = [
            f"IPL {m.season} {name}, {day(m.date)}, {m.venue}: {m.team1} v {m.team2}.",
            f"{m.toss_winner} won the toss and chose to {m.toss_decision}.",
            f"Scores: {scores}. {result}",
            f"Top scorers: {best_bat.get(m.match_id, 'none')}.",
            f"Best bowling: {best_bowl.get(m.match_id, 'none')}.",
            f"Player of the match: {m.player_of_match or 'not awarded'}.",
            turning.get(m.match_id, ""),
        ]
        title = f"IPL {m.season} {name}: {m.team1} v {m.team2}, {day(m.date)}"
        docs.append(Document(f"match:{m.match_id}", "match", title, " ".join(p for p in parts if p)))
    return docs


def _players(con) -> list[Document]:
    rows = con.execute(
        """
        WITH bat AS (SELECT player_id, sum(runs) AS runs, sum(balls) AS balls, sum(sixes) AS sixes,
                            sum(dismissed::INT) AS outs, max(runs) AS top, count(*) AS inns
                     FROM batting WHERE innings <= 2 GROUP BY 1),
        bowl AS (SELECT player_id, sum(wickets) AS wkts, sum(runs_conceded) AS conceded, sum(balls) AS bowled
                 FROM bowling WHERE innings <= 2 GROUP BY 1),
        sides AS (SELECT player_id, string_agg(team, ', ' ORDER BY first) AS teams, min(first) AS debut
                  FROM (SELECT player_id, team, min(m.season) AS first FROM squads JOIN matches m USING (match_id)
                        GROUP BY ALL) GROUP BY 1)
        SELECT p.*, bat.* EXCLUDE player_id, bowl.* EXCLUDE player_id, sides.teams, sides.debut
        FROM players p LEFT JOIN bat USING (player_id) LEFT JOIN bowl USING (player_id) JOIN sides USING (player_id)
        ORDER BY p.matches DESC, p.player_id"""
    ).df()
    docs = []
    for r in rows.itertuples():
        text = f"{r.player} played {r.matches} IPL match{'' if r.matches == 1 else 'es'} from {r.debut} to {r.last_match.year} for {r.teams}."
        if pd.notna(r.balls) and r.balls > 0:
            text += (
                f" Batting: {int(r.runs)} runs in {int(r.inns)} innings, strike rate {100 * r.runs / r.balls:.1f}, "
                f"highest score {int(r.top)}, {int(r.sixes)} sixes"
            )
            text += f", average {r.runs / r.outs:.1f}." if r.outs else "."
        if pd.notna(r.bowled) and r.bowled > 0:
            text += f" Bowling: {int(r.wkts)} wicket{'' if r.wkts == 1 else 's'}, economy {6 * r.conceded / r.bowled:.2f}."
        docs.append(Document(f"player:{r.player_id}", "player", f"Player profile: {r.player}", text))
    return docs


def _seasons(con) -> list[Document]:
    docs = []
    for (season,) in con.execute("SELECT DISTINCT season FROM matches ORDER BY 1").fetchall():

        def top(table, column, season=season):
            return con.execute(
                f"""SELECT player, sum({column})::INT AS n FROM {table} WHERE season = ? AND innings <= 2
                    GROUP BY player_id, player ORDER BY n DESC, player LIMIT 1""",
                [season],
            ).fetchone()

        n, average = con.execute(
            """SELECT count(DISTINCT match_id), avg(t) FROM (SELECT match_id, sum(runs_total) AS t
               FROM balls JOIN matches USING (match_id) WHERE season = ? AND innings = 1 GROUP BY 1)""",
            [season],
        ).fetchone()
        final = con.execute(
            "SELECT winner, CASE WHEN winner = team1 THEN team2 ELSE team1 END FROM matches "
            "WHERE season = ? AND stage = 'Final'",
            [season],
        ).fetchone()
        bat, bowl = top("batting", "runs"), top("bowling", "wickets")
        champion = f"{final[0]} won the title, beating {final[1]} in the final. " if final else ""
        text = (
            f"IPL {season} season summary. {champion}Most runs: {bat[0]} with {bat[1]}. "
            f"Most wickets: {bowl[0]} with {bowl[1]}. {n} matches, average first-innings score {average:.0f}."
        )
        docs.append(Document(f"season:{season}", "season", f"IPL {season} season summary", text))
    return docs


def build_documents(con, model: WinModel) -> list[Document]:
    return _knowledge() + _seasons(con) + _players(con) + _matches(con, model)
