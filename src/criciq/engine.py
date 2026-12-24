"""One front door to the data and models, shared by the web app and the AI agent."""

import re
import threading

import duckdb
import pandas as pd

from . import ratings, retrieval, simulator, win_model
from .config import DB_PATH
from .data import connect

SQL_ROW_LIMIT = 50
SQL_SECONDS = 10


class UserError(ValueError):
    """A problem the user (or the agent) can fix, worded so they can."""


def parse_overs(overs: float | str) -> int:
    """11.3 means 11 overs and 3 balls, so 69 balls."""
    match = re.fullmatch(r"(\d{1,2})(?:\.([0-5]))?0*", str(overs).strip())
    if not match or int(match[1]) * 6 + int(match[2] or 0) > 120:
        raise UserError(f"'{overs}' is not a valid number of overs. Use 0 to 20, like 11 or 11.3 (0 to 5 balls).")
    return int(match[1]) * 6 + int(match[2] or 0)


class Engine:
    def __init__(self, db_path=DB_PATH):
        self._db = connect(db_path)
        self.win = win_model.load_model()
        self.ratings = ratings.load_ratings()
        self.index = retrieval.load_index()
        self.players = self.con.execute("SELECT * FROM players ORDER BY matches DESC, player_id").df()
        self.names = dict(zip(self.players.player_id, self.players.player, strict=True))
        # Newest name and par of every ground used since 2023.
        self.venues = self.con.execute(
            """SELECT arg_max(venue, date) AS venue, venue_id, arg_max(par, date) AS par, count(*)::INT AS matches
               FROM matches WHERE season >= 2023 GROUP BY venue_id ORDER BY matches DESC, venue"""
        ).df()
        self.league_par = float(
            self.con.execute(
                "SELECT avg(par) FROM (SELECT par FROM matches ORDER BY date DESC LIMIT 60)"
            ).fetchone()[0]
        )

    @property
    def con(self):
        """A fresh cursor each time: the web app serves several visitors from different threads."""
        return self._db.cursor()

    # ---- players ----
    def find_player(self, name: str) -> str:
        """Match 'Virat Kohli' to the scorecard name 'V Kohli'. Raises with suggestions when unsure."""
        wanted = " ".join(re.findall(r"[a-z]+", str(name).lower()))
        if not wanted:
            raise UserError("Give a player's name.")
        lower = self.players.player.str.lower()
        exact = self.players[lower == wanted]
        if len(exact):
            return exact.player_id.iloc[0]
        *first, last = wanted.split()
        same = self.players[lower.str.split().str[-1] == last]
        if first and len(same):
            initial = same[same.player.str.lower().str[0] == first[0][0]]
            # Two regulars can share a surname and initial (Rohit and Rahul Sharma): only pick a clear favourite.
            if len(initial) == 1 or (len(initial) > 1 and initial.matches.iloc[0] >= 2 * initial.matches.iloc[1]):
                return initial.player_id.iloc[0]
            same = initial if len(initial) else same
        elif len(same) == 1:
            return same.player_id.iloc[0]
        if len(same) == 0:
            words = set(wanted.split())
            near = self.players[[bool(words & set(p.split())) for p in lower]].player.head(6)
            hint = f" Did you mean: {', '.join(near)}?" if len(near) else ""
            raise UserError(f"No IPL player called '{name}'. Scorecards use initials, like 'V Kohli'.{hint}")
        raise UserError(f"'{name}' could be: {', '.join(same.player.head(6))}. Use one of these names.")

    def row(self, name: str) -> int:
        return self.ratings.row(self.find_player(name))

    def name_of(self, row: int) -> str:
        if not hasattr(self, "_rows"):
            self._rows = {i: self.names[pid] for pid, i in self.ratings.index.items()}
        return self._rows.get(row, "unknown player")

    def par_for(self, venue: str | None) -> float:
        if not venue:
            return self.league_par
        hit = self.venues[self.venues.venue.str.contains(venue.strip(), case=False, regex=False)]
        if hit.empty:
            raise UserError(f"Unknown ground '{venue}'. Known: {'; '.join(self.venues.venue)}.")
        return float(hit.par.iloc[0])

    # ---- predictions ----
    def win_probability(self, innings, runs, wickets, overs, target=None, venue=None) -> dict:
        balls = parse_overs(overs)
        if innings not in (1, 2):
            raise UserError("innings must be 1 or 2.")
        if innings == 2 and not target:
            raise UserError("A chase needs a target.")
        if not 0 <= wickets <= 10 or runs < 0:
            raise UserError("Wickets must be 0 to 10 and runs cannot be negative.")
        if innings == 1 and (balls == 120 or wickets == 10):
            raise UserError("The first innings is over. Ask about the chase instead, with 0 runs and the target.")
        par = self.par_for(venue)
        p = self.win.predict_one(innings, runs, wickets, balls, target if innings == 2 else None, par)
        out = {"batting_side_win_probability": round(p, 3), "ground_par_score": round(par)}
        if innings == 2:
            left, need = 120 - balls, max(target - runs, 0)
            out |= {"runs_needed": need, "balls_left": left}
            out["required_rate"] = round(6 * need / left, 2) if left else None
        return out

    def player_profile(self, name: str) -> dict:
        pid = self.find_player(name)
        doc = next(d for d in self.index.documents if d.id == f"player:{pid}")
        r = self.ratings
        row, average = r.row(pid), len(r.bowl) - 1
        out = {"player": self.names[pid], "summary": doc.text}
        if r.balls_faced[row] >= 60:
            out["batting_vs_average_bowler"] = simulator.matchup(r, row, average)
        if r.balls_bowled[row] >= 60:
            typical = self.typical_batter
            out["bowling_vs_typical_batter"] = simulator.matchup(r, typical, row)
        return out

    @property
    def typical_batter(self) -> int:
        """A regular batter whose overall rating is closest to the middle of all regular batters."""
        if not hasattr(self, "_typical"):
            r = self.ratings
            regular = [i for i in range(r.unknown) if r.balls_faced[i] >= 600]
            pace = [simulator.matchup(r, i, len(r.bowl) - 1)[1]["runs_per_over"] for i in regular]
            self._typical = sorted(zip(pace, regular, strict=True))[len(regular) // 2][1]
        return self._typical

    def matchup(self, batter: str, bowler: str) -> dict:
        b, w = self.find_player(batter), self.find_player(bowler)
        faced = self.con.execute(
            """SELECT count(*) FILTER (wides = 0)::INT, coalesce(sum(runs_batter), 0)::INT,
                      coalesce(sum(bowler_wickets), 0)::INT
               FROM balls WHERE batter_id = ? AND bowler_id = ? AND innings <= 2""",
            [b, w],
        ).fetchone()
        return {
            "batter": self.names[b],
            "bowler": self.names[w],
            "predicted": simulator.matchup(self.ratings, self.ratings.row(b), self.ratings.row(w)),
            "actual_record": dict(zip(("balls", "runs", "dismissals"), faced, strict=True)),
            "note": "Head-to-head records are small samples and did not improve predictions; trust 'predicted'.",
        }

    def _state(self, runs, wickets, overs, target, venue) -> simulator.State:
        try:
            return simulator.State(
                int(runs), int(wickets), parse_overs(overs), target or None, self.par_for(venue)
            )
        except UserError:
            raise
        except ValueError as e:
            raise UserError(str(e)) from e

    def _bowlers(self, bowlers: list[dict]) -> dict[int, int]:
        out = {self.row(b["name"]): int(b.get("overs_bowled", 0)) for b in bowlers}
        if any(not 0 <= n <= 4 for n in out.values()):
            raise UserError("Each bowler has bowled between 0 and 4 overs.")
        return out

    def best_next_bowler(
        self, striker, non_striker, still_to_bat, bowlers, runs, wickets, overs,
        target=None, venue=None, last_over_by=None, sims=4000,
    ) -> dict:  # fmt: skip
        order = [self.row(n) for n in [striker, non_striker, *still_to_bat]]
        if len(set(order)) != len(order):
            raise UserError("The same batter is listed twice.")
        options = self._bowlers(bowlers)
        if set(order) & set(options):
            raise UserError("A player cannot bat and bowl for different sides at once.")
        previous = self.row(last_over_by) if last_over_by else None
        state = self._state(runs, wickets, overs, target, venue)
        try:
            ranked = simulator.compare_bowlers(self.ratings, order, options, state, previous, sims)
        except ValueError as e:
            raise UserError(str(e)) from e
        chase = state.target is not None
        rows = [
            {
                "bowler": self.name_of(r["row"]),
                ("batting_side_win_probability" if chase else "projected_total"): round(
                    r["value"], 3 if chase else 1
                ),
                "worse_than_best_by": round(r["gap"], 3 if chase else 1),
                "too_close_to_call": r["too_close"],
                "plan": [self.name_of(b) for b in r["plan"][state.over :]],
            }
            for r in ranked
        ]
        return {"measure": "lower is better for the bowling side", "simulations": sims, "options": rows}

    # ---- knowledge and data ----
    def search(self, query: str, k: int = 5, embed=None) -> list[dict]:
        return [{"id": d.id, "title": d.title, "text": d.text} for d in self.index.search(query, k, embed=embed)]

    def run_sql(self, sql: str, db_path=DB_PATH) -> pd.DataFrame:
        """Run one read-only SELECT, with no file or network access, a time limit and a row limit."""
        try:
            statements = duckdb.extract_statements(sql)
        except duckdb.Error as e:
            raise UserError(f"SQL error: {e}") from e
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise UserError("Only one SELECT statement is allowed.")
        with connect(db_path) as con:
            timer = threading.Timer(SQL_SECONDS, con.interrupt)
            timer.start()
            try:
                return con.execute(f"SELECT * FROM ({sql.strip().rstrip(';')}) LIMIT {SQL_ROW_LIMIT + 1}").df()
            except duckdb.Error as e:
                raise UserError(f"SQL error: {e}") from e
            finally:
                timer.cancel()
