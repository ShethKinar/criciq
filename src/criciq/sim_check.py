"""Check the simulator against real matches from seasons its ratings never saw."""

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_DIR, TEST_SEASONS, VALID_SEASONS
from .simulator import State, plan_overs, simulate
from .win_model import calibration_error, score

CHECK_OVERS = (6, 10, 15)


def _situations(con, seasons) -> list[dict]:
    """State at the end of overs 6, 10 and 15, with only what a captain would know at that moment."""
    seasons = ",".join(map(str, seasons))
    balls = con.execute(
        f"""SELECT b.*, m.winner, m.par FROM balls b JOIN matches m USING (match_id)
            WHERE m.season IN ({seasons}) AND m.result = 'win' AND m.method IS NULL AND b.innings <= 2
            ORDER BY b.match_id, b.innings, b.seq"""
    ).df()
    squads = con.execute("SELECT match_id, team, player_id FROM squads").df()
    squads = squads.groupby(["match_id", "team"]).player_id.agg(list)
    totals = balls[balls.innings == 1].groupby("match_id").runs_total.sum()
    found = []
    for (match_id, innings), g in balls.groupby(["match_id", "innings"]):
        for over in CHECK_OVERS:
            past, future = g[g.over < over], g[g.over >= over]
            if future.empty or past.over.max() != over - 1:
                continue
            out = set(past.player_out_id.dropna())
            first = future.iloc[0]
            spells = past.groupby("bowler_id").over.nunique().to_dict()
            found.append(
                {
                    "match_id": match_id,
                    "innings": innings,
                    "over": over,
                    "runs": int(past.runs_total.sum()),
                    "wickets": int(past.wickets.sum()),
                    "target": int(totals[match_id]) + 1 if innings == 2 else None,
                    "crease": [first.batter_id, first.non_striker_id],
                    "out": out,
                    "bat_squad": squads[(match_id, first.batting_team)],
                    "bowl_squad": squads[(match_id, first.bowling_team)],
                    "spells": spells,
                    "previous": past.iloc[-1].bowler_id,
                    "par": float(first.par),
                    "final": int(g.runs_total.sum()),
                    "won": int(first.winner == first.batting_team),
                }
            )
    return found


def _bowling_options(r, s) -> dict[int, int]:
    """Bowlers used so far, topped up with squad members who have bowled most in the past."""
    options = dict(s["spells"])
    regulars = sorted(s["bowl_squad"], key=lambda p: -r.balls_bowled[r.row(p)])
    for p in regulars[:6]:
        options.setdefault(p, 0)
    return {r.row(p): min(n, 4) for p, n in options.items()}


def evaluate(
    con, sims: int = 1000, seasons=TEST_SEASONS, ratings_file="ratings_before_test.joblib", day_spread=None
) -> dict:
    r = joblib.load(MODEL_DIR / ratings_file)
    rows = []
    for n, s in enumerate(_situations(con, seasons)):
        waiting = [p for p in s["bat_squad"] if p not in s["out"] and p not in s["crease"]]
        waiting.sort(key=lambda p: -r.balls_faced[r.row(p)])
        order = [r.row(p) for p in s["crease"] + waiting]
        previous = r.row(s["previous"])
        plan = plan_overs(r, _bowling_options(r, s), s["over"], previous)
        if plan is None or s["wickets"] > 9:
            continue
        res = simulate(
            r,
            order,
            plan,
            State(s["runs"], s["wickets"], s["over"] * 6, s["target"], s["par"]),
            sims,
            n,
            day_spread,
        )
        low, high = np.percentile(res.runs, [10, 90])
        rows.append(
            {
                "innings": s["innings"],
                "over": s["over"],
                "won": s["won"],
                "p": res.value.mean(),
                "final": s["final"],
                "mean": res.runs.mean(),
                "covered": low <= s["final"] <= high,
            }
        )
    d = pd.DataFrame(rows)
    first, chase = d[d.innings == 1], d[d.innings == 2]
    return {
        "sims_per_state": sims,
        "chases": {"states": len(chase), **score(chase.won, chase.p.clip(0.005, 0.995))},
        "chase_mean_p": round(float(chase.p.mean()), 3),
        "chase_actual": round(float(chase.won.mean()), 3),
        "chase_calibration_error": round(calibration_error(chase.won, chase.p), 4),
        "first_innings": {
            "states": len(first),
            "bias_runs": round(float((first["mean"] - first.final).mean()), 1),
            "mean_abs_error": round(float((first["mean"] - first.final).abs().mean()), 1),
            "coverage_of_80pct_interval": round(float(first.covered.mean()), 3),
        },
    }


def tune(con, spreads=(0.0, 0.05, 0.1, 0.15, 0.2)) -> dict:
    """Pick the day-to-day spread on validation seasons only."""
    return {d: evaluate(con, 300, VALID_SEASONS, "ratings_before_valid.joblib", d) for d in spreads}
