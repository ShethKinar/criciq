"""Ball-by-ball win probability for the batting side.

One model per innings, because the question differs: "is this score enough?" vs "can they get there?".
"""

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .config import MODEL_DIR, SEED, TEST_SEASONS, TRAIN_UNTIL, VALID_SEASONS
from .outcomes import OUTCOME_SQL, THETAS, chase_table, context_rates, level_curve, tilt_rates

MODEL_PATH = MODEL_DIR / "win_model.joblib"

# State BEFORE each ball. Ties, no-results and rain-adjusted matches are left out of modelling:
# their label or their number of overs does not mean the same thing.
STATE_SQL = f"""
SELECT b.match_id, m.season, b.innings, b.over, {OUTCOME_SQL} AS outcome,
       coalesce(sum(runs_total) OVER w, 0)::INT AS runs,
       coalesce(sum(wickets) OVER w, 0)::INT AS wickets_lost,
       coalesce(sum((wides = 0 AND noballs = 0)::INT) OVER w, 0)::INT AS balls_bowled,
       t.total + 1 AS target, m.par,
       CASE b.innings WHEN 1 THEN m.elo1 - m.elo2 ELSE m.elo2 - m.elo1 END AS elo_diff,
       (m.winner = b.batting_team)::INT AS won
FROM balls b JOIN matches m USING (match_id)
JOIN (SELECT match_id, sum(runs_total)::INT AS total FROM balls WHERE innings = 1 GROUP BY 1) t USING (match_id)
WHERE m.result = 'win' AND m.method IS NULL AND b.innings <= 2
WINDOW w AS (PARTITION BY b.match_id, b.innings ORDER BY b.seq ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
ORDER BY m.date, b.match_id, b.innings, b.seq
"""

# +1: more of this can only help the batting side. -1: can only hurt. Stops nonsense in rare states.
FEATURES = {
    1: {"balls_left": 0, "wickets_left": 1, "runs_vs_par": 1, "projected_vs_par": 1, "elo_diff": 1},
    2: {
        "chase_logit": 1,
        "balls_left": 0,
        "wickets_left": 1,
        "required_rate": -1,
        "target_vs_par": -1,
        "elo_diff": 1,
    },
}
PAR_PACE = (0.62, 0.38)  # share of a par innings scored linearly / by wickets-in-hand acceleration


def add_features(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    s["balls_left"] = (120 - s.balls_bowled).clip(1, 120)
    s["wickets_left"] = 10 - s.wickets_lost
    used = 1 - s.balls_left / 120
    par_now = s.par * (PAR_PACE[0] * used + PAR_PACE[1] * used**2) / sum(PAR_PACE)
    s["runs_vs_par"] = s.runs - par_now
    # Remaining par runs, scaled down as wickets fall.
    s["projected_vs_par"] = s.runs + (s.par - par_now) * (s.wickets_left / 10) ** 0.35 - s.par
    s["runs_needed"] = (s.target - s.runs).clip(lower=0)
    s["required_rate"] = (6 * s.runs_needed / s.balls_left).clip(upper=36)
    s["target_vs_par"] = s.target - s.par
    return s


def load_states(con) -> pd.DataFrame:
    return add_features(con.execute(STATE_SQL).df())


def make_logistic():
    return make_pipeline(
        SplineTransformer(n_knots=5, degree=3, extrapolation="linear"),
        StandardScaler(),
        LogisticRegression(alpha=50, max_iter=2000),
    )


def make_boosting(innings: int, leaf: int = 400, iters: int = 150):
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=iters,
        max_leaf_nodes=12,
        min_samples_leaf=leaf,
        l2_regularization=20,
        monotonic_cst=list(FEATURES[innings].values()),
        random_state=SEED,
    )


class ChaseOdds:
    """Dynamic-programming chase odds at the scoring level of the venue and period.

    A table built from 2022 rates would call every 2026 chase harder than it is, so one table is kept per
    scoring level and each match reads the level given by its par score.
    """

    def __init__(self, rates: np.ndarray):
        self.pars = level_curve(rates)
        self.tables = np.stack([chase_table(tilt_rates(rates, t)) for t in THETAS]).astype(np.float32)

    def logit(self, s: pd.DataFrame) -> np.ndarray:
        left = s.balls_left.to_numpy(int)
        wickets = s.wickets_left.clip(0, 10).to_numpy(int)
        needed = s.runs_needed.clip(0, self.tables.shape[3] - 1).to_numpy(int)
        position = np.interp(s.par, self.pars, np.arange(len(self.pars)))
        low = np.minimum(position.astype(int), len(self.pars) - 2)
        share = position - low
        p = (1 - share) * self.tables[low, left, wickets, needed]
        p = np.clip(p + share * self.tables[low + 1, left, wickets, needed], 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))


@dataclass
class WinModel:
    models: dict  # innings -> list of fitted classifiers whose probabilities are averaged
    odds: ChaseOdds  # chase odds for average players, from the same training seasons

    def predict(self, states: pd.DataFrame) -> np.ndarray:
        states = states.assign(chase_logit=self.odds.logit(states))
        out = np.empty(len(states))
        for innings, members in self.models.items():
            mask = (states.innings == innings).to_numpy()
            if mask.any():
                x = states.loc[mask, list(FEATURES[innings])]
                out[mask] = np.mean([m.predict_proba(x)[:, 1] for m in members], axis=0)
        # Settled positions are facts, not predictions.
        chase = (states.innings == 2).to_numpy()
        won = chase & (states.runs_needed == 0).to_numpy()
        lost = chase & ~won & ((states.wickets_left <= 0) | (states.balls_bowled >= 120)).to_numpy()
        out[won], out[lost] = 1.0, 0.0
        return out

    def predict_one(self, innings, runs, wickets, balls_bowled, target=None, par=175.0, elo_diff=0.0) -> float:
        row = pd.DataFrame(
            [
                {
                    "innings": innings,
                    "runs": runs,
                    "wickets_lost": wickets,
                    "balls_bowled": balls_bowled,
                    "target": target if target is not None else par + 1,
                    "par": par,
                    "elo_diff": elo_diff,
                }
            ]
        )
        return float(self.predict(add_features(row))[0])


CANDIDATES = {
    "logistic": lambda i: [make_logistic()],
    "boosting": lambda i: [make_boosting(i)],
    "blend": lambda i: [make_logistic(), make_boosting(i)],
}


def fit(states: pd.DataFrame, kind: str) -> WinModel:
    recent = states[states.season > states.season.max() - 4]
    rates = context_rates(recent.over.to_numpy(), recent.wickets_lost.to_numpy(), recent.outcome.to_numpy())
    odds = ChaseOdds(rates)
    states = states.assign(chase_logit=odds.logit(states))
    models = {}
    for innings, cols in FEATURES.items():
        part = states[states.innings == innings]
        models[innings] = [m.fit(part[list(cols)], part.won) for m in CANDIDATES[kind](innings)]
    return WinModel(models, odds)


def baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """What a scoreboard-only fan would do: win rate of similar run-rate and wickets situations."""

    def bucket(s):
        rate = np.where(s.innings == 2, s.required_rate, 6 * s.runs / s.balls_bowled.clip(lower=1))
        return pd.DataFrame(
            {"i": s.innings, "r": np.clip(rate // 2, 0, 9), "w": s.wickets_lost // 3}, index=s.index
        )

    table = bucket(train).assign(won=train.won).groupby(["i", "r", "w"]).won.agg(["sum", "count"])
    joined = bucket(test).join(table, on=["i", "r", "w"]).fillna(0)
    return ((joined["sum"] + 25) / (joined["count"] + 50)).to_numpy()


def calibration_error(y, p, bins: int = 10) -> float:
    idx = np.minimum((np.asarray(p) * bins).astype(int), bins - 1)
    y, p = np.asarray(y), np.asarray(p)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in np.unique(idx)))


def score(y, p) -> dict[str, float]:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {
        "log_loss": round(log_loss(y, p), 4),
        "brier": round(brier_score_loss(y, p), 4),
        "auc": round(roc_auc_score(y, p), 4),
        "calibration_error": round(calibration_error(y, p), 4),
    }


def paired_match_bootstrap(match_ids, loss_a, loss_b, rounds: int = 2000) -> dict[str, float]:
    """95% interval for mean(loss_a - loss_b), resampling whole matches.

    Balls in one match share one result, so treating them as independent would fake certainty.
    """
    g = pd.DataFrame({"m": np.asarray(match_ids), "d": np.asarray(loss_a) - np.asarray(loss_b)}).groupby("m").d
    sums, counts = g.sum().to_numpy(), g.count().to_numpy()
    pick = np.random.default_rng(SEED).integers(0, len(sums), (rounds, len(sums)))
    draws = sums[pick].sum(1) / counts[pick].sum(1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"mean": round(sums.sum() / counts.sum(), 4), "low": round(low, 4), "high": round(high, 4)}


def point_loss(y, p):
    y, p = np.asarray(y), np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def train_and_evaluate(con) -> tuple[dict, pd.DataFrame]:
    states = load_states(con)
    train = states[states.season <= TRAIN_UNTIL]
    valid = states[states.season.isin(VALID_SEASONS)]
    test = states[states.season.isin(TEST_SEASONS)].copy()

    validation = {k: score(valid.won, fit(train, k).predict(valid)) for k in CANDIDATES}
    chosen = min(validation, key=lambda k: validation[k]["log_loss"])

    history = states[states.season < min(TEST_SEASONS)]
    test["p"] = fit(history, chosen).predict(test)
    test["p_base"] = baseline(history, test)
    report = {
        "matches": {n: int(d.match_id.nunique()) for n, d in [("train", train), ("valid", valid), ("test", test)]},
        "validation": validation,
        "chosen": chosen,
        "test": {"model": score(test.won, test.p), "baseline": score(test.won, test.p_base)},
        "test_by_innings": {i: score(d.won, d.p) for i, d in test.groupby("innings")},
        "log_loss_gain_vs_baseline_95ci": paired_match_bootstrap(
            test.match_id, point_loss(test.won, test.p_base), point_loss(test.won, test.p)
        ),
    }
    # The app uses every season; the scores above come from the model that never saw the test seasons.
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(fit(states, chosen), MODEL_PATH)
    return report, test


def load_model() -> WinModel:
    return joblib.load(MODEL_PATH)
