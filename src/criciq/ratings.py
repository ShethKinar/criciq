"""Player ratings as ball-outcome tendencies, shrunk towards average when evidence is thin.

Each ball has one of K outcomes. The league has a base rate for every match context (over, wickets
down). A player is a set of multipliers on those rates, e.g. "hits sixes 1.6x as often as expected
from the situations he batted in". Multipliers start at 1.0 and move only as far as the sample earns.
"""

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_DIR, TEST_SEASONS, TRAIN_UNTIL, VALID_SEASONS
from .outcomes import (
    OUTCOME_SQL,
    RUNS,
    THETAS,
    WICKET,
    K,
    context_rates,
    counts,
    level_curve,
    scoring_tilt,
    wicket_bucket,
)
from .win_model import paired_match_bootstrap

RATINGS_PATH = MODEL_DIR / "ratings.joblib"

PHASES = ["powerplay (1-6)", "middle (7-15)", "death (16-20)"]
PRESSURE_EDGES = [6, 8, 10, 12, 15]  # required runs per over, second innings only
PRESSURE_LEVELS = len(PRESSURE_EDGES) + 2  # 0 = batting first
NEWCOMER_BALLS = 60

BALLS_SQL = f"""
SELECT b.match_id, m.season, b.innings, b.over, b.batter_id, b.bowler_id, b.runs_total,
       coalesce(sum(wickets) OVER w, 0)::INT AS down,
       coalesce(sum(runs_total) OVER w, 0)::INT AS runs_before,
       coalesce(sum((wides = 0 AND noballs = 0)::INT) OVER w, 0)::INT AS balls_before,
       t.total + 1 AS target, m.method IS NULL AS full_match, {OUTCOME_SQL} AS outcome
FROM balls b JOIN matches m USING (match_id)
JOIN (SELECT match_id, sum(runs_total)::INT AS total FROM balls WHERE innings = 1 GROUP BY 1) t USING (match_id)
WHERE b.innings <= 2
WINDOW w AS (PARTITION BY b.match_id, b.innings ORDER BY b.seq ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
ORDER BY m.date, b.match_id, b.innings, b.seq
"""


def phase_of(over):
    return np.digitize(over, [6, 15])


def pressure_level(needed, balls_left):
    """How hard the chase is pushing the batters: 1 (stroll) to 6 (over 15 an over)."""
    return 1 + np.digitize(6 * needed / np.maximum(balls_left, 1), PRESSURE_EDGES)


def load_balls(con) -> pd.DataFrame:
    b = con.execute(BALLS_SQL).df()
    level = pressure_level((b.target - b.runs_before).clip(lower=0), 120 - b.balls_before)
    b["pressure"] = np.where((b.innings == 2) & b.full_match, level, 0)
    return b


@dataclass
class Ratings:
    context: np.ndarray  # [over, wicket bucket, outcome], at the latest season's scoring level
    pressure: np.ndarray  # [pressure level, outcome] multipliers: batters attack when the rate climbs
    bat: np.ndarray  # [player, phase, outcome] multipliers; last two rows: newcomer, tail-ender
    bowl: np.ndarray  # last two rows: newcomer, average bowler
    index: dict  # player_id -> row
    balls_faced: np.ndarray
    balls_bowled: np.ndarray
    extras: dict = field(default_factory=dict)  # empirical run distributions of wides and no-balls

    levels: np.ndarray | None = None  # expected total at each theta, see outcomes.level_curve

    def theta(self, par: float | None) -> float:
        """How much more (or less) freely runs come at a ground with this par score."""
        return 0.0 if par is None else float(np.interp(par, self.levels, THETAS))

    @property
    def unknown(self) -> int:
        return len(self.index)

    @property
    def tail(self) -> int:
        return len(self.index) + 1

    def row(self, player_id) -> int:
        return self.index.get(player_id, self.unknown)

    def probabilities(self, bat_rows, bowl_rows, over, down, pressure=0, theta=0.0) -> np.ndarray:
        """Outcome probabilities per ball: context x batter x bowler, renormalised (the log5 idea)."""
        phase = phase_of(over)
        p = self.context[over, wicket_bucket(down)] * self.pressure[pressure]
        p = p * self.bat[bat_rows, phase] * self.bowl[bowl_rows, phase] * scoring_tilt(theta)
        return p / p.sum(-1, keepdims=True)


def _multipliers(player, phase, outcome, expected, weight, n_players, k_player, k_phase):
    """Two-step shrinkage: career tendency first, then phase tendency centred on the career one."""
    cell = player * len(PHASES) + phase
    shape = (n_players, len(PHASES), K)
    seen = counts(cell, outcome, weight, n_players * len(PHASES)).reshape(shape)
    exp = np.stack(
        [np.bincount(cell, weight * expected[:, k], n_players * len(PHASES)) for k in range(K)], axis=1
    ).reshape(shape)
    typical = np.average(expected, axis=0, weights=weight)
    overall = (seen.sum(1) + k_player * typical) / (exp.sum(1) + k_player * typical)
    return (seen + k_phase * typical * overall[:, None]) / (exp + k_phase * typical)


def _tilt(group, outcome, expected, weight, groups, strength=2000.0):
    """How each group's outcome rates differ from expectation, shrunk towards no difference."""
    seen = counts(group, outcome, weight, groups)
    exp = np.stack([np.bincount(group, weight * expected[:, k], groups) for k in range(K)], axis=1)
    typical = np.average(expected, axis=0, weights=weight)
    return (seen + strength * typical) / (exp + strength * typical)


def _normalise(p):
    return p / p.sum(-1, keepdims=True)


def fit_ratings(balls: pd.DataFrame, k_player=200.0, k_phase=300.0, half_life=2.0, tail_ids=()) -> Ratings:
    ids = pd.unique(pd.concat([balls.batter_id, balls.bowler_id]))
    index = {pid: i for i, pid in enumerate(ids)}
    n = len(ids)
    over, outcome, down = balls.over.to_numpy(), balls.outcome.to_numpy(), balls.down.to_numpy()
    phase, pressure = phase_of(over), balls.pressure.to_numpy()
    weight = 0.5 ** ((balls.season.max() - balls.season.to_numpy()) / half_life)

    # What an average player would have done: over and wickets, then the scoring level of that season
    # (2026 is not 2009), then the pressure of the chase. Players are judged against this.
    context = context_rates(over, down, outcome, weight)
    expected = context[over, wicket_bucket(down)]
    season = (balls.season - balls.season.min()).to_numpy()
    season_tilt = _tilt(season, outcome, expected, np.ones(len(balls)), season.max() + 1)
    expected = _normalise(expected * season_tilt[season])
    pressure_tilt = _tilt(pressure, outcome, expected, weight, PRESSURE_LEVELS)
    expected = _normalise(expected * pressure_tilt[pressure])

    bat_i = balls.batter_id.map(index).to_numpy()
    bowl_i = balls.bowler_id.map(index).to_numpy()
    args = (outcome, expected, weight)
    bat = _multipliers(bat_i, phase, *args, n, k_player, k_phase)
    bowl = _multipliers(bowl_i, phase, *args, n, k_player, k_phase)

    def group_multipliers(mask):
        if not mask.any():
            return np.ones((1, len(PHASES), K))
        zeros = np.zeros(mask.sum(), int)
        return _multipliers(zeros, phase[mask], outcome[mask], expected[mask], weight[mask], 1, 200, 300)

    # Somebody never seen before behaves like others did in their first balls, not like an average player.
    # Players already there in the first season on file are left out: they were not new.
    old_hands = set(balls[balls.season == balls.season.min()].batter_id)
    new_bat = (balls.groupby("batter_id").cumcount() < NEWCOMER_BALLS) & ~balls.batter_id.isin(old_hands)
    old_hands = set(balls[balls.season == balls.season.min()].bowler_id)
    new_bowl = (balls.groupby("bowler_id").cumcount() < NEWCOMER_BALLS) & ~balls.bowler_id.isin(old_hands)
    tail = balls.batter_id.isin(set(tail_ids)).to_numpy()

    extras = {}
    for name, code in (("wd", 7), ("nb", 8)):
        values = balls.runs_total[balls.outcome == code].clip(1, 7).value_counts(normalize=True).sort_index()
        extras[name] = (values.index.to_numpy(), values.to_numpy())
    context = _normalise(context * season_tilt[-1])
    return Ratings(
        context=context,
        pressure=pressure_tilt,
        bat=np.concatenate([bat, group_multipliers(new_bat.to_numpy()), group_multipliers(tail)]),
        bowl=np.concatenate([bowl, group_multipliers(new_bowl.to_numpy()), np.ones((1, len(PHASES), K))]),
        index=index,
        balls_faced=np.append(np.bincount(bat_i, minlength=n), [0, 0]),
        balls_bowled=np.append(np.bincount(bowl_i, minlength=n), [0, 0]),
        extras=extras,
        levels=level_curve(context),
    )


def tail_enders(con, until: int) -> list[str]:
    """Regular bowlers who hardly bat: at least 5 matches and under 8 balls faced per match."""
    return [
        r[0]
        for r in con.execute(
            """SELECT s.player_id FROM squads s JOIN matches m USING (match_id)
               LEFT JOIN batting b ON b.match_id = s.match_id AND b.player_id = s.player_id
               WHERE m.season <= ? GROUP BY 1
               HAVING count(*) >= 5 AND coalesce(sum(b.balls), 0) / count(*) < 3
                  AND s.player_id IN (SELECT player_id FROM bowling)""",
            [until],
        ).fetchall()
    ]


def ball_loss(ratings: Ratings, balls: pd.DataFrame, use_bat=True, use_bowl=True) -> np.ndarray:
    unknown = ratings.unknown
    bat = balls.batter_id.map(ratings.index).fillna(unknown).astype(int).to_numpy()
    bowl = balls.bowler_id.map(ratings.index).fillna(unknown).astype(int).to_numpy()
    over, bucket = balls.over.to_numpy(), wicket_bucket(balls.down.to_numpy())
    p = ratings.context[over, bucket] * ratings.pressure[balls.pressure.to_numpy()]
    if use_bat:
        p *= ratings.bat[bat, phase_of(over)]
    if use_bowl:
        p *= ratings.bowl[bowl, phase_of(over)]
    p /= p.sum(1, keepdims=True)
    return -np.log(p[np.arange(len(p)), balls.outcome.to_numpy()])


def head_to_head_loss(ratings: Ratings, history: pd.DataFrame, balls: pd.DataFrame, k_pair: float) -> np.ndarray:
    """Does the record of this exact batter against this exact bowler add anything?"""
    over = balls.over.to_numpy()
    p = ratings.probabilities(
        balls.batter_id.map(ratings.index).fillna(ratings.unknown).astype(int).to_numpy(),
        balls.bowler_id.map(ratings.index).fillna(ratings.unknown).astype(int).to_numpy(),
        over,
        balls.down.to_numpy(),
        balls.pressure.to_numpy(),
    )
    seen = pd.crosstab([history.batter_id, history.bowler_id], history.outcome).reindex(
        columns=range(K), fill_value=0
    )
    keys = pd.MultiIndex.from_frame(balls[["batter_id", "bowler_id"]])
    counts = seen.reindex(keys, fill_value=0).to_numpy()
    p = (counts + k_pair * p) / (counts.sum(1, keepdims=True) + k_pair)
    return -np.log(p[np.arange(len(p)), balls.outcome.to_numpy()])


GRID = [(kp, kph, hl) for kp in (100, 200, 400, 800) for kph in (150, 400, 1000) for hl in (1.0, 2.0, 4.0, 8.0)]


def train_and_evaluate(con) -> dict:
    balls = load_balls(con)
    train = balls[balls.season <= TRAIN_UNTIL]
    valid = balls[balls.season.isin(VALID_SEASONS)]
    test = balls[balls.season.isin(TEST_SEASONS)]

    tail = tail_enders(con, TRAIN_UNTIL)
    losses = {g: ball_loss(fit_ratings(train, *g, tail_ids=tail), valid).mean() for g in GRID}
    best = min(losses, key=losses.get)
    fitted = fit_ratings(train, *best, tail_ids=tail)
    pair = {k: head_to_head_loss(fitted, train, valid, k).mean() for k in (50, 200, 800, 3200)}
    best_pair = min(pair, key=pair.get)

    before = min(TEST_SEASONS) - 1
    history = balls[balls.season <= before]
    r = fit_ratings(history, *best, tail_ids=tail_enders(con, before))
    loss = {
        "context only": ball_loss(r, test, False, False),
        "+ batter": ball_loss(r, test, True, False),
        "+ bowler": ball_loss(r, test, False, True),
        "+ batter and bowler": ball_loss(r, test),
        "+ head-to-head record": head_to_head_loss(r, history, test, best_pair),
    }
    report = {
        "validation_log_loss": {
            "context only": round(float(ball_loss(fitted, valid, False, False).mean()), 4),
            "+ batter": round(float(ball_loss(fitted, valid, True, False).mean()), 4),
            "+ batter and bowler": round(float(losses[best]), 4),
        },
        "settings": dict(zip(("k_player", "k_phase", "half_life_seasons"), best, strict=True))
        | {"k_pair": best_pair},
        "test_balls": len(test),
        "test_log_loss": {k: round(float(v.mean()), 4) for k, v in loss.items()},
        "players_vs_context_95ci": paired_match_bootstrap(
            test.match_id, loss["context only"], loss["+ batter and bowler"]
        ),
        "head_to_head_extra_95ci": paired_match_bootstrap(
            test.match_id, loss["+ batter and bowler"], loss["+ head-to-head record"]
        ),
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted, MODEL_DIR / "ratings_before_valid.joblib")
    joblib.dump(r, MODEL_DIR / "ratings_before_test.joblib")
    joblib.dump(fit_ratings(balls, *best, tail_ids=tail_enders(con, 9999)), RATINGS_PATH)
    return report


def load_ratings() -> Ratings:
    return joblib.load(RATINGS_PATH)


def expected_ball(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expected runs and wicket chance of a ball with these outcome probabilities."""
    return p @ RUNS, p[..., WICKET]
