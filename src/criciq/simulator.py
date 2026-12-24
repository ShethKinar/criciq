"""Play the rest of an innings thousands of times, ball by ball, and compare decisions."""

from dataclasses import dataclass

import numpy as np

from .config import SEED
from .outcomes import NO_BALL, RUNS, WICKET, WIDE
from .ratings import PHASES, Ratings, expected_ball, pressure_level

MAX_OVERS_EACH = 4
# Pitch, dew and form make whole innings drift together. Chosen on the 2023-24 seasons (sim_check.tune).
DAY_SPREAD = 0.1
WICKET_COST = 6.0  # rough runs value of a wicket, used only to plan the remaining overs


@dataclass
class State:
    runs: int
    wickets: int
    balls: int  # legal balls bowled
    target: int | None = None  # None while batting first
    par: float | None = None  # typical first-innings score at this ground, None for league average

    def __post_init__(self):
        if not 0 <= self.wickets <= 9:
            raise ValueError("Wickets must be between 0 and 9.")
        if not 0 <= self.balls < 120:
            raise ValueError("Balls bowled must be between 0 and 119.")
        if self.runs < 0:
            raise ValueError("Runs cannot be negative.")
        if self.target is not None and self.target <= self.runs:
            raise ValueError("The target has already been reached.")

    @property
    def over(self) -> int:
        return self.balls // 6


@dataclass
class Result:
    runs: np.ndarray
    wickets: np.ndarray
    value: np.ndarray  # batting side: final total, or 1 / 0.5 / 0 for win / tie / loss in a chase


def simulate(
    ratings: Ratings,
    order: list[int],
    plan: list[int],
    state: State,
    sims: int = 4000,
    seed: int = SEED,
    day_spread: float | None = None,
) -> Result:
    """order: batter rows, two at the crease first (striker, non-striker). plan: a bowler for each over."""
    needed = 11 - state.wickets
    order = np.array((list(order) + [ratings.tail] * needed)[:needed])
    plan = np.asarray(plan)
    rng = np.random.default_rng(seed)
    # The same random numbers are used for every option, so differences come from the decision, not luck.
    steps = (120 - state.balls) + 60
    draws, extra_draws = rng.random((steps, sims)), rng.random((steps, sims))

    spread = DAY_SPREAD if day_spread is None else day_spread
    theta = ratings.theta(state.par) + spread * rng.standard_normal(sims)

    runs = np.full(sims, state.runs)
    wkts = np.full(sims, state.wickets)
    balls = np.full(sims, state.balls)
    striker, partner = np.zeros(sims, int), np.ones(sims, int)
    next_in = np.full(sims, 2)
    (wd_val, wd_p), (nb_val, nb_p) = ratings.extras["wd"], ratings.extras["nb"]
    wd_cum, nb_cum = np.cumsum(wd_p), np.cumsum(nb_p)

    for u, e in zip(draws, extra_draws, strict=True):
        live = (balls < 120) & (wkts < 10)
        if state.target is not None:
            live &= runs < state.target
        i = np.flatnonzero(live)
        if not len(i):
            break
        over = balls[i] // 6
        pressure = 0 if state.target is None else pressure_level(state.target - runs[i], 120 - balls[i])
        p = ratings.probabilities(order[striker[i]], plan[over], over, wkts[i], pressure, theta[i])
        out = np.minimum((np.cumsum(p, 1) < u[i, None]).sum(1), p.shape[1] - 1)

        scored = RUNS[out].copy()
        wide, nb, wicket = out == WIDE, out == NO_BALL, out == WICKET
        scored[wide] = wd_val[np.minimum(np.searchsorted(wd_cum, e[i][wide]), len(wd_val) - 1)]
        scored[nb] = nb_val[np.minimum(np.searchsorted(nb_cum, e[i][nb]), len(nb_val) - 1)]
        runs[i] += scored

        w = i[wicket]
        wkts[w] += 1
        striker[w] = np.minimum(next_in[w], len(order) - 1)
        next_in[w] += 1

        legal = ~(wide | nb)
        balls[i[legal]] += 1
        run_between = scored - (wide | nb)  # the penalty run itself does not change ends
        swap = (run_between % 2 == 1) ^ (legal & (balls[i] % 6 == 0))
        s = i[swap]
        striker[s], partner[s] = partner[s], striker[s]

    if state.target is None:
        value = runs.astype(float)
    else:
        value = np.where(runs >= state.target, 1.0, np.where(runs == state.target - 1, 0.5, 0.0))
    return Result(runs, wkts, value)


def plan_overs(
    ratings: Ratings, bowlers: dict[int, int], first_over: int, previous: int | None, opening: int | None = None
) -> list[int] | None:
    """Choose who bowls each remaining over, keeping the best death bowlers for the end.

    bowlers: row -> overs already bowled. Rules: four overs each, nobody bowls two in a row.
    opening fixes who bowls first_over. Returns None when no legal plan exists.
    """
    quota = {b: MAX_OVERS_EACH - done for b, done in bowlers.items()}
    average = ratings.context[:, 1] / ratings.context[:, 1].sum(-1, keepdims=True)

    def cost(b, over):
        phase = int(np.digitize(over, [6, 15]))
        p = average[over] * ratings.bowl[b, phase]
        runs, wicket = expected_ball(p / p.sum())
        return runs * 6 - wicket * 6 * WICKET_COST

    if opening is not None:
        if quota.get(opening, 0) < 1 or opening == previous:
            return None
        quota[opening] -= 1
    start = first_over + (opening is not None)
    plan: dict[int, int] = {}
    preference = {o: sorted(quota, key=lambda b, o=o: cost(b, o)) for o in range(start, 20)}

    def fill(over: int) -> bool:  # last over first, with backtracking
        if over < start:
            return True
        if sum(quota.values()) < over - start + 1:
            return False
        for b in preference[over]:
            if quota[b] < 1 or plan.get(over + 1) == b:
                continue
            if over == start and b == (opening if opening is not None else previous):
                continue
            quota[b] -= 1
            plan[over] = b
            if fill(over - 1):
                return True
            quota[b] += 1
            del plan[over]
        return False

    if not fill(19):
        return None
    filler = opening if opening is not None else previous if previous is not None else next(iter(bowlers))
    full = [filler] * 20
    if opening is not None:
        full[first_over] = opening
    for over, b in plan.items():
        full[over] = b
    return full


def _rank(results: dict[int, Result], plans: dict, lower_is_better: bool) -> list[dict]:
    best = (min if lower_is_better else max)(results, key=lambda k: results[k].value.mean())
    rows = []
    for key, r in results.items():
        gap = r.value - results[best].value
        margin = 1.96 * gap.std() / np.sqrt(len(gap))
        rows.append(
            {
                "row": key,
                "value": float(r.value.mean()),
                "gap": float(gap.mean()),
                "too_close": bool(key != best and abs(gap.mean()) <= margin),
                "plan": plans.get(key),
            }
        )
    return sorted(rows, key=lambda x: x["value"], reverse=not lower_is_better)


def compare_bowlers(ratings, order, bowlers, state: State, previous=None, sims=4000) -> list[dict]:
    """Who should bowl the next over? Everyone's later overs are re-planned around each choice."""
    if state.balls % 6:
        raise ValueError("Bowling choices are made at the start of an over.")
    results, plans = {}, {}
    for b in bowlers:
        plan = plan_overs(ratings, bowlers, state.over, previous, opening=b)
        if plan:
            results[b], plans[b] = simulate(ratings, order, plan, state, sims), plan
    if not results:
        raise ValueError("These bowlers cannot legally finish the innings: check overs left and who just bowled.")
    return _rank(results, plans, lower_is_better=True)


def compare_batters(ratings, crease, waiting, bowlers, state: State, previous=None, sims=4000) -> list[dict]:
    """Who should bat next? crease is the not-out batter; each waiting batter is tried on strike."""
    if not waiting:
        raise ValueError("Name at least one batter still to come.")
    plan = plan_overs(ratings, bowlers, state.over, previous if state.balls % 6 == 0 else None)
    if not plan:
        raise ValueError("These bowlers cannot legally finish the innings: check overs left and who just bowled.")
    results = {}
    for b in waiting:
        rest = [x for x in waiting if x != b]
        results[b] = simulate(ratings, [b, crease, *rest], plan, state, sims)
    return _rank(results, {}, lower_is_better=False)


def matchup(ratings: Ratings, batter: int, bowler: int) -> list[dict]:
    rows = []
    for phase, over in enumerate((3, 10, 17)):
        runs, wicket = expected_ball(ratings.probabilities(batter, bowler, over, 2))
        rows.append(
            {
                "phase": PHASES[phase],
                "runs_per_over": round(float(runs) * 6, 2),
                "wicket_pct_per_ball": round(float(wicket) * 100, 2),
            }
        )
    return rows
