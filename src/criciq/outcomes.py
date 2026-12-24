"""The shared language of the project: every ball ends in one of nine outcomes."""

import numpy as np

OUTCOMES = ["0", "1", "2", "3", "4", "6", "W", "wd", "nb"]
K = len(OUTCOMES)
RUNS = np.array([0, 1, 2, 3, 4, 6, 0, 1, 1])
WICKET, WIDE, NO_BALL = 6, 7, 8

OUTCOME_SQL = """CASE WHEN b.wickets > 0 THEN 6 WHEN b.wides > 0 THEN 7 WHEN b.noballs > 0 THEN 8
     WHEN b.runs_total >= 6 THEN 5 WHEN b.runs_total >= 4 THEN 4 ELSE b.runs_total END"""


def wicket_bucket(down):
    return np.digitize(down, [2, 4, 6])


def counts(index: np.ndarray, outcome: np.ndarray, weight: np.ndarray, rows: int) -> np.ndarray:
    return np.bincount(index * K + outcome, weight, rows * K).reshape(rows, K)


def context_rates(over, down, outcome, weight=None, borrow: float = 150) -> np.ndarray:
    """Outcome rates for each [over, wicket bucket].

    Thin cells (6 down in over 3) borrow from the rest of their over.
    """
    weight = np.ones(len(over)) if weight is None else weight
    by_over = counts(over, outcome, weight, 20) + 0.5
    by_over /= by_over.sum(1, keepdims=True)
    cells = counts(over * 4 + wicket_bucket(down), outcome, weight, 80).reshape(20, 4, K)
    cells = cells + borrow * by_over[:, None]
    return cells / cells.sum(-1, keepdims=True)


def chase_table(rates: np.ndarray, max_needed: int = 300) -> np.ndarray:
    """Exact chance that average players win a chase: table[balls_left, wickets_left, runs_needed].

    Dynamic programming backwards from the last ball. Ties count as half.
    """
    table = np.zeros((121, 11, max_needed + 1))
    table[:, :, 0] = 1.0
    table[0, :, 1] = 0.5
    table[:, 0, 1] = 0.5  # all out one short is also a tie
    needed = np.arange(max_needed + 1)
    after = [np.maximum(needed - r, 0) for r in RUNS]
    for left in range(1, 121):
        over = (120 - left) // 6
        for wickets in range(1, 11):
            p = rates[over, wicket_bucket(10 - wickets)]
            nxt = table[left - 1]
            legal = sum(p[o] * nxt[wickets][after[o]] for o in range(6)) + p[WICKET] * nxt[wickets - 1]
            value, extra = legal, p[WIDE] + p[NO_BALL]
            for _ in range(6):  # a wide or no-ball repeats the ball with one fewer needed
                value = legal + extra * value[after[WIDE]]
            table[left, wickets] = value
            table[left, wickets, 0] = 1.0
    return table


def expected_total(rates: np.ndarray) -> float:
    """Average innings total for average players under these rates."""
    value = np.zeros((121, 11))
    for left in range(1, 121):
        over = (120 - left) // 6
        for wickets in range(1, 11):
            p = rates[over, wicket_bucket(10 - wickets)]
            nxt = value[left - 1]
            legal = p[:WICKET].sum() * nxt[wickets] + p[WICKET] * nxt[wickets - 1] + p @ RUNS
            value[left, wickets] = legal / (1 - p[WIDE] - p[NO_BALL])
    return float(value[120, 10])


def scoring_tilt(theta) -> np.ndarray:
    """Multipliers that make big shots more likely and wickets less likely (theta > 0), or the reverse."""
    lean = np.array([-1, 0, 0.5, 0.5, 1.5, 2.5, -1, 0, 0])
    return np.exp(np.multiply.outer(theta, lean))


def tilt_rates(rates: np.ndarray, theta: float) -> np.ndarray:
    p = rates * scoring_tilt(theta)
    return p / p.sum(-1, keepdims=True)


THETAS = np.linspace(-0.45, 0.45, 13)


def level_curve(rates: np.ndarray) -> np.ndarray:
    """Expected total at each theta, so any par score can be turned into a theta by interpolation."""
    return np.array([expected_total(tilt_rates(rates, t)) for t in THETAS])
