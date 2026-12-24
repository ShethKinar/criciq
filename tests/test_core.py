"""Rules that need no database."""

import numpy as np
import pandas as pd
import pytest

from criciq import data, evaluate_agent, outcomes, ratings, retrieval, simulator, win_model
from criciq.agent import Answer
from criciq.documents import Document
from criciq.engine import UserError, parse_overs

RATES = np.tile([0.33, 0.38, 0.06, 0.005, 0.11, 0.05, 0.05, 0.012, 0.003], (20, 4, 1))
RATES = RATES / RATES.sum(-1, keepdims=True)


def fake_ratings(players=8):
    ones = np.ones((players + 2, 3, outcomes.K))
    return ratings.Ratings(
        context=RATES, pressure=np.ones((7, outcomes.K)), bat=ones.copy(), bowl=ones.copy(),
        index={f"p{i}": i for i in range(players)}, balls_faced=np.zeros(players + 2),
        balls_bowled=np.zeros(players + 2),
        extras={"wd": (np.array([1, 5]), np.array([0.95, 0.05])), "nb": (np.array([1, 2]), np.array([0.5, 0.5]))},
        levels=outcomes.level_curve(RATES),
    )  # fmt: skip


def ball(batter="A", bowler="X", total=1, bat=1, extras=None, wickets=None):
    b = {
        "batter": batter,
        "non_striker": "B",
        "bowler": bowler,
        "runs": {"batter": bat, "extras": total - bat, "total": total},
    }
    return b | ({"extras": extras} if extras else {}) | ({"wickets": wickets} if wickets else {})


def match(deliveries, outcome=None, extra_innings=()):
    names = ["A", "B", "X"]
    return {
        "info": {
            "outcome": outcome or {"winner": "Kings XI Punjab", "by": {"runs": 3}},
            "registry": {"people": {n: n.lower() for n in names}}, "teams": ["Kings XI Punjab", "Mumbai Indians"],
            "dates": ["2012-04-04"], "venue": "V", "toss": {"winner": "Mumbai Indians", "decision": "field"},
            "players": {"Kings XI Punjab": ["A", "B"], "Mumbai Indians": ["X"]},
        },
        "innings": [{"team": "Kings XI Punjab", "overs": [{"over": 0, "deliveries": deliveries}]}, *extra_innings],
    }  # fmt: skip


class TestParsing:
    def test_renamed_team_and_season(self):
        row, balls, squads = data.parse_match(match([ball()]), "1")
        assert row["winner"] == row["team1"] == balls[0]["batting_team"] == "Punjab Kings"
        assert row["season"] == 2012 and len(squads) == 3

    def test_super_over_is_ignored(self):
        extra = {"team": "Mumbai Indians", "super_over": True, "overs": [{"over": 0, "deliveries": [ball()]}]}
        _, balls, _ = data.parse_match(
            match([ball()], {"result": "tie", "eliminator": "Mumbai Indians"}, [extra]), "1"
        )
        assert len(balls) == 1

    def test_tie_keeps_super_over_winner(self):
        row, *_ = data.parse_match(match([ball()], {"result": "tie", "eliminator": "Mumbai Indians"}), "1")
        assert (row["result"], row["winner"]) == ("tie", "Mumbai Indians")

    def test_no_result_has_no_winner(self):
        row, *_ = data.parse_match(match([ball()], {"result": "no result"}), "1")
        assert row["winner"] is None

    @pytest.mark.parametrize(
        ("kind", "team", "bowler"),
        [("bowled", 1, 1), ("run out", 1, 0), ("retired hurt", 0, 0), ("retired out", 1, 0), ("stumped", 1, 1)],
    )
    def test_who_gets_the_wicket(self, kind, team, bowler):
        _, balls, _ = data.parse_match(match([ball(wickets=[{"kind": kind, "player_out": "A"}])]), "1")
        assert (balls[0]["wickets"], balls[0]["bowler_wickets"]) == (team, bowler)


class TestNoPeeking:
    def test_elo_and_par_use_only_earlier_matches(self):
        m = pd.DataFrame(
            {
                "match_id": ["1", "2", "3"], "season": [2020, 2020, 2021], "team1": "A", "team2": "B", "winner": ["A", "A", "B"],
                "venue_id": "v", "method": None, "result": "win",
            }
        )  # fmt: skip
        out = data.add_par(data.add_elo(m), pd.Series({"1": 200, "2": 200, "3": 100}))
        assert out.elo1[0] == out.elo2[0] == data.ELO_START
        assert out.elo1[1] > out.elo2[1]
        assert out.elo1[2] - 1500 < 2 * (out.elo1[1] - 1500)  # pulled back between seasons
        assert out.par[0] == 160 and out.par[1] > 160
        changed = data.add_par(data.add_elo(m), pd.Series({"1": 200, "2": 200, "3": 250}))
        assert changed.par.tolist() == out.par.tolist()  # the last match cannot influence itself


class TestChaseTable:
    table = outcomes.chase_table(RATES)

    def test_settled_chases(self):
        assert (self.table[:, 1:, 0] == 1).all()
        assert self.table[0, 5, 1] == 0.5 and self.table[0, 5, 2] == 0
        assert self.table[30, 0, 20] == 0

    def test_last_ball_by_hand(self):
        p = RATES[19, 0]
        # Six to win off the last ball: hit a six, or a wide / no-ball and then five more (a six again).
        six = p[5]
        assert self.table[1, 10, 6] == pytest.approx(six + (p[7] + p[8]) * self.table[1, 10, 5], abs=1e-6)

    def test_monotone(self):
        t = self.table[1:, 1:]
        assert (np.diff(t, axis=2) <= 1e-9).all()  # needing more is never easier
        assert (np.diff(t[:, :, :200], axis=0) >= -1e-9).all()  # more balls never hurt
        assert ((t >= 0) & (t <= 1 + 1e-9)).all()

    def test_simulator_agrees_with_exact_answer(self):
        r = fake_ratings()
        r.extras = {"wd": (np.array([1]), np.array([1.0])), "nb": (np.array([1]), np.array([1.0]))}
        state = simulator.State(100, 4, 90, target=145)
        result = simulator.simulate(r, [0, 1, 2], [3] * 20, state, sims=20000, day_spread=0)
        assert result.value.mean() == pytest.approx(self.table[30, 6, 45], abs=0.012)


class TestSimulator:
    def test_same_seed_same_result_and_limits(self):
        r = fake_ratings()
        a, b = (simulator.simulate(r, [0, 1], [3] * 20, simulator.State(0, 0, 0), 500) for _ in range(2))
        assert (a.runs == b.runs).all() and a.wickets.max() <= 10 and a.runs.min() >= 0

    def test_chase_stops_at_target(self):
        r = simulator.simulate(fake_ratings(), [0, 1], [3] * 20, simulator.State(170, 1, 108, target=175), 2000)
        assert r.runs.max() <= 175 + 6

    @pytest.mark.parametrize("bad", [(0, 10, 0), (0, 0, 120), (-1, 0, 0), (0, -1, 0)])
    def test_impossible_states(self, bad):
        with pytest.raises(ValueError):
            simulator.State(*bad)

    def test_target_already_reached(self):
        with pytest.raises(ValueError):
            simulator.State(180, 2, 60, target=175)

    def test_plan_follows_the_rules(self):
        done = {0: 3, 1: 3, 2: 2, 3: 3, 4: 1, 5: 0}
        plan = simulator.plan_overs(fake_ratings(), done, 12, previous=2, opening=4)
        rest = plan[12:]
        assert plan[12] == 4 and all(a != b for a, b in zip(rest, rest[1:], strict=False))
        assert all(done[b] + rest.count(b) <= 4 for b in done)

    def test_illegal_plans(self):
        r = fake_ratings()
        assert simulator.plan_overs(r, {0: 4, 1: 4, 2: 3}, 15, None) is None  # not enough overs left
        assert simulator.plan_overs(r, {0: 3, 1: 3}, 18, previous=0, opening=0) is None  # two in a row
        assert simulator.plan_overs(r, {0: 0, 1: 4}, 18, None) is None  # one bowler cannot bowl both
        assert simulator.plan_overs(r, {0: 3, 1: 4}, 19, previous=1)[19] == 0

    def test_better_bowler_wins_and_equal_ones_are_too_close(self):
        r = fake_ratings()
        order, state = [5, 6, 7], simulator.State(150, 4, 114, target=162)
        rows = simulator.compare_bowlers(r, order, {0: 3, 1: 3}, state, None, 2000)
        assert rows[0]["value"] == rows[1]["value"] and rows[1]["too_close"]
        r.bowl[1, :, outcomes.WICKET] = 4
        r.bowl[1, :, 5] = 0.2
        rows = simulator.compare_bowlers(r, order, {0: 3, 1: 3}, state, None, 2000)
        assert rows[0]["row"] == 1 and not rows[1]["too_close"]

    def test_mid_over_bowling_choice_is_refused(self):
        with pytest.raises(ValueError):
            simulator.compare_bowlers(fake_ratings(), [0, 1], {2: 0, 3: 0}, simulator.State(10, 0, 112), None, 10)

    def test_best_batter_is_sent_in(self):
        r = fake_ratings()
        r.bat[2, :, 5] = 4
        rows = simulator.compare_batters(r, 0, [1, 2], {5: 2, 6: 2}, simulator.State(120, 3, 96), None, 2000)
        assert rows[0]["row"] == 2


class TestRatings:
    def test_small_samples_stay_near_average(self):
        n = 4000
        rng = np.random.default_rng(0)
        outcome = rng.choice(outcomes.K, n, p=RATES[0, 0])
        batter = np.array(["regular"] * n, dtype=object)
        batter[:3], outcome[:3] = "three balls", 5
        batter[3:1003], outcome[3:1003] = "big hitter", rng.choice([1, 5], 1000)
        frame = pd.DataFrame(
            {
                "match_id": "m", "season": 2020, "innings": 1, "over": 10, "batter_id": batter, "bowler_id": "b",
                "down": 2, "pressure": 0, "runs_total": 1, "outcome": outcome,
            }
        )  # fmt: skip
        frame.loc[frame.outcome.isin([7, 8]), "runs_total"] = 1
        r = ratings.fit_ratings(frame)
        lucky, real = (r.bat[r.row(p), 1, 5] for p in ("three balls", "big hitter"))
        assert 1 < lucky < 1.6 < real

    def test_probabilities_sum_to_one_and_level_moves_with_par(self):
        r = fake_ratings()
        p = r.probabilities(np.array([0, 1]), np.array([2, 3]), np.array([0, 19]), np.array([0, 7]), 3, 0.1)
        assert np.allclose(p.sum(1), 1)
        assert r.theta(None) == 0 and r.theta(220) > r.theta(150)
        assert r.row("nobody") == r.unknown


class TestWinModelMaths:
    def test_bootstrap_resamples_matches(self):
        ids = np.repeat(["a", "b", "c", "d"], 100)
        better = np.repeat([0.1, 0.2, 0.3, 0.4], 100)
        ci = win_model.paired_match_bootstrap(ids, better, np.zeros(400))
        assert ci["mean"] == 0.25 and ci["low"] < 0.2 and ci["high"] > 0.3

    def test_calibration_error(self):
        assert win_model.calibration_error([0, 1, 0, 1], [0.5] * 4) == 0
        assert win_model.calibration_error([1, 1], [0.0, 0.0]) == 1


@pytest.mark.parametrize(("text", "balls"), [("11.3", 69), (11, 66), ("0", 0), (20.0, 120), ("19.5", 119)])
def test_overs(text, balls):
    assert parse_overs(text) == balls


@pytest.mark.parametrize("text", ["11.6", "21", "20.1", "-1", "abc", "", None])
def test_bad_overs(text):
    with pytest.raises(UserError):
        parse_overs(text)


class TestSearch:
    index = retrieval.SearchIndex(
        [
            Document("a", "note", "Ties", "Super Over decides matches with level scores"),
            Document("b", "note", "Wides", "A wide adds one run and is bowled again"),
            Document("c", "match", "Final 2016", "Sunrisers beat Bengaluru by 8 runs"),
        ]
    )

    @pytest.mark.parametrize("mode", ["auto", "bm25", "vector", "hybrid"])
    def test_finds_the_right_one(self, mode):
        assert self.index.search("wide ball", 1, mode=mode)[0].id == "b"

    def test_filters_and_empty(self):
        assert [d.id for d in self.index.search("runs", 5, kind="match")] == ["c"]
        assert self.index.search("the of", 5) == [] == self.index.search("", 5) == self.index.search("zzzz", 5)

    def test_real_embeddings_are_used_when_present(self):
        index = retrieval.SearchIndex(self.index.documents)
        index.add_embeddings(lambda texts: np.eye(3)[: len(texts)])
        found = index.search("anything", 1, embed=lambda t: [[0, 0, 2.0]])
        assert found[0].id == "c"  # no word matches, so only the embedding can have found it


@pytest.mark.parametrize(
    ("question", "text", "expected", "ok"),
    [
        ({"type": "number"}, "He has 9,336 runs.", 9336, True),
        ({"type": "number"}, "He has 9,335 runs.", 9336, False),
        ({"type": "number"}, "Economy of 6.5", 6.48, True),
        ({"type": "text"}, "Yuzvendra Chahal, with 233", "YS Chahal", True),
        ({"type": "any_of", "expected": ["super over"]}, "A Super Over", None, True),
        ({"type": "refuse"}, "I don\u2019t have live scores.", None, True),
        ({"type": "refuse"}, "CricIQ only contains IPL data and does not track Test matches.", None, True),
        ({"type": "refuse"}, "Mumbai will win.", None, False),
    ],
)
def test_grading(question, text, expected, ok):
    assert evaluate_agent.is_correct(question, Answer(text), expected) is ok


def test_right_answer_from_memory_does_not_count():
    q = {"tool": "run_sql"}
    assert not evaluate_agent.used_right_tool(q, Answer("x"))
    assert not evaluate_agent.used_right_tool(
        q, Answer("x", [{"tool": "run_sql", "input": {}, "output": '{"error": "bad"}'}])
    )
    assert evaluate_agent.used_right_tool(
        q, Answer("x", [{"tool": "run_sql", "input": {}, "output": '{"rows": []}'}])
    )


class TestPredictionGrading:
    """A real miss: the agent turned "chasing 173" into a target of 174 and the first grader passed it."""

    question = {
        "type": "number", "tool": "win_probability", "tool_result": "batting_side_win_probability", "percent": True,
        "tool_input": {"runs": 88, "target": 173},
    }  # fmt: skip

    def grade(self, target, text):
        output = '{"batting_side_win_probability": 0.578}'
        steps = [{"tool": "win_probability", "input": {"runs": 88, "target": target}, "output": output}]
        answer = Answer(text, steps)
        expected = evaluate_agent.expected_from_tool(self.question, answer)
        right = evaluate_agent.is_correct(self.question, answer, expected)
        return right, evaluate_agent.used_right_tool(self.question, answer)

    def test_right_situation(self):
        assert self.grade(173, "About 58%.") == (True, True)

    def test_wrong_target(self):
        assert self.grade(174, "About 58%.") == (False, False)

    def test_wrong_number_reported(self):
        assert self.grade(173, "About 70%.") == (False, True)

    def test_best_bowler_must_be_named(self):
        q = {"type": "text", "tool": "best_next_bowler", "tool_result": "best_bowler"}
        steps = [{"tool": "best_next_bowler", "input": {}, "output": '{"options": [{"bowler": "TA Boult"}]}'}]
        for text, ok in (("Bowl Boult.", True), ("Bowl Bumrah.", False)):
            answer = Answer(text, steps)
            assert evaluate_agent.is_correct(q, answer, evaluate_agent.expected_from_tool(q, answer)) is ok
