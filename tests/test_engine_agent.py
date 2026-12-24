"""Checks on the real data and the agent loop (with a stand-in for Gemini, so no key or network)."""

import json
from types import SimpleNamespace as NS

import pytest

from criciq import agent as agent_module
from criciq.agent import FALLBACK_MODEL, MAX_STEPS, TOOLS, Agent, ModelBusy
from criciq.config import DB_PATH, EVAL_DIR
from criciq.engine import SQL_ROW_LIMIT, Engine, UserError
from criciq.evaluate_agent import evaluate, expected_value

pytestmark = pytest.mark.skipif(not DB_PATH.exists(), reason="run python -m criciq.build first")


@pytest.fixture(scope="module")
def engine():
    return Engine()


# ---- data facts that are public record ----
def test_known_facts(engine):
    one = lambda sql: engine.con.execute(sql).fetchone()  # noqa: E731
    assert one("SELECT player, runs, balls FROM batting ORDER BY runs DESC LIMIT 1") == ("CH Gayle", 175, 66)
    assert one("SELECT winner, win_by_runs FROM matches WHERE season = 2019 AND stage = 'Final'") == (
        "Mumbai Indians",
        1,
    )
    assert one("SELECT count(*) FROM matches WHERE team1 IS NULL OR team2 IS NULL")[0] == 0
    assert one("SELECT sum(runs) FROM batting")[0] == one("SELECT sum(runs_batter) FROM balls")[0]
    assert (
        one("SELECT count(*) FROM (SELECT sum(wickets) w FROM balls GROUP BY match_id, innings) WHERE w > 10")[0]
        == 0
    )


# ---- win probability ----
def test_win_probability_behaves(engine):
    p = lambda *a, **k: engine.win_probability(*a, **k)["batting_side_win_probability"]  # noqa: E731
    assert p(2, 100, 2, 12, 170) > p(2, 100, 6, 12, 170) and p(2, 120, 3, 12, 170) > p(2, 90, 3, 12, 170)
    assert p(2, 170, 3, 15, 170) == 1 and p(2, 169, 3, 20, 170) == 0 and p(2, 50, 10, 9, 170) == 0
    assert p(2, 150, 3, "19.5", 160) < 0.03
    assert p(1, 110, 2, 10) > p(1, 60, 2, 10)


@pytest.mark.parametrize(
    "args", [(3, 0, 0, 0), (2, 10, 0, 2), (1, 10, 11, 2), (1, -1, 0, 2), (1, 150, 10, 18), (1, 150, 3, 20)]
)
def test_win_probability_refuses_nonsense(engine, args):
    with pytest.raises(UserError):
        engine.win_probability(*args)


def test_unknown_ground(engine):
    with pytest.raises(UserError, match="Known"):
        engine.win_probability(1, 50, 1, 6, venue="Lord's")
    assert engine.par_for("wankhede") > 0


# ---- names ----
@pytest.mark.parametrize(
    ("typed", "found"),
    [("Virat Kohli", "V Kohli"), ("bumrah", "JJ Bumrah"), ("MS Dhoni", "MS Dhoni"), ("Rohit Sharma", "RG Sharma"), ("ab de villiers", "AB de Villiers")],
)  # fmt: skip
def test_names(engine, typed, found):
    assert engine.names[engine.find_player(typed)] == found


@pytest.mark.parametrize("typed", ["Sharma", "Zzz", "", "123"])
def test_unclear_names(engine, typed):
    with pytest.raises(UserError):
        engine.find_player(typed)


def test_near_miss_gets_a_hint(engine):
    with pytest.raises(UserError, match="CV Varun"):
        engine.find_player("Varun Chakravarthy")


# ---- captain's call ----
CALL = dict(
    striker="V Kohli", non_striker="TH David", still_to_bat=["KH Pandya"], runs=128, wickets=4, overs=15, target=182,
    bowlers=[{"name": n, "overs_bowled": o} for n, o in [("JJ Bumrah", 2), ("TA Boult", 3), ("HH Pandya", 2), ("MJ Santner", 3), ("DL Chahar", 3)]],
)  # fmt: skip


def test_best_next_bowler(engine):
    out = engine.best_next_bowler(**CALL, last_over_by="HH Pandya", sims=500)["options"]
    values = [o["batting_side_win_probability"] for o in out]
    assert values == sorted(values) and "HH Pandya" not in [o["bowler"] for o in out]
    assert all(len(o["plan"]) == 5 and o["plan"][0] == o["bowler"] for o in out)
    first = engine.best_next_bowler(**CALL | {"target": None}, sims=200)["options"]
    assert first[0]["projected_total"] > 128


@pytest.mark.parametrize(
    "change",
    [
        {"overs": "15.2"}, {"target": 100}, {"wickets": 10}, {"non_striker": "V Kohli"}, {"striker": "JJ Bumrah"},
        {"bowlers": [{"name": "JJ Bumrah", "overs_bowled": 2}]}, {"bowlers": [{"name": "JJ Bumrah", "overs_bowled": 7}]},
    ],
)  # fmt: skip
def test_impossible_calls(engine, change):
    with pytest.raises(UserError):
        engine.best_next_bowler(**CALL | change, sims=50)


# ---- SQL safety ----
def test_sql_limit(engine):
    assert len(engine.run_sql("SELECT * FROM balls;")) == SQL_ROW_LIMIT + 1


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE balls", "DELETE FROM balls", "SELECT 1; SELECT 2", "", "SELECT * FROM nothing", "not sql",
        "SELECT * FROM read_csv('/etc/passwd')", "SELECT * FROM '/etc/hosts'", "COPY balls TO '/tmp/x.csv'",
        "SET enable_external_access = true", "ATTACH '/tmp/x.db'", "INSTALL httpfs",
    ],
)  # fmt: skip
def test_sql_refuses(engine, sql):
    with pytest.raises(UserError):
        engine.run_sql(sql)


def test_slow_sql_is_stopped(engine, monkeypatch):
    monkeypatch.setattr("criciq.engine.SQL_SECONDS", 0.3)
    with pytest.raises(UserError):
        engine.run_sql("SELECT count(*) FROM balls a, balls b, balls c WHERE a.seq + b.seq = c.seq")


# ---- agent loop ----
class FakeGemini:
    """Replays scripted replies and records what it was sent."""

    def __init__(self, *replies):
        self.replies, self.sent, self.interactions = list(replies), [], self

    def create(self, **request):
        self.sent.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name, /, **args):
    return NS(id="i1", output_text=None, steps=[NS(type="function_call", id="c1", name=name, arguments=args)])


def say(text):
    return NS(id="i2", output_text=text, steps=[NS(type="model_output")])


def make(engine, *replies, **kw):
    fake = FakeGemini(*replies)
    return Agent(engine, client=fake, cache=False, sleep=lambda s: None, **kw), fake


def test_tool_result_goes_back_to_the_model(engine):
    agent, fake = make(engine, call("run_sql", sql="SELECT max(runs) AS top FROM batting"), say("175."))
    answer = agent.ask("Highest score?")
    assert answer.text == "175." and answer.steps[0]["tool"] == "run_sql"
    follow = fake.sent[1]
    assert follow["previous_interaction_id"] == "i1" and follow["input"][0]["call_id"] == "c1"
    assert json.loads(follow["input"][0]["result"][0]["text"])["rows"] == [{"top": 175}]


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("run_sql", {"sql": "DROP TABLE balls"}),
        ("nope", {}),
        ("win_probability", {"wrong": 1}),
        ("player_profile", {"name": "Zzz"}),
    ],
)
def test_tool_errors_are_told_to_the_model(engine, name, args):
    agent, _ = make(engine, call(name, **args), say("Sorry."))
    answer = agent.ask("x")
    assert answer.text == "Sorry." and "error" in json.loads(answer.steps[0]["output"])


def test_endless_tool_calls_stop(engine):
    agent, fake = make(engine, call("search_knowledge", query="super over"))
    answer = agent.ask("x")
    assert len(fake.sent) == MAX_STEPS + 1 and "tools" not in fake.sent[-1] and "could not" in answer.text


class ApiError(Exception):
    def __init__(self, code):
        self.code = code


class ReadTimeout(Exception):
    pass


@pytest.mark.parametrize("problem", [ApiError(503), ApiError(429), ReadTimeout()])
def test_busy_model_hands_over_and_is_then_skipped(engine, problem):
    agent, fake = make(engine, problem, say("ok"), model="main")
    answer = agent.ask("x")
    assert (answer.text, answer.model) == ("ok", FALLBACK_MODEL)
    assert [r["model"] for r in fake.sent] == ["main", FALLBACK_MODEL]
    agent.ask("y")
    assert fake.sent[-1]["model"] == FALLBACK_MODEL and len(fake.sent) == 3


def test_everything_busy_says_so(engine):
    agent, fake = make(engine, ApiError(503), model="main")
    with pytest.raises(ModelBusy):
        agent.ask("x")
    assert len(fake.sent) == 1 + 3  # main once, fallback three times


def test_bad_key_is_not_retried(engine):
    agent, fake = make(engine, ApiError(400))
    with pytest.raises(ApiError):
        agent.ask("x")
    assert len(fake.sent) == 1


def test_evaluation_scores_and_names_the_model(engine):
    agent, _ = make(engine, say("I do not have live scores."), model="main")
    report = evaluate(
        agent,
        [
            {"question": "Live score?", "type": "refuse"},
            {"question": "q", "type": "number", "sql": "SELECT 5", "tool": "run_sql"},
        ],
    )
    assert report["models"] == {"main": 2} and report["correct"] == 0.5


def test_empty_question_costs_nothing(engine):
    agent, fake = make(engine, say("x"))
    agent.ask("  ")
    assert fake.sent == []


def test_answers_are_cached(engine, tmp_path, monkeypatch):
    monkeypatch.setattr(agent_module, "CACHE_DIR", tmp_path)
    fake = FakeGemini(say("hello"))
    agent = Agent(engine, client=fake)
    assert not agent.ask("q").cached and agent.ask("q").cached and len(fake.sent) == 1


def test_every_tool_offered_works(engine):
    agent, _ = make(engine, say("x"))
    samples = {
        "run_sql": {"sql": "SELECT 1"}, "search_knowledge": {"query": "wide"}, "matchup": {"batter": "V Kohli", "bowler": "JJ Bumrah"},
        "win_probability": {"innings": 1, "runs": 50, "wickets": 1, "overs": "6"}, "player_profile": {"name": "RA Jadeja"},
        "best_next_bowler": CALL,
    }  # fmt: skip
    assert set(samples) == {t["name"] for t in TOOLS}
    for name, args in samples.items():
        assert "error" not in agent.call_tool(name, args)[:12], name


def test_eval_questions_have_answers(engine):
    questions = json.loads((EVAL_DIR / "agent_questions.json").read_text())
    for q in questions:
        if "sql" in q:
            assert expected_value(engine, q) is not None, q["question"]
