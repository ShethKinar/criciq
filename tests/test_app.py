"""Open every tab of the web app and press the buttons."""

import pytest
from streamlit.testing.v1 import AppTest

from criciq.config import DB_PATH, ROOT

pytestmark = pytest.mark.skipif(not DB_PATH.exists(), reason="run python -m criciq.build first")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def test_opens_and_simulates(app):
    assert not app.exception and len(app.tabs) == 6
    next(b for b in app.button if b.label == "Simulate").click().run()
    assert not app.exception and "best choice" in app.success[0].value


def test_first_innings_and_bad_overs(app):
    app.radio[0].set_value("Batting first").run()
    assert not app.exception
    app.text_input[0].set_value("11.9").run()
    assert not app.exception and "not a valid number of overs" in app.warning[0].value


def test_question_without_a_key_shows_search_results(app):
    app.text_input[1].set_value("What is a free hit?")
    next(b for b in app.button if b.label == "Ask").click().run()
    assert not app.exception and any("free hit" in m.value for m in app.markdown)


def test_assistant_is_kept_between_questions(monkeypatch):
    """A new assistant per question would forget that the main model is busy and wait for it every time."""
    import streamlit as st

    from criciq import agent

    made, asked = [], []

    class FakeAgent:
        def __init__(self, engine):
            made.append(self)

        def ask(self, question):
            asked.append(question)
            return agent.Answer(f"Answer to {question}")

    st.cache_resource.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(agent, "Agent", FakeAgent)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    for question in ("one", "two"):
        app.text_input[1].set_value(question)
        next(b for b in app.button if b.label == "Ask").click().run()
        assert not app.exception and any(m.value == f"Answer to {question}" for m in app.markdown)
    st.cache_resource.clear()
    assert asked == ["one", "two"] and len(made) == 1


def test_retried_error_is_labelled_and_hidden(monkeypatch):
    import streamlit as st

    from criciq import agent

    steps = [
        {"tool": "run_sql", "input": {"sql": "SELECT bad"}, "output": '{"error": "Binder Error"}'},
        {"tool": "run_sql", "input": {"sql": "SELECT good"}, "output": '{"rows": [{"wickets": 67}]}'},
        {"tool": "matchup", "input": {"batter": "x"}, "output": '{"error": "No such player"}'},
    ]

    class FakeAgent:
        def __init__(self, engine):
            pass

        def ask(self, question):
            return agent.Answer("Done", steps)

    st.cache_resource.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(agent, "Agent", FakeAgent)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.text_input[1].set_value("one")
    next(b for b in app.button if b.label == "Ask").click().run()
    st.cache_resource.clear()
    assert not app.exception
    labels, code = [m.value for m in app.markdown], [c.value for c in app.code]
    assert "**run_sql** (failed, then retried)" in labels and "**run_sql**" in labels
    assert "**matchup** (failed)" in labels
    assert not any("Binder Error" in c for c in code)
    assert any("67" in c for c in code) and any("No such player" in c for c in code)
