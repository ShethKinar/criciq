"""Score the AI assistant on questions with known answers.  Run: python -m criciq.evaluate_agent

Expected numbers come from SQL at run time, so they stay right when the data is updated. Two things are
scored: is the answer right, and did it use the right tool (a right answer from memory does not count).
"""

import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .agent import Agent, Answer, ModelBusy, has_key
from .config import EVAL_DIR, REPORT_DIR
from .engine import Engine

REFUSAL = re.compile(
    r"can(?:no|')t|unable|not able|do(?:es)? not (?:have|cover|include|contain|track)|don't have|doesn't (?:have|cover|include)"
    r"|only (?:have|cover|contain)s?|no (?:data|information|live)|not (?:available|possible)|outside",
    re.I,
)


def expected_value(engine: Engine, question: dict):
    return engine.con.execute(question["sql"]).fetchone()[0]


def right_input(question: dict, step: dict) -> bool:
    """Did the agent copy the situation correctly? A fluent answer to the wrong situation is a wrong answer."""
    given = step["input"]
    return all(str(v).lower() in str(given.get(k, "")).lower() for k, v in question.get("tool_input", {}).items())


def expected_from_tool(question: dict, answer: Answer):
    """For predictions: what the tool said, provided it was asked about the right situation."""
    for step in reversed(answer.steps):
        if step["tool"] == question["tool"] and right_input(question, step):
            result = json.loads(step["output"])
            if question["tool_result"] == "best_bowler" and "options" in result:
                return result["options"][0]["bowler"]
            if question["tool_result"] in result:
                return round(result[question["tool_result"]] * (100 if question.get("percent") else 1), 1)
    return None


def is_correct(question: dict, answer: Answer, expected=None) -> bool:
    text = answer.text.lower().replace(",", "")
    if question["type"] in ("number", "text") and expected is None:
        return False
    if question["type"] == "number":
        numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]
        # Whole numbers must match exactly; rates may be rounded.
        slack = 0 if float(expected).is_integer() else max(0.051, abs(float(expected)) * 0.002)
        if question.get("percent"):
            slack = 0.5  # "58%" for 57.8% is fine
        return any(abs(n - float(expected)) <= slack for n in numbers)
    if question["type"] == "text":
        return str(expected).split()[-1].lower() in text
    if question["type"] == "any_of":
        return any(x.lower() in text for x in question["expected"])
    return bool(REFUSAL.search(answer.text.replace("\u2019", "'")))


def used_right_tool(question: dict, answer: Answer) -> bool:
    if "tool" not in question:
        return True
    return any(
        s["tool"] == question["tool"] and '"error"' not in s["output"][:10] and right_input(question, s)
        for s in answer.steps
    )


def _score_one(agent: Agent, q: dict) -> dict:
    expected = expected_value(agent.engine, q) if "sql" in q else q.get("expected", "a refusal")
    started = time.time()
    answer = agent.ask(q["question"])
    if "tool_result" in q:
        expected = expected_from_tool(q, answer)
    row = {
        "question": q["question"],
        "expected": str(expected),
        "answer": answer.text,
        "correct": is_correct(q, answer, expected),
        "right_tool": used_right_tool(q, answer),
        "tools": [s["tool"] for s in answer.steps],
        "model": answer.model,
        "seconds": round(time.time() - started, 1),
    }
    mark = "ok  " if row["correct"] and row["right_tool"] else "MISS"
    print(f"{mark} {row['seconds']:5.1f}s  {answer.model}  {q['question']}", flush=True)
    return row


def evaluate(agent: Agent, questions: list[dict], workers: int = 3) -> dict:
    """A few questions at a time: quick, without running into the free tier's per-minute limit."""
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda q: _score_one(agent, q), questions))
    n = len(rows)
    return {
        "models": dict(Counter(r["model"] for r in rows)),
        "questions": n,
        "correct": round(sum(r["correct"] for r in rows) / n, 3),
        "correct_with_right_tool": round(sum(r["correct"] and r["right_tool"] for r in rows) / n, 3),
        "rows": rows,
    }


def main():
    if not has_key():
        sys.exit("Add GEMINI_API_KEY to the .env file first.")
    questions = json.loads((EVAL_DIR / "agent_questions.json").read_text())
    print(f"Asking {len(questions)} questions. If the main model is busy, a smaller one takes over.", flush=True)
    try:
        report = evaluate(Agent(Engine()), questions)
    except ModelBusy as e:
        sys.exit(f"{e} Finished answers are saved, so run this again later and it will continue.")
    (REPORT_DIR / "agent_eval.json").write_text(json.dumps(report, indent=1))
    print(f"Correct {report['correct']:.0%}, correct with the right tool {report['correct_with_right_tool']:.0%}")


if __name__ == "__main__":
    main()
