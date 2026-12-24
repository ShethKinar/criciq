# 🏏 CricIQ: an AI cricket strategist

Given a T20 match situation, CricIQ estimates who is winning, simulates the rest of the innings to suggest **who should bowl the next over**, and answers questions through a Gemini agent that must back every number with a tool call.

Built on every ball of IPL cricket from 2008 to 2026: 1,243 matches and 295,557 balls.

## What it does

| Part | How |
|---|---|
| Win probability | Logistic regression with splines, fed by an exact dynamic-programming table of chase odds |
| Player ratings | Ball-outcome tendencies with two-step shrinkage, adjusted for over, wickets, season and chase pressure |
| Captain's call | Monte Carlo simulation of the remaining innings, with a "too close to call" test |
| Ask CricIQ | Gemini agent with six tools: read-only SQL, document search and the models above |
| Evaluation | Time-based test seasons, match-level confidence intervals, a search test set and an agent test set |

## Results on seasons the models did not train on (2025 and 2026)

| Question | Result |
|---|---|
| Does the win model beat a scoreboard-only baseline? | Yes. Log loss **0.516 v 0.577**, AUC **0.82 v 0.75**. Gain 0.061 (95% interval 0.030 to 0.092, resampling whole matches) |
| Do player ratings improve ball predictions? | Yes, slightly. Log loss gain 0.0073 (0.0057 to 0.0091) over match context alone |
| Do batter v bowler records add more? | **No measurable gain** once overall ratings are known, so they are not used |
| Is the simulator realistic? | First-innings totals are off by +0.5 runs on average (16.3 typical miss), and its 80% range holds **81%** of the time |
| Does search find the right document? | In the top 5 for **38 of 42** hand-written questions |
| Does the agent answer correctly, using the right tool? | **23 of 23** in the last run, on `gemini-3.5-flash-lite`. This is a small set that was also used to fix problems, so it guards against regressions and is not an accuracy estimate |

![Calibration](reports/figures/calibration.png)
![Log loss by over](reports/figures/log_loss_by_over.png)

Model figures come from [reports/metrics.json](reports/metrics.json) and agent answers from [reports/agent_eval.json](reports/agent_eval.json), both written by the commands below. The reasoning behind each choice, including what failed, is in [DECISIONS.md](DECISIONS.md).

## Run it

Needs Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m criciq.build      # downloads the data, trains and scores everything (about a minute)
streamlit run app.py
pytest
```

Everything except written answers works without an API key. For those, get a free key from [Google AI Studio](https://aistudio.google.com/apikey), copy `.env.example` to `.env` and paste it in. Google may use free-tier prompts to improve its products, so do not send private data.

```bash
python -m criciq.evaluate_agent   # scores the agent on 23 questions
python -m criciq.embed            # optional: adds Gemini embeddings to search and measures them
```

If the main Gemini model is overloaded, a smaller free one takes over, and each answer records which model wrote it.

## How it fits together

```
Cricsheet JSON -> data.py -> DuckDB -+-> win_model.py --+
                                     +-> ratings.py ----+-> engine.py -> app.py (Streamlit)
                                     +-> simulator.py --+       |
                                     +-> documents.py -> retrieval.py -> agent.py (Gemini)
```

## Limits

- IPL matches only. No ball tracking, pitch reports, weather, field settings or injuries.
- The captain's call is a simulation, not proof. It cannot show what would have happened had a captain chosen differently.
- The simulator does not know whether a batter is well set, and plans later overs with a simple rule.
- The simulator check uses each match's final squad list, which includes the Impact Player. A captain knows the options but not always who will be used.
- Test-season scores were visible while problems were being fixed. Settings were chosen on 2023 and 2024 only, but the test is not perfectly untouched. The 2027 season will be the clean check.

## Data

[Cricsheet](https://cricsheet.org), under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/). The data is downloaded by the build, not stored here.
