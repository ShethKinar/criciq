# Decision log

Each entry says what was chosen, what else was considered, and why. Numbers are log loss unless stated: lower is better, and 0.693 is a coin toss.

## Problem and data

**1. Predict decisions, not just winners.** Predicting a winner before the match is close to a coin toss and nobody can act on it. "Who bowls next?" is a decision a captain, or a player of a cricket strategy game, makes every over.

**2. Cricsheet ball-by-ball data.** It is free, openly licensed and covers every ball. Match-level tables on Kaggle are easier but cannot support a simulator.

**3. DuckDB instead of PostgreSQL or pandas only.** The work is analytical (scan and aggregate 300,000 rows), for one user. DuckDB needs no server, is one file, and gives the agent real SQL. PostgreSQL would suit many users writing at once.

**4. Clean the traps before modelling.**
- Super Overs are left out of all statistics: they are a different game.
- Wides and no-balls do not count as legal balls. Getting this wrong corrupts "balls left".
- Renamed teams are merged (Delhi Daredevils is Delhi Capitals). Deccan Chargers and Sunrisers are kept apart: different franchises.
- Players are tracked by Cricsheet ID, not name.
- Retired hurt is not a wicket. Run outs count against the team but not for the bowler.
- Ties, no-results and rain-reduced (DLS) matches are left out of win-model training, because the label or the length differs.

## Honest testing

**5. Split by season, never at random.** Train to 2022, choose settings on 2023 and 2024, test on 2025 and 2026. Balls of one match share one result. A random split puts neighbouring balls in both train and test, so the model would recognise the match and the score would look much better than it is.

**6. Only information available at the time.** Elo and par score are stored as they stood before each match. A test changes a later result and checks that nothing earlier moves.

**7. Log loss as the main score, with calibration.** The app shows percentages, so they must be true percentages. Accuracy would treat 51% and 99% the same. AUC only checks ordering.

**8. A real baseline.** Win rate by run rate and wickets, as a fan reading the scoreboard would judge. Without one, 0.516 means nothing.

**9. Confidence intervals that resample matches.** There are 140 test matches, not 33,000 independent balls. Resampling balls would give a falsely narrow interval.

## Win probability

**10. One model per innings.** Batting first asks "is this enough?"; chasing asks "can they get there?". The useful inputs differ.

**11. Logistic regression over gradient boosting.** On validation: logistic 0.541, blend 0.547, boosting 0.558. With good inputs and only about 900 training matches, the flexible model overfits. The simpler one is also easier to explain.

**12. A dynamic-programming table as an input.** The first version gave 10 runs off the last ball an 8.6% chance. Three attempts:

| Attempt | Validation | 10 off the last ball |
|---|---|---|
| Rate features only | 0.545 | 8.6% |
| Add a "how unusual is this chase" z-score | 0.546 | 12.7% |
| Exact chase odds from past scoring rates | 0.558 | 0.8% |
| The same, at the scoring level of the ground and period | **0.541** | **0.2%** |

The table works backwards from the last ball: the chance now is the average, over what this ball can produce, of the chance after it. The third attempt failed because scoring has risen, so odds built on older rates called every modern chase too hard. That led to decision 13.

**13. Par score from recent matches and the ground.** Average of the last 60 first innings plus the ground's own difference, shrunk by 10 matches' worth. Average par rose from about 168 in 2022 to 194 in 2026, so a fixed average would be wrong every year.

## Player ratings

**14. Rate against expectation, not raw averages.** A strike rate of 150 at the death is ordinary; in the middle overs it is excellent. Each player is compared with what an average player did in the same over, wickets, season and chase pressure.

**15. Shrink small samples.** Three sixes from three balls is luck. Every rating starts at average and moves only as evidence builds: first a career tendency, then a phase tendency (powerplay, middle, death) around it. The strength was chosen on validation.

**16. Fix the ratings before trusting them.** The first version was no better than ignoring players (gain -0.0006, interval -0.0036 to 0.0023). Causes: old eras were compared with today's scoring, and newcomers were treated as tail-enders. After judging players within their season, modelling chase pressure and giving newcomers a newcomer's rating, the gain became 0.0073 (0.0057 to 0.0091).

**17. Ignore head-to-head records.** Commentators love them. Most pairs have faced each other for a handful of balls. Adding them changed test log loss by 0.0000, and validation preferred the strongest shrinkage offered. They are shown in the app for interest only.

**18. Combine batter and bowler by multiplying tendencies.** Context × batter × bowler, then rescaled to sum to 1 (the log5 idea from baseball). It handles pairs who have never met.

## Simulator

**19. Simulate instead of training a "best bowler" model.** Past data shows only the choice a captain made, and captains use good bowlers in hard moments, so a model trained on it would blame good bowlers for hard overs. Simulation compares choices from the same position. It is still an estimate built on assumptions, not proof of cause.

**20. Same random numbers for every option.** Each bowler faces the same luck, so differences come from the choice. This makes small gaps visible with fewer runs.

**21. Say "too close to call".** If the gap is within simulation noise the app says so. That covers noise only, not errors in the ratings.

**22. Check it against reality, then fix it.** The first version predicted 43% chase wins when 57% happened, was 9 runs low on first-innings totals, and its 80% range held only 64% of the time. Three fixes:
- Batters attack more as the required rate climbs, so chase pressure was added.
- Scoring level now follows the ground's par.
- Whole innings drift together (pitch, dew, form), so each simulation gets its own "day" factor. Its size, 0.1, was chosen on 2023 and 2024, where the 80% range then held 81% of the time.

On the test seasons: 55% predicted v 57% actual, +0.5 runs, 81%.

**23. Plan later overs by a rule.** Remaining overs go to the cheapest legal bowler, filled from the 20th over backwards, so the best death bowler is saved. A full search over every bowling order would be slower and add little.

## AI assistant

**24. An agent with tools, not RAG alone.** RAG finds text. It cannot add up runs over 1,243 matches. So SQL answers counts, search answers stories and rules, and the models answer "what if".

**25. Documents written from data.** Match reports, player profiles and season summaries are generated from the database, plus hand-written notes on rules and methods. News articles would bring copyright problems and facts that cannot be checked.

**26. One fact set per document, no chunk splitting.** Each report is a short paragraph that makes sense alone. Splitting it would separate the score from the teams.

**27. Keyword search (BM25) by default.** On 42 hand-written questions the right document was in the top 5 for 90% with BM25, 81% with offline vectors and 88% with both. Names and years are exact words, which suits keywords. The difference is only one or two questions, so the simplest won. Gemini embeddings can be added and measured with one command.

**28. No vector database.** 2,090 documents fit in memory and search takes milliseconds. A database would add a service and solve nothing at this size.

**29. SQL safety in layers.** One SELECT only, read-only connection, no file or network access, a 10-second limit and a 50-row limit. A prompt saying "please only read" is not security.

**30. Errors go back to the model as text.** It can correct a misspelt name or a wrong column itself. Eight tool rounds at most, then it must answer.

**31. Test the agent, including on what it cannot know.** Expected numbers come from SQL at run time. A right answer without the right tool does not count, because it came from memory. Four questions have no answer in the data and should be declined.

**31a. Read the answers, do not trust the score.** The first run scored 23 of 23, but reading every answer showed that was too kind. For "88/3 chasing 173" the agent had used a target of 174, and the grader passed it because it only looked for a percentage. Three changes followed: the grader now checks the inputs given to the tool and the number reported, the target's description says never to add 1, and the Super Over note gained a missing fact the agent had filled in from memory. The stricter run gave 22 of 23. The miss was a correct refusal in words the grader did not know, so that wording was added. The final 23 of 23 is on questions used for fixing, so it shows nothing is broken, not how accurate the agent is in general.

**31b. Time limits and a backup model.** On the first live run the main free model was overloaded and the program waited silently. Each request now has a 30-second limit, a busy model is skipped for five minutes, and a smaller free model takes over. Bad keys fail at once, because retrying cannot help.

**32. Gemini directly, without LangChain or LangGraph.** The loop is about 40 lines. A framework would hide the part worth understanding. For branching workflows or human approval steps, LangGraph would earn its place.

## Engineering

**33. Everything works without a key except written answers.** Anyone reviewing the project can run it in a minute.

**34. One engine shared by the app and the agent.** Both give the same answer because they call the same code.

**35. Every number can be produced again.** Model results come from `reports/metrics.json` and agent results from `reports/agent_eval.json`, each written by one command.

**36. The app uses models trained on all seasons; the scores come from models that were not.** The test tells how good the method is. The app then uses all the data.
