"""CricIQ web app. Run: streamlit run app.py"""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from criciq import win_model
from criciq.agent import Agent, ModelBusy, has_key
from criciq.config import DB_PATH, REPORT_DIR
from criciq.engine import Engine, UserError, parse_overs

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"

st.set_page_config(page_title="CricIQ", page_icon="🏏", layout="wide")


@st.cache_resource(show_spinner="Loading models…")
def engine() -> Engine:
    return Engine()


@st.cache_resource
def assistant() -> Agent:
    """Kept between questions, so it remembers when the main model is busy and does not wait for it again."""
    return Agent(engine())


@st.cache_data
def match_list() -> pd.DataFrame:
    return (
        engine()
        .con.execute(
            """SELECT match_id, season, team1, team2, winner, date, stage FROM matches
           WHERE result = 'win' AND method IS NULL ORDER BY date DESC, match_id DESC"""
        )
        .df()
    )


@st.cache_data
def match_curve(match_id: str) -> pd.DataFrame:
    states = win_model.load_states(engine().con)
    s = states[states.match_id == match_id].copy()
    s["p"] = engine().win.predict(s)
    s["p_first"] = s.p.where(s.innings == 1, 1 - s.p)
    s["ball"] = s.balls_bowled / 6 + 20 * (s.innings - 1)
    return s


@st.cache_data
def squads() -> pd.DataFrame:
    """Players of each current team, latest season, most used first."""
    return (
        engine()
        .con.execute(
            """SELECT s.team, p.player, p.player_id, count(*) AS n,
                  coalesce(any_value(b.balls), 0) AS bowled, coalesce(any_value(a.balls), 0) AS faced
           FROM squads s JOIN matches m USING (match_id) JOIN players p USING (player_id)
           LEFT JOIN (SELECT player_id, sum(balls) AS balls FROM bowling WHERE season >= 2024 GROUP BY 1) b USING (player_id)
           LEFT JOIN (SELECT player_id, sum(balls) AS balls FROM batting WHERE season >= 2024 GROUP BY 1) a USING (player_id)
           WHERE m.season = (SELECT max(season) FROM matches) GROUP BY ALL ORDER BY s.team, n DESC, p.player"""
        )
        .df()
    )


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color=INK, size=13),
        showlegend=False,
        hoverlabel=dict(bgcolor="white", font_color=INK),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED)
    return fig


def venue_picker(key: str) -> str | None:
    choice = st.selectbox("Ground", ["Average ground", *engine().venues.venue], key=key)
    return None if choice == "Average ground" else choice


def captain_tab():
    st.subheader("Who should bowl the next over?")
    st.caption("Plays the rest of the innings 4,000 times for each choice, then ranks them.")
    table = squads()
    teams = sorted(table.team.unique())
    a, b, c = st.columns(3)
    batting = a.selectbox("Batting side", teams, index=teams.index("Royal Challengers Bengaluru"))
    others = [t for t in teams if t != batting]
    bowling = b.selectbox(
        "Bowling side", others, index=others.index("Mumbai Indians") if "Mumbai Indians" in others else 0
    )
    with c:
        venue = venue_picker("captain_venue")
    a, b, c, d = st.columns(4)
    over = a.number_input("Overs completed", 5, 19, 15)
    runs = b.number_input("Runs", 0, 300, 128)
    wickets = c.number_input("Wickets", 0, 9, 4)
    target = d.number_input("Target (0 if batting first)", 0, 320, 182)

    bat = table[table.team == batting].sort_values("faced", ascending=False).player.tolist()
    a, b, c = st.columns([1, 1, 2])
    striker = a.selectbox("On strike", bat, index=0)
    partner = b.selectbox("Other end", [p for p in bat if p != striker], index=0)
    rest = [p for p in bat if p not in (striker, partner)]
    waiting = c.multiselect("Still to bat, in order", rest, default=rest[: max(9 - wickets, 0)], max_selections=9)

    attack = table[(table.team == bowling) & (table.bowled > 0)].sort_values("bowled", ascending=False)
    options = attack.player.head(8).tolist()
    # A legal starting point: spread the completed overs, at most four each.
    share, done = [], int(over)
    for i in range(len(options)):
        n = min(3, done, -(-done // (min(len(options), 6) - i))) if i < 6 else 0
        share.append(n)
        done -= n
    st.markdown("**Overs already bowled** (untick anyone who is not playing)")
    edited = st.data_editor(
        pd.DataFrame({"Playing": [i < 6 for i in range(len(options))], "Bowler": options, "Overs bowled": share}),
        hide_index=True,
        disabled=["Bowler"],
        key=f"spells-{bowling}-{over}",
        width="stretch",
        column_config={"Overs bowled": st.column_config.NumberColumn(min_value=0, max_value=4, step=1)},
    )
    used = edited[edited.Playing]
    last = st.selectbox("Who bowled the last over?", used[used["Overs bowled"] > 0].Bowler.tolist())
    if used["Overs bowled"].sum() != over:
        st.warning(f"The spells add up to {used['Overs bowled'].sum()} overs, but {over} have been bowled.")
        return
    if not st.button("Simulate", type="primary"):
        return
    bowlers = [{"name": r.Bowler, "overs_bowled": r[3]} for r in used.itertuples()]
    with st.spinner("Playing out the innings…"):
        result = engine().best_next_bowler(
            striker, partner, waiting, bowlers, runs, wickets, over, target or None, venue, last
        )
    rows = result["options"]
    chase = bool(target)
    key = "batting_side_win_probability" if chase else "projected_total"
    best = rows[0]
    close = [r["bowler"] for r in rows if r["too_close_to_call"]]
    shown = f"{best[key]:.0%} chance for the batting side" if chase else f"{best[key]:.0f} runs projected"
    st.success(f"**{best['bowler']}** is the best choice: {shown}.")
    if close:
        st.info(f"Too close to separate from {', '.join(close)}: the gap is smaller than the simulation noise.")
    st.dataframe(
        pd.DataFrame(
            {
                "Bowler": [r["bowler"] for r in rows],
                "Batting side wins" if chase else "Projected total": [
                    f"{r[key]:.1%}" if chase else f"{r[key]:.1f}" for r in rows
                ],
                "Cost v best choice": [
                    "best"
                    if r is best
                    else f"{r['worse_than_best_by'] * 100:+.1f} points"
                    if chase
                    else f"{r['worse_than_best_by']:+.1f} runs"
                    for r in rows
                ],
                "Plan for the remaining overs": [" → ".join(r["plan"]) for r in rows],
            }
        ),
        hide_index=True,
        width="stretch",
    )


def situation_tab():
    st.subheader("Who is winning from here?")
    left, right = st.columns([1, 2], gap="large")
    with left:
        chase = st.radio("Innings", ["Chasing", "Batting first"], horizontal=True) == "Chasing"
        a, b = st.columns(2)
        runs = a.number_input("Runs so far", 0, 300, 88)
        wickets = b.number_input("Wickets down", 0, 9, 3)
        a, b = st.columns(2)
        overs = a.text_input("Overs (11.3 = 11 overs, 3 balls)", "11")
        target = b.number_input("Target", 1, 320, 173, disabled=not chase)
        venue = venue_picker("situation_venue")
    r = engine().win_probability(2 if chase else 1, runs, wickets, overs, target if chase else None, venue)
    with right:
        a, b, c = st.columns(3)
        a.metric("Batting side wins", f"{r['batting_side_win_probability']:.0%}")
        b.metric("Par score here", r["ground_par_score"])
        if chase:
            rate = r["required_rate"]
            c.metric(
                "Needed",
                f"{r['runs_needed']} off {r['balls_left']}",
                f"{rate} an over" if rate else None,
                delta_color="off",
                delta_arrow="off",
            )
        balls = parse_overs(overs)
        if balls < 120 and not (chase and r["runs_needed"] == 0):
            st.markdown("**What the next over could do**")
            cells = []
            for lost in (0, 1, 2):
                if wickets + lost > 9:
                    continue
                for scored in (2, 6, 10, 15, 20):
                    after = min(balls + 6, 119 if not chase else 120)
                    p = engine().win_probability(
                        2 if chase else 1,
                        runs + scored,
                        wickets + lost,
                        f"{after // 6}.{after % 6}",
                        target if chase else None,
                        venue,
                    )["batting_side_win_probability"]
                    cells.append({"Wickets lost": lost, "runs": f"{scored} runs", "p": p})
            grid = pd.DataFrame(cells).pivot(index="Wickets lost", columns="runs", values="p")
            grid = grid[["2 runs", "6 runs", "10 runs", "15 runs", "20 runs"]]
            st.dataframe(grid.style.format("{:.0%}"), width="stretch")


def replay_tab():
    st.subheader("Replay a real match")
    matches = match_list()
    a, b = st.columns([1, 3])
    season = a.selectbox("Season", sorted(matches.season.unique(), reverse=True))
    options = matches[matches.season == season]
    label = {
        m.match_id: f"{m.date.day} {m.date:%b}, {m.date.year}: {m.team1} v {m.team2}"
        + ("" if m.stage == "League" else f" ({m.stage})")
        for m in options.itertuples()
    }
    match_id = b.selectbox("Match", options.match_id, format_func=label.get)
    m = options[options.match_id == match_id].iloc[0]
    s = match_curve(match_id)
    innings = s.innings.map({1: m.team1, 2: m.team2})
    text = [
        f"{who}: {r}/{w} after {b // 6}.{b % 6} overs"
        for who, r, w, b in zip(innings, s.runs, s.wickets_lost, s.balls_bowled, strict=True)
    ]
    fig = go.Figure(
        go.Scatter(
            x=s.ball,
            y=s.p_first,
            mode="lines",
            line=dict(color=BLUE, width=2),
            text=text,
            hovertemplate="%{text}<br>" + m.team1 + " win chance: %{y:.0%}<extra></extra>",
        )
    )
    fig.add_hline(y=0.5, line=dict(color=MUTED, width=1, dash="dash"))
    fig.add_vline(x=20, line=dict(color="#c2c2c2", width=1))
    fig.update_xaxes(
        range=[0, 40],
        tickvals=[0, 5, 10, 15, 20, 25, 30, 35, 40],
        ticktext=["0", "5", "10", "15", "20 | 0", "5", "10", "15", "20"],
        title=f"Overs: {m.team1} bat, then {m.team2} chase",
    )
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title=f"{m.team1} win chance")
    st.plotly_chart(style(fig), width="stretch")
    report = next(d for d in engine().index.documents if d.id == f"match:{match_id}")
    st.write(report.text)
    st.caption(
        "The model behind this chart has trained on past seasons including this match. "
        "Its honest test scores, on seasons it had not seen, are in the last tab."
    )


def matchup_tab():
    st.subheader("Batter v bowler")
    players = engine().players
    names = players.player.tolist()
    a, b = st.columns(2)
    batter = a.selectbox("Batter", names, index=names.index("V Kohli"))
    bowler = b.selectbox("Bowler", names, index=names.index("JJ Bumrah"))
    if batter == bowler:
        st.info("Pick two different players.")
        return
    r = engine().matchup(batter, bowler)
    st.dataframe(
        pd.DataFrame(r["predicted"]).rename(
            columns={
                "phase": "Overs",
                "runs_per_over": "Runs per over",
                "wicket_pct_per_ball": "Wicket chance per ball (%)",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    f = r["actual_record"]
    st.write(f"Actual IPL record: {f['runs']} runs off {f['balls']} balls, out {f['dismissals']} times.")
    st.caption(
        "The prediction uses each player's whole record. Head-to-head records were tested and did not "
        "improve predictions, so they are shown for interest only."
    )


def ask_tab():
    st.subheader("Ask CricIQ")
    examples = [
        "Which bowler has the most wickets in overs 16 to 20 since 2020?",
        "What was the turning point of the 2025 final?",
        "What is the Impact Player rule?",
    ]
    picked = st.pills("Try one", examples, label_visibility="collapsed")
    with st.form("ask", border=False):
        typed = st.text_input("Your question", placeholder="Or type your own question")
        sent = st.form_submit_button("Ask", type="primary")
    question = typed.strip() if sent and typed.strip() else picked
    if not question:
        return
    st.markdown(f"**{question}**")
    if not has_key():
        st.info(
            "Add a free Gemini key to the .env file for written answers. Until then, here is what the search finds."
        )
        for d in engine().search(question, 3):
            st.markdown(f"**{d['title']}**  \n{d['text']}")
        return
    with st.spinner("Thinking…"):
        try:
            answer = assistant().ask(question)
        except ModelBusy:
            st.warning("Gemini is busy or the free limit is used up. Please try again in a few minutes.")
            return
        except Exception as e:  # network, quota or key problems should not break the page
            st.error(
                f"Gemini could not answer: {type(e).__name__}. Check the key and the free-tier limit, then try again."
            )
            return
    st.write(answer.text)
    if answer.steps:
        with st.expander(
            f"How it found this ({len(answer.steps)} tool call{'s' if len(answer.steps) > 1 else ''})"
        ):
            for i, s in enumerate(answer.steps):
                failed = "error" in json.loads(s["output"])
                retried = failed and any(later["tool"] == s["tool"] for later in answer.steps[i + 1 :])
                label = " (failed, then retried)" if retried else " (failed)" if failed else ""
                st.markdown(f"**{s['tool']}**{label}")
                st.code(
                    s["input"].get("sql") or json.dumps(s["input"], indent=1),
                    language="sql" if "sql" in s["input"] else "json",
                )
                if not retried:  # the retry below shows the result, so the raw error is only noise
                    st.code(s["output"][:1500], language="json")


def quality_tab():
    st.subheader("How good is it?")
    r = json.loads((REPORT_DIR / "metrics.json").read_text())
    win, sim, search = r["win_model"], r["simulator"], r["search"]
    st.write(
        f"Model and simulator scores are on the 2025 and 2026 seasons ({win['matches']['test']} matches), which they had not trained on."
    )
    a, b, c, d = st.columns(4)
    a.metric(
        "Win model AUC",
        f"{win['test']['model']['auc']:.2f}",
        f"baseline {win['test']['baseline']['auc']:.2f}",
        delta_color="off",
        delta_arrow="off",
    )
    b.metric(
        "Win model log loss",
        f"{win['test']['model']['log_loss']:.3f}",
        f"baseline {win['test']['baseline']['log_loss']:.3f}",
        delta_color="off",
        delta_arrow="off",
    )
    c.metric(
        "Simulator 80% range holds",
        f"{sim['first_innings']['coverage_of_80pct_interval']:.0%}",
        "ideal 80%",
        delta_color="off",
        delta_arrow="off",
    )
    d.metric(
        "Search finds the right document",
        f"{search['bm25']['recall@5']:.0%}",
        f"{search['questions']} questions",
        delta_color="off",
        delta_arrow="off",
    )
    a, b = st.columns(2)
    a.image(str(REPORT_DIR / "figures" / "calibration.png"))
    b.image(str(REPORT_DIR / "figures" / "log_loss_by_over.png"))


st.title("🏏 CricIQ")
st.caption("An AI cricket strategist trained on every ball of IPL cricket since 2008.")
if not DB_PATH.exists():
    st.error("The data is not built yet. Run `python -m criciq.build` first (about a minute).")
    st.stop()
tabs = {
    "Captain's call": captain_tab,
    "Match situation": situation_tab,
    "Match replay": replay_tab,
    "Matchups": matchup_tab,
    "Ask": ask_tab,
    "How good is it?": quality_tab,
}
for tab, show in zip(st.tabs(list(tabs)), tabs.values(), strict=True):
    with tab:
        try:
            show()
        except UserError as e:
            st.warning(str(e))
st.caption("Data: Cricsheet (cricsheet.org), Open Data Commons Attribution License.")
