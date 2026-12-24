"""Build everything from scratch: python -m criciq.build  (about a minute)"""

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data, documents, ratings, retrieval, sim_check, win_model
from .config import EVAL_DIR, REPORT_DIR

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


def _axes(title, subtitle, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=160)
    fig.subplots_adjust(top=0.82, left=0.13, right=0.96, bottom=0.13)
    fig.text(0.13, 0.94, title, fontsize=12.5, weight="bold", color=INK)
    fig.text(0.13, 0.885, subtitle, fontsize=9, color=MUTED)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    return fig, ax


def calibration_chart(test):
    fig, ax = _axes(
        "Predicted chances match what really happened",
        "Every ball of the 2025 and 2026 seasons, which the model never saw",
        "Predicted win chance",
        "Actual win rate",
    )
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    ax.text(0.8, 0.86, "perfect", color=MUTED, fontsize=8.5, rotation=38)
    bins = np.minimum((test.p * 10).astype(int), 9)
    g = test.groupby(bins).agg(p=("p", "mean"), won=("won", "mean"))
    ax.plot(g.p, g.won, color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor="white")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    fig.savefig(REPORT_DIR / "figures" / "calibration.png")
    plt.close(fig)


def progress_chart(test):
    fig, ax = _axes(
        "The model beats the scoreboard at every stage",
        "Log loss by over on unseen seasons (lower is better)",
        "Over of the match (1 to 20 first innings, 21 to 40 chase)",
        "Log loss",
    )
    x = test.over + 1 + 20 * (test.innings - 1)
    for column, colour, label in (("p_base", ORANGE, "Scoreboard baseline"), ("p", BLUE, "CricIQ model")):
        curve = win_model.point_loss(test.won, test[column]).groupby(x).mean()
        ax.plot(curve.index, curve, color=colour, linewidth=2, label=label)
    ax.axhline(np.log(2), color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    ax.text(40, np.log(2) + 0.01, "coin toss", color=MUTED, fontsize=8.5, ha="right")
    ax.set(xlim=(1, 40), ylim=(0, 0.85))
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    fig.savefig(REPORT_DIR / "figures" / "log_loss_by_over.png")
    plt.close(fig)


def main():
    start = time.time()

    def step(text):
        print(f"[{time.time() - start:5.1f}s] {text}", flush=True)

    (REPORT_DIR / "figures").mkdir(parents=True, exist_ok=True)
    step("Downloading and loading matches")
    size = data.build_database()
    con = data.connect()
    step(f"{size['matches']} matches, {size['balls']} balls. Training the win model")
    win, test = win_model.train_and_evaluate(con)
    calibration_chart(test)
    progress_chart(test)
    step("Rating players")
    players = ratings.train_and_evaluate(con)
    step("Checking the simulator against real matches")
    simulator = sim_check.evaluate(con)
    step("Writing the search library")
    index = retrieval.SearchIndex(documents.build_documents(con, win_model.load_model()))
    retrieval.save(index)
    search = retrieval.evaluate(index, json.loads((EVAL_DIR / "retrieval_questions.json").read_text()))
    report = {
        "data": size | {"documents": len(index.documents)},
        "win_model": win,
        "player_ratings": players,
        "simulator": simulator,
        "search": search,
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=1))
    step("Done. Results are in reports/metrics.json. Start the app with: streamlit run app.py")


if __name__ == "__main__":
    main()
