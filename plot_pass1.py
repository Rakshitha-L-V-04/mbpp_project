"""pass@1 comparison of setups A, B and C as one table and charts.

Run after the jobs have finished (login node is fine, no GPU needed):
    python plot_pass1.py

Reads every logs/*.json file (same as summarize.py) and saves to results/:
    pass1_summary.csv     one row per model / setup: pass@1, cost
    pass1_dashboard.png   everything on one page (scorecard + 3 charts)
    pass1_bars.png        pass@1 per setup
    pass1_cost.png        pass@1 vs GPU seconds per task
    pass1_tokens.png      tokens per task

Only runs RUNS (1, 2, 3) and the first N_TASKS (20) tasks of each run are
used. With greedy decoding every run sees the same 20 tasks, so other logs
(for example the 100-task run 10) are left out: they would count those 20
tasks again and mix in a different task set.

pass@1 = tasks passed / tasks attempted.
"same in all runs" = every task passed or failed the same way in every
run (expected with greedy decoding: that is the reproducibility check).
"""

import glob
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")            # no screen on the cluster: draw to files
import matplotlib.pyplot as plt  # noqa: E402  (must come after use())

OUT = Path("results")
RUNS = [1, 2, 3]   # runs to include (greedy: same 20 tasks every run)
N_TASKS = 20       # tasks per run to include
SETUPS = ["A", "B", "C"]
SETUP_NAMES = {"A": "Single agent", "B": "Plan then code",
               "C": "Planner + coder team"}
MODEL_ORDER = ["qwen", "llama"]
COLORS = {"qwen": "#3b6fd8", "llama": "#e07b39"}
NICE = {"qwen": "Qwen2.5-Coder-1.5B", "llama": "Llama-3.2-1B"}
GOOD, BAD, SAME = "#d9f2d9", "#f8d7d7", "#f2f2f2"


def short_name(model):
    """Qwen/Qwen2.5-Coder-1.5B-Instruct -> qwen, ...Llama... -> llama"""
    low = model.lower()
    return next((k for k in MODEL_ORDER if k in low), model)


def load_logs():
    files = sorted(glob.glob("logs/*.json"))
    if not files:
        raise SystemExit("No logs/*.json files found")
    df = pd.concat([pd.read_json(f, lines=True) for f in files],
                   ignore_index=True)
    df["label"] = df["model"].map(short_name)
    # Only the chosen runs, and only their first N_TASKS tasks (the same
    # tasks in every run, picked by run_setup.py's fixed dataset seed).
    df = df[df["run"].isin(RUNS)]
    df = (df.groupby(["label", "setup", "run"], group_keys=False)
          .head(N_TASKS).reset_index(drop=True))
    if df.empty:
        raise SystemExit(f"No logs for runs {RUNS}")
    return df


def tasks_that_differ(g):
    """How many tasks passed in one run but failed in another."""
    per_task = g.groupby("task_id")["passed"].nunique()
    return int((per_task > 1).sum())


def make_summary(df, models):
    """One row per model and setup."""
    rows = []
    for m in models:
        base = None   # pass@1 of setup A, to compare B and C against
        for s in SETUPS:
            g = df[(df["label"] == m) & (df["setup"] == s)]
            if g.empty:
                continue
            pass1 = 100 * g["passed"].mean()
            if s == "A":
                base = pass1
            delta = None if base is None or s == "A" else pass1 - base
            differ = tasks_that_differ(g)
            per_run = g.groupby("run")["passed"].sum()
            rows.append({
                "model": m,
                "setup": s,
                "setup_name": SETUP_NAMES[s],
                "pass@1 %": round(pass1, 1),
                "passed": int(g["passed"].sum()),
                "attempts": len(g),
                "vs A (pts)": None if delta is None else round(delta, 1),
                "runs": g["run"].nunique(),
                "tasks/run": int(g.groupby("run").size().max()),
                "passed/run": round(per_run.mean(), 1),
                "same in all runs": "yes" if differ == 0
                else f"no ({differ} tasks differ)",
                "GPU s/task": round(g["gpu_seconds"].mean(), 2),
                "tokens/task": round(g["total_tokens"].mean()),
            })
    return pd.DataFrame(rows)


class Charts:
    """Each draw_* method fills one matplotlib panel (ax), so the same
    chart can go on the dashboard page and into its own file."""

    def __init__(self, summary, models):
        self.summary = summary
        self.models = models
        self.width = 0.8 / len(models)   # bar width in grouped charts

    def row(self, m, s):
        """Summary row for one model and setup (None if not run)."""
        r = self.summary[(self.summary["model"] == m)
                         & (self.summary["setup"] == s)]
        return None if r.empty else r.iloc[0]

    def bar_x(self, i, j):
        """x position of model i's bar in setup group j."""
        return j + (i - (len(self.models) - 1) / 2) * self.width

    def draw_scorecard(self, ax):
        """Coloured table: pass@1, passed/attempts, change vs A."""
        ax.axis("off")
        ax.set_title("pass@1 scorecard", loc="left", fontsize=13,
                     fontweight="bold")
        texts, colors = [], []
        for m in self.models:
            line, line_colors = [], []
            for s in SETUPS:
                r = self.row(m, s)
                if r is None:
                    line.append("-")
                    line_colors.append("white")
                    continue
                per_run = r["passed/run"]
                per_run = (f"{per_run:.0f}" if per_run == int(per_run)
                           else f"{per_run:.1f}")
                text = (f"{r['pass@1 %']:.1f}%\n"
                        f"{per_run}/{r['tasks/run']} tasks passed per run\n")
                delta = r["vs A (pts)"]
                if s == "A":
                    text += "baseline"
                    line_colors.append(SAME)
                else:
                    text += f"{delta:+.1f} pts vs A"
                    line_colors.append(GOOD if delta >= 5
                                       else BAD if delta <= -5 else SAME)
                line.append(text)
            texts.append(line)
            colors.append(line_colors)
        table = ax.table(
            cellText=texts, cellColours=colors,
            rowLabels=[NICE[m] for m in self.models],
            colLabels=[f"{s} · {SETUP_NAMES[s]}" for s in SETUPS],
            cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 3.6)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor("#cccccc")
            if r == 0:
                cell.set_text_props(fontweight="bold")
            if c == -1:
                cell.set_text_props(fontweight="bold",
                                    color=COLORS[self.models[r - 1]])
        same = (self.summary["same in all runs"] == "yes").all()
        runs = self.summary["runs"].max()
        note = "Green: 5+ points better than A.  Red: 5+ points worse."
        if runs > 1:
            note += (f"  All runs identical ({runs} runs)." if same else
                     "  Runs differ: see pass1_summary.csv.")
        ax.text(0, -0.02, note, transform=ax.transAxes, fontsize=9,
                color="#666666", va="top")

    def draw_bars(self, ax):
        """pass@1 per setup, one bar per model."""
        for i, m in enumerate(self.models):
            for j, s in enumerate(SETUPS):
                r = self.row(m, s)
                if r is None:
                    continue
                x, p = self.bar_x(i, j), r["pass@1 %"]
                ax.bar(x, p, self.width * 0.92, color=COLORS[m],
                       label=NICE[m] if j == 0 else None)
                ax.text(x, p + 1.5, f"{p:.1f}%", ha="center",
                        va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(SETUPS)))
        ax.set_xticklabels([f"{s}\n{SETUP_NAMES[s]}" for s in SETUPS])
        ax.set_ylim(0, max(80, self.summary["pass@1 %"].max() + 12))
        ax.set_ylabel("pass@1 (%)")
        ax.set_title("pass@1 by setup", loc="left", fontsize=11,
                     fontweight="bold")
        ax.legend(frameon=False, loc="upper right")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    def draw_cost(self, ax):
        """pass@1 against GPU time: top-left = best value."""
        for m in self.models:
            for s in SETUPS:
                r = self.row(m, s)
                if r is None:
                    continue
                x, y = r["GPU s/task"], r["pass@1 %"]
                ax.scatter(x, y, s=380, color=COLORS[m], edgecolor="white",
                           linewidth=1.5, zorder=3)
                ax.text(x, y, s, ha="center", va="center", color="white",
                        fontweight="bold", zorder=4)
            ax.scatter([], [], color=COLORS[m], s=80, label=NICE[m])
        s = self.summary
        ax.set_xlim(0, s["GPU s/task"].max() * 1.15)
        ax.set_ylim(max(0, s["pass@1 %"].min() - 10),
                    s["pass@1 %"].max() + 15)
        ax.set_xlabel("GPU seconds per task")
        ax.set_ylabel("pass@1 (%)")
        ax.set_title("Accuracy vs compute cost (top-left is best)",
                     loc="left", fontsize=11, fontweight="bold")
        ax.legend(frameon=False, loc="upper center", ncol=len(self.models))
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)

    def draw_tokens(self, ax):
        """Average tokens (prompt + completion) per task."""
        for i, m in enumerate(self.models):
            for j, s in enumerate(SETUPS):
                r = self.row(m, s)
                if r is None:
                    continue
                x, t = self.bar_x(i, j), r["tokens/task"]
                ax.bar(x, t, self.width * 0.92, color=COLORS[m],
                       label=NICE[m] if j == 0 else None)
                ax.text(x, t + 15, f"{t:,}", ha="center", va="bottom",
                        fontsize=9)
        ax.set_xticks(range(len(SETUPS)))
        ax.set_xticklabels(SETUPS)
        ax.set_ylim(0, self.summary["tokens/task"].max() * 1.15)
        ax.set_ylabel("tokens per task")
        ax.set_title("Tokens per task (B and C make 2 model calls)",
                     loc="left", fontsize=11, fontweight="bold")
        ax.legend(frameon=False, loc="upper left")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)


def main():
    OUT.mkdir(exist_ok=True)
    df = load_logs()
    models = [m for m in MODEL_ORDER if m in set(df["label"])]
    models += sorted(set(df["label"]) - set(models))   # extra models last
    for m in models:
        COLORS.setdefault(m, "#777777")
        NICE.setdefault(m, m)

    summary = make_summary(df, models)
    summary.to_csv(OUT / "pass1_summary.csv", index=False)
    print(summary.to_string(index=False), "\n")
    charts = Charts(summary, models)

    # One page with everything
    fig = plt.figure(figsize=(14, 11))
    grid = fig.add_gridspec(3, 2, height_ratios=[0.9, 1.2, 1.1],
                            hspace=0.45, wspace=0.22)
    charts.draw_scorecard(fig.add_subplot(grid[0, :]))
    charts.draw_bars(fig.add_subplot(grid[1, :]))
    charts.draw_cost(fig.add_subplot(grid[2, 0]))
    charts.draw_tokens(fig.add_subplot(grid[2, 1]))
    n_runs = df["run"].nunique()
    n_tasks = df.groupby(["label", "setup", "run"]).size().max()
    fig.suptitle(f"MBPP pass@1: single agent vs agent team   "
                 f"({n_runs} runs x {n_tasks} tasks per model and setup)",
                 fontsize=15, fontweight="bold", x=0.06, ha="left")
    fig.savefig(OUT / "pass1_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Each chart on its own (handy for slides)
    singles = [("pass1_bars", charts.draw_bars, (10, 5)),
               ("pass1_cost", charts.draw_cost, (7, 5)),
               ("pass1_tokens", charts.draw_tokens, (7, 5))]
    for name, draw, size in singles:
        fig, ax = plt.subplots(figsize=size)
        draw(ax)
        fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved pass1_summary.csv and 4 PNG charts to {OUT}/")


if __name__ == "__main__":
    main()