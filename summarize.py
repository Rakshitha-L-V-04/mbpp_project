"""Summarize all logs/*.json files (one JSON record per line).

Prints the tables and saves them to results/:
    simple_summary.txt    one line per model / run / setup + total over runs
    summary.md            all tables in one readable file
    per_run.csv           one row per model / setup / run
    per_setup.csv         pass@1 per model / setup, all runs together
    failure_reasons.csv   why tasks failed, per model / setup
    disagreements.csv     tasks where the setups disagree
    failures.csv          every failed task-run: function, reason, error

Only runs RUNS (1, 2, 3) and the first N_TASKS (20) tasks of each run are
used, the same as plot_pass1.py. With greedy decoding every run sees the
same 20 tasks; other logs (for example the 100-task run 10) are left out.

For the pass@1 charts run plot_pass1.py.
"""

import glob
from datetime import datetime
from pathlib import Path

import pandas as pd

OUT = Path("results")
RUNS = [1, 2, 3]   # runs to include (greedy: same 20 tasks every run)
N_TASKS = 20       # tasks per run to include
MODEL_ORDER = {"qwen": 0, "llama": 1}

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 120)


def short_name(model):
    """Qwen2.5-Coder-1.5B-Instruct -> qwen, Llama-3.2-1B-Instruct -> llama"""
    low = model.lower()
    return next((k for k in ("qwen", "llama", "gemma") if k in low), model)


def load_logs():
    files = sorted(glob.glob("logs/*.json"))
    if not files:
        raise SystemExit("No logs/*.json files found")
    df = pd.concat([pd.read_json(f, lines=True) for f in files],
                   ignore_index=True)
    df["model"] = df["model"].str.split("/").str[-1]
    # Older logs may not have the newer fields.
    defaults = [("fail_reason", None), ("hit_max_tokens", False),
                ("function", None), ("plan_cut_off", False)]
    for col, default in defaults:
        if col not in df:
            df[col] = default
    df["plan_cut_off"] = df["plan_cut_off"].fillna(False).astype(bool)
    df["label"] = df["model"].map(short_name)
    # Only the chosen runs, and only their first N_TASKS tasks (the same
    # tasks in every run, picked by run_setup.py's fixed dataset seed).
    df = df[df["run"].isin(RUNS)]
    df = (df.groupby(["label", "setup", "run"], group_keys=False)
          .head(N_TASKS).reset_index(drop=True))
    if df.empty:
        raise SystemExit(f"No logs for runs {RUNS}")
    n_files = sum(1 for f in files
                  if any(f.endswith(f"_run{r}.json") for r in RUNS))
    return df, n_files


def line(label, g, spread=""):
    """One line of the simple summary."""
    pct = 100 * g["passed"].mean()
    gpu, wall = g["gpu_seconds"], g["wall_seconds"]
    return (f"{label} : {pct:5.1f} %  {int(g['passed'].sum())}/{len(g)}"
            f"{spread}"
            f"  |  GPU {gpu.mean():5.2f} s/task ({gpu.sum():6.1f} s total)"
            f"  |  time {wall.mean():5.2f} s/task "
            f"({wall.sum():6.1f} s total)"
            f"  |  {g['total_tokens'].mean():6.1f} tokens/task")


def simple_summary(df):
    lines = []
    models = sorted(df["label"].unique(),
                    key=lambda m: (MODEL_ORDER.get(m, 9), m))
    for model in models:
        dm = df[df["label"] == model]
        setups = sorted(dm["setup"].unique())
        for run in sorted(dm["run"].unique()):          # X/20 per run
            for setup in setups:
                g = dm[(dm["run"] == run) & (dm["setup"] == setup)]
                if len(g):
                    lines.append(line(f"{model:<6} run {run}    "
                                      f"setup {setup}", g))
            lines.append("")
        for setup in setups:                            # all runs together
            g = dm[dm["setup"] == setup]
            note = ""
            n_runs = g["run"].nunique()
            if n_runs > 1:
                differ = int((g.groupby("task_id")["passed"].nunique()
                              > 1).sum())
                note = (f" (identical in {n_runs} runs)" if differ == 0
                        else f" ({differ} tasks differ between runs)")
            lines.append(line(f"{model:<6} ALL runs setup {setup}", g,
                              note))
        lines += ["", "-" * 60, ""]
    return "\n".join(lines).rstrip("-\n ")


def main():
    OUT.mkdir(exist_ok=True)
    df, n_files = load_logs()
    sections = []   # (title, text) for summary.md

    def show(title, table, csv_name=None):
        """Print a table, keep it for summary.md, optionally save CSV."""
        text = table.to_string() if len(table) else "None"
        print(f"=== {title} ===\n{text}\n")
        sections.append((title, text))
        if csv_name:
            table.to_csv(OUT / csv_name)

    # 0. Simple summary
    simple_text = simple_summary(df)
    print(f"=== Simple summary ===\n{simple_text}\n")
    (OUT / "simple_summary.txt").write_text(simple_text + "\n")
    sections.append(("Simple summary", simple_text))

    missing = sorted({"qwen", "llama"} - set(df["label"]))
    if missing:
        note = (f"WARNING: no logs yet for {', '.join(missing)} "
                f"(job still running or failed?)")
        print(note + "\n")
        sections.append(("Warning", note))

    # 1. One row per model, setup and run
    per_run = df.groupby(["model", "setup", "run"]).agg(
        tasks=("task_id", "count"),
        passed=("passed", "sum"),
        pass_rate=("passed", "mean"),
        avg_tokens=("total_tokens", "mean"),
        avg_gpu_s=("gpu_seconds", "mean"),
        avg_wall_s=("wall_seconds", "mean"),
        code_cut_off=("hit_max_tokens", "sum"),
        plan_cut_off=("plan_cut_off", "sum"),
    ).round(2)
    show("Per run", per_run, "per_run.csv")

    # 2. One row per model and setup, all runs together
    per_setup = df.groupby(["model", "setup"]).agg(
        runs=("run", "nunique"),
        attempts=("task_id", "count"),
        passed=("passed", "sum"),
        pass_at_1=("passed", "mean"),
        avg_tokens=("total_tokens", "mean"),
        avg_gpu_s=("gpu_seconds", "mean"),
        avg_wall_s=("wall_seconds", "mean"),
    ).round(3)
    show("Per setup (all runs together)", per_setup, "per_setup.csv")

    # 3. Why did tasks fail?
    failed = df[~df["passed"]].copy()
    if len(failed):
        reasons = pd.crosstab([failed["model"], failed["setup"]],
                              failed["fail_reason"].fillna("unknown"))
    else:
        reasons = pd.DataFrame()
    show("Failure reasons (count of failed task-runs)", reasons,
         "failure_reasons.csv")

    # 4. Per task: in how many runs did each setup pass?
    per_task = (df.groupby(["model", "task_id", "setup"])["passed"].sum()
                .unstack("setup").fillna(0).astype(int))
    disagree = per_task[per_task.nunique(axis=1) > 1]
    show("Tasks where setups disagree (number of passing runs)", disagree,
         "disagreements.csv")

    # 5. Every failure in one list
    cols = ["model", "setup", "run", "task_id", "function", "fail_reason",
            "why" if "why" in failed else "error"]
    fail_list = failed[[c for c in cols if c in failed]].sort_values(
        ["model", "task_id", "setup", "run"])
    fail_list.to_csv(OUT / "failures.csv", index=False)
    print(f"{len(fail_list)} failed task-runs listed in "
          f"{OUT / 'failures.csv'}\n")

    # 6. Broken code extraction: empty code, or ``` left inside
    bad = df[df["code"].str.contains("```")
             | (df["code"].str.strip() == "")]
    print("Suspicious code extractions:", len(bad))
    bad_heads = []
    for _, row in bad.iterrows():
        head = (f"{row['model']} | setup {row['setup']} | "
                f"run {row['run']} | task {row['task_id']}")
        print("-" * 60)
        print(head)
        print("Extracted code:", repr(row["code"]))
        print("Last raw reply:")
        print(row["raw_replies"][-1])
        bad_heads.append(head)
    sections.append(("Suspicious code extractions",
                     "\n".join(bad_heads) or "None"))

    # summary.md
    with open(OUT / "summary.md", "w") as f:
        f.write("# MBPP results summary\n\n")
        f.write(f"Generated {datetime.now():%Y-%m-%d %H:%M} from "
                f"{n_files} log files, {len(df)} task-runs.\n\n")
        f.write("Models: " + ", ".join(sorted(df["model"].unique()))
                + "\n\n")
        for title, text in sections:
            f.write(f"## {title}\n\n```\n{text}\n```\n\n")

    print(f"\nSaved summary.md and CSV files to {OUT}/")


if __name__ == "__main__":
    main()