"""Run one setup on N MBPP tasks with one model, and log every task.

Usage:
    python run_setup.py SETUP [RUN] [N_TASKS] [MODEL]
    python run_setup.py A 1 20 llama

MODEL is a short name from common.MODELS ("qwen" or "llama").
"""

import argparse
import json
import time
from pathlib import Path

from datasets import load_dataset
from transformers import set_seed

import common
from runner import explain, run_tests
from setups import SETUPS

DATASET_SEED = 42   # which tasks are picked (same for every run)


def task_seed(run, task_id):
    """Sampling seed: reproducible, but different for every run."""
    return 1000 * run + task_id


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("setup", choices=sorted(SETUPS))
    parser.add_argument("run", nargs="?", type=int, default=1)
    parser.add_argument("n_tasks", nargs="?", type=int, default=20)
    parser.add_argument("model", nargs="?", default="qwen",
                        choices=sorted(common.MODELS))
    return parser.parse_args()


def make_record(args, task, result, test, seed, wall_seconds,
                test_seconds):
    """Everything about one task-run, for logs/<model>_setup<X>_run<N>."""
    calls = result["calls"]
    record = {
        "setup": args.setup,
        "run": args.run,
        "task_id": task["task_id"],
        "model": common.MODEL_NAME,
        # decoding settings, so every log says how it was made
        "seed": seed,
        "do_sample": common.DO_SAMPLE,
        "temperature": common.TEMPERATURE if common.DO_SAMPLE else 0.0,
        "top_p": common.TOP_P if common.DO_SAMPLE else None,
        # test results
        "passed": test["passed"],
        "n_tests": test["n_tests"],
        "n_passed": test["n_passed"],
        "fail_reason": test["fail_reason"],
        "function": test["function"],
        "defined_functions": test["defined_functions"],
        "error": test["error"],
        "failed_tests": test["failed_tests"],
        # cost
        "n_calls": len(calls),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "total_tokens": sum(c["prompt_tokens"] + c["completion_tokens"]
                            for c in calls),
        "gpu_seconds": sum(c["seconds"] for c in calls),
        "wall_seconds": wall_seconds,     # generation only
        "test_seconds": test_seconds,
        "hit_max_tokens": calls[-1]["hit_max_tokens"],  # code cut off
        "plan_cut_off": len(calls) > 1 and calls[0]["hit_max_tokens"],
        # what the model produced
        "plan": result["plan"],
        "code": result["code"],
        "raw_replies": [c["text"] for c in calls],
    }
    record["why"] = explain(record)   # one readable line ("" if passed)
    return record


def simple_record(task, test, why):
    """Short version: function, result, first failed test, why."""
    failed = test["failed_tests"]
    if test["passed"]:
        failed_test = None
    elif failed:
        failed_test = failed[0]["test"]
    else:
        failed_test = "(no test could run)"
    return {
        "task_id": task["task_id"],
        "function": test["function"],
        "result": "PASS" if test["passed"] else "FAIL",
        "tests_passed": f"{test['n_passed']}/{test['n_tests']}",
        "failed_test": failed_test,
        "why": why or None,
    }


def main():
    args = parse_args()
    setup = SETUPS[args.setup]
    common.load_model(args.model)

    ds = load_dataset("google-research-datasets/mbpp", "sanitized",
                      split="test")
    tasks = ds.shuffle(seed=DATASET_SEED).select(range(args.n_tasks))

    name = f"{args.model}_setup{args.setup}_run{args.run}.json"
    log_path = Path("logs") / name
    simple_path = Path("logs/simple") / name
    simple_path.parent.mkdir(parents=True, exist_ok=True)
    simple = []
    passed_count = 0

    with open(log_path, "w") as log:
        for task in tasks:
            seed = task_seed(args.run, task["task_id"])
            set_seed(seed)

            start = time.perf_counter()
            result = setup(task)
            wall_seconds = time.perf_counter() - start

            start = time.perf_counter()
            test = run_tests(result["code"], task["test_list"],
                             task["test_imports"])
            test_seconds = time.perf_counter() - start

            record = make_record(args, task, result, test, seed,
                                 wall_seconds, test_seconds)
            log.write(json.dumps(record) + "\n")
            log.flush()   # on disk now, in case the job crashes later

            simple.append(simple_record(task, test, record["why"]))
            simple_path.write_text(json.dumps(simple, indent=2))

            passed_count += test["passed"]
            status = "PASS" if test["passed"] else f"FAIL: {record['why']}"
            print(f"{args.model} | setup {args.setup} | run {args.run} | "
                  f"task {task['task_id']} -> {status} | "
                  f"{record['total_tokens']} tokens | "
                  f"{record['gpu_seconds']:.2f}s")

    print(f"{args.model} setup {args.setup} run {args.run} pass rate: "
          f"{passed_count}/{len(tasks)}")
    print("Log saved to:", log_path)
    print("Simple log saved to:", simple_path)


if __name__ == "__main__":
    main()
