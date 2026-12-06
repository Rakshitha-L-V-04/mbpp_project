"""The three setups that are compared.

A: single agent, one call (task in, code out).
B: one agent, plan first, then code, in the same conversation.
C: team. A planner agent writes the plan, a separate coder agent
   (new conversation) implements it.

All three get the same task text, so only the setup differs.
"""

from common import PLAN_MAX_NEW_TOKENS, generate
from runner import expected_function, extract_code

CODER_SYSTEM = (
    "You are an expert Python programmer. "
    "Reply with only the complete Python code in one ```python code block."
)
AGENT_SYSTEM = "You are an expert Python programmer."
PLANNER_SYSTEM = (
    "You are a software planner. You write clear step-by-step plans "
    "for a programmer to follow. You never write code yourself."
)

PLAN_REQUEST = (
    "First, write a short step-by-step plan for how to solve this task. "
    "Do not write any code yet."
)
CODE_REQUEST = (
    "Now write the solution following your plan. "
    "Reply with only the complete Python code in one ```python code block."
)


def task_text(task):
    """The task as every agent sees it: description + MBPP tests."""
    tests = "\n".join(task["test_list"])
    return (
        f"{task['prompt']}\n"
        f"Your code should pass these tests:\n{tests}\n"
        "Use exactly the function name and arguments used in the tests."
    )


def _result(task, code_reply, plan=None):
    """Package what a setup produced: code, plan and all model calls."""
    calls = [code_reply] if plan is None else [plan, code_reply]
    function = expected_function(task["test_list"])
    return {
        "code": extract_code(code_reply["text"], function),
        "plan": None if plan is None else plan["text"],
        "calls": calls,
    }


def setup_a(task):
    """Setup A: single agent. Task in, code out. One model call."""
    messages = [
        {"role": "system", "content": CODER_SYSTEM},
        {"role": "user", "content": task_text(task)},
    ]
    return _result(task, generate(messages))


def setup_b(task):
    """Setup B: one agent. First a plan, then code, same conversation."""
    messages = [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user",
         "content": task_text(task) + "\n\n" + PLAN_REQUEST},
    ]
    plan = generate(messages, max_new_tokens=PLAN_MAX_NEW_TOKENS)

    # Same conversation: the agent sees its own plan, then writes code.
    messages.append({"role": "assistant", "content": plan["text"]})
    messages.append({"role": "user", "content": CODE_REQUEST})
    return _result(task, generate(messages), plan)


def setup_c(task):
    """Setup C: team. Planner writes the plan, a new coder writes code."""
    planner_messages = [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "user",
         "content": task_text(task) + "\n\n" + PLAN_REQUEST},
    ]
    plan = generate(planner_messages, max_new_tokens=PLAN_MAX_NEW_TOKENS)

    # The coder starts a new conversation and only receives the plan text.
    coder_messages = [
        {"role": "system", "content": CODER_SYSTEM},
        {"role": "user", "content": (
            task_text(task)
            + "\n\nHere is a plan from the planner:\n"
            + plan["text"]
            + "\n\nImplement this plan."
        )},
    ]
    return _result(task, generate(coder_messages), plan)


SETUPS = {"A": setup_a, "B": setup_b, "C": setup_c}
