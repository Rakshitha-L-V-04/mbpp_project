"""Code extraction and test running.

run_tests() runs every MBPP assert on its own, in a separate Python
process, and records which tests failed and why.

Returned fields:
    passed             True only if every test passed
    error              one-line explanation ("" if passed)
    n_tests            number of tests
    n_passed           how many passed (2/3 = "almost right")
    fail_reason        None | "wrong_answer" | "runtime_error" | "timeout"
                       | "syntax_error" | "missing_function" | "load_error"
                       | "mixed"
    function           the function the tests call, e.g. "remove_Occ"
    defined_functions  functions the generated code defines
    failed_tests       list of {function, call, test, reason, expected,
                       got, error}; call is the exact call that failed
"""

import ast
import builtins
import json
import os
import re
import subprocess
import sys
import tempfile

FENCE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
FENCE_OPEN = re.compile(r"```(?:python|py)?[ \t]*\n(.*)", re.DOTALL)


def expected_function(test_list):
    """Name of the function the MBPP tests call, e.g. 'remove_Occ'.

    Skips built-ins and helpers such as set(), sorted(), math.isclose().
    """
    skip = set(dir(builtins))
    for test in test_list:
        try:
            tree = ast.parse(test)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id not in skip):
                return node.func.id
    return None


def extract_code(text, function=None):
    """Return the Python code from a model reply.

    If ``function`` is given, prefer the code block that defines it:
    models sometimes add extra blocks (example usage, unrelated helpers)
    that are longer than the solution.
    """
    blocks = FENCE_BLOCK.findall(text)
    if blocks:
        if function:
            pattern = rf"^\s*def\s+{re.escape(function)}\s*\("
            defining = [b for b in blocks
                        if re.search(pattern, b, re.MULTILINE)]
            if defining:
                return max(defining, key=len).strip()
        return max(blocks, key=len).strip()   # usually the solution
    # Opened but never closed (cut off at max tokens): take the rest.
    match = FENCE_OPEN.search(text)
    if match:
        return match.group(1).strip()
    # No code block at all: assume the whole reply is code.
    return text.strip()


# This script runs in a separate Python process, so crashes or infinite
# loops in the generated code can't hurt the experiment. It reads the
# code + tests on stdin and writes its result to a JSON file (path given
# as its first argument), so the model's print() output can never mix
# with the result.
HARNESS = r'''
import ast
import builtins
import contextlib
import io
import json
import signal
import sys
import traceback

RESULT_FILE = sys.argv[1]
PER_TEST_TIMEOUT = __PER_TEST_TIMEOUT__


class TestTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise TestTimeout()


signal.signal(signal.SIGALRM, _alarm)


def short(value, n=300):
    s = repr(value)
    return s if len(s) <= n else s[:n] + "...(truncated)"


def err_str(e):
    return f"{type(e).__name__}: {e}"


def called_function(test):
    """Name of the function a test calls; skips set(), sorted(), ..."""
    skip = set(dir(builtins))
    try:
        tree = ast.parse(test)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id not in skip):
            return node.func.id
    return None


def strip_model_tests(code):
    """Remove the model's own top-level test code (asserts, bare calls
    such as print(f(x)), `if __name__ == "__main__":` blocks), so only
    the MBPP tests decide pass/fail. Keeps imports, functions, classes,
    assignments and docstrings."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code          # loading will report the syntax error

    def is_main_block(n):
        return (isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                and isinstance(n.test.left, ast.Name)
                and n.test.left.id == "__name__")

    def is_docstring(n):
        return (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                and isinstance(n.value.value, str))

    keep = [n for n in tree.body
            if not (isinstance(n, ast.Assert) or is_main_block(n)
                    or (isinstance(n, ast.Expr) and not is_docstring(n)))]
    if len(keep) == len(tree.body):
        return code          # nothing removed: keep the original text
    tree.body = keep
    return ast.unparse(tree)


payload = json.loads(sys.stdin.read())
code, setup, tests = payload["code"], payload["setup"], payload["tests"]
out = {"load_error": None, "tests": [], "defined_functions": [],
       "function": None}
ns = {"__name__": "__main__"}

# Which function should the code provide, and which did it define?
out["function"] = next((f for f in map(called_function, tests) if f), None)
try:
    out["defined_functions"] = [
        n.name for n in ast.parse(code).body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
except SyntaxError:
    pass

code = strip_model_tests(code)

# 1) Load the imports + generated code (hide the model's print output)
try:
    signal.alarm(PER_TEST_TIMEOUT)
    with contextlib.redirect_stdout(io.StringIO()):
        if setup:
            exec(setup, ns)
        exec(code, ns)
    signal.alarm(0)
except TestTimeout:
    out["load_error"] = {
        "type": "timeout",
        "message": f"timeout: code did not finish loading in "
                   f"{PER_TEST_TIMEOUT}s"}
except BaseException as e:
    signal.alarm(0)
    if isinstance(e, SyntaxError):
        line = e.lineno
    else:
        frames = [f for f in traceback.extract_tb(e.__traceback__)
                  if f.filename == "<string>"]
        line = frames[-1].lineno if frames else None
    out["load_error"] = {"type": type(e).__name__, "message": err_str(e),
                         "line": line}

# 1b) Code loaded, but the function the tests call does not exist
if (out["load_error"] is None and out["function"]
        and out["function"] not in ns):
    out["load_error"] = {
        "type": "missing_function",
        "message": (f"function '{out['function']}' is not defined; "
                    f"code defines: "
                    f"{out['defined_functions'] or 'no functions'}"),
        "line": None,
    }

# 2) Run every test on its own
if out["load_error"] is None:
    for t in tests:
        r = {"test": t, "function": called_function(t), "call": None,
             "passed": False, "reason": None, "expected": None,
             "got": None, "error": None}
        try:
            node = ast.parse(t).body[0]
            signal.alarm(PER_TEST_TIMEOUT)
            with contextlib.redirect_stdout(io.StringIO()):
                cmp = node.test if isinstance(node, ast.Assert) else None
                if (isinstance(cmp, ast.Compare) and len(cmp.ops) == 1
                        and isinstance(cmp.ops[0], ast.Eq)):
                    # Usual MBPP form: assert f(x) == y
                    r["call"] = ast.get_source_segment(t, cmp.left)
                    got = eval(compile(ast.Expression(cmp.left),
                                       "<test>", "eval"), ns)
                    exp = eval(compile(ast.Expression(cmp.comparators[0]),
                                       "<test>", "eval"), ns)
                    r["got"], r["expected"] = short(got), short(exp)
                    if got == exp:
                        r["passed"] = True
                    else:
                        r["reason"] = "wrong_answer"
                else:
                    # Other forms: assert math.isclose(...), set(f(x)) ...
                    r["call"] = (ast.get_source_segment(t, cmp)
                                 if cmp is not None else t)
                    exec(t, ns)
                    r["passed"] = True
            signal.alarm(0)
        except TestTimeout:
            r["reason"] = "timeout"
            r["error"] = f"test took longer than {PER_TEST_TIMEOUT}s"
        except AssertionError as e:
            signal.alarm(0)
            r["reason"] = "wrong_answer"
            r["error"] = err_str(e) if str(e) else "AssertionError"
        except BaseException as e:
            signal.alarm(0)
            r["reason"] = "runtime_error"
            r["error"] = err_str(e)
        out["tests"].append(r)

with open(RESULT_FILE, "w") as f:
    json.dump(out, f)
'''

LOAD_ERROR_REASONS = {
    "timeout": "timeout",
    "SyntaxError": "syntax_error",
    "IndentationError": "syntax_error",
    "TabError": "syntax_error",
    "missing_function": "missing_function",
}


def run_tests(code, test_list, test_imports=(), timeout=10):
    """Run each MBPP test separately. ``timeout`` = seconds per test."""
    test_list = list(test_list)
    setup = "\n".join(test_imports or [])
    script = HARNESS.replace("__PER_TEST_TIMEOUT__",
                             str(max(1, int(timeout))))
    payload = json.dumps({"code": code, "setup": setup, "tests": test_list})
    total_timeout = timeout * (len(test_list) + 1) + 5   # safety net

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "harness.py")
        result_path = os.path.join(d, "result.json")
        with open(path, "w") as f:
            f.write(script)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", path, result_path], input=payload,
                capture_output=True, text=True, timeout=total_timeout,
                cwd=d)
        except subprocess.TimeoutExpired:
            return _fail(test_list, "timeout",
                         f"timeout: whole test run took longer than "
                         f"{total_timeout}s")
        # The harness writes result.json as its very last step.
        raw = None
        if os.path.exists(result_path):
            with open(result_path) as f:
                raw = json.load(f)

    if raw is None:   # process died: sys.exit, segfault, out of memory
        detail = proc.stderr.strip()[-500:] or f"exit code {proc.returncode}"
        return _fail(test_list, "runtime_error",
                     "test process crashed: " + detail)

    if raw["load_error"]:
        le = raw["load_error"]
        reason = LOAD_ERROR_REASONS.get(le["type"], "load_error")
        msg = le["message"]
        if le.get("line") and reason != "syntax_error":
            msg += f" (line {le['line']} of generated code)"
        return _fail(test_list, reason, msg, raw)

    keys = ("function", "call", "test", "reason", "expected", "got",
            "error")
    failed = [{k: t[k] for k in keys}
              for t in raw["tests"] if not t["passed"]]
    n = len(test_list)
    names = {"function": raw["function"],
             "defined_functions": raw["defined_functions"]}
    if not failed:
        return {"passed": True, "error": "", "n_tests": n, "n_passed": n,
                "fail_reason": None, **names, "failed_tests": []}

    reasons = {f["reason"] for f in failed}
    first = failed[0]
    if first["reason"] == "wrong_answer" and first["got"] is not None:
        why = f"expected {first['expected']}, got {first['got']}"
    else:
        why = first["error"] or first["reason"]
    return {
        "passed": False,
        "error": (f"{len(failed)}/{n} tests failed. First: "
                  f"{first['call'] or first['test']} -> {why}"),
        "n_tests": n,
        "n_passed": n - len(failed),
        "fail_reason": reasons.pop() if len(reasons) == 1 else "mixed",
        **names,
        "failed_tests": failed,
    }


def explain(record):
    """One readable sentence: why did this task fail? ("" if passed)"""
    if record["passed"]:
        return ""
    reason = record["fail_reason"]
    failed = record.get("failed_tests") or []
    first = failed[0] if failed else {}
    call = first.get("call") or first.get("test", "")
    n = f"{record['n_passed']}/{record['n_tests']} tests passed"

    if reason in ("wrong_answer", "mixed"):
        if first.get("got") is not None:
            return (f"{call} returned {first['got']}, "
                    f"expected {first['expected']} ({n})")
        return f"{call} gave the wrong result ({n})"
    if reason == "runtime_error" and failed:
        return f"{call} crashed with {first['error']} ({n})"
    if reason == "timeout" and failed:
        return f"{call} took too long, probably an infinite loop ({n})"
    if reason == "missing_function":
        return (f"no function named '{record['function']}'; the model "
                f"wrote {record['defined_functions'] or 'no function'}")
    if reason == "syntax_error":
        cut = (" - the reply was cut off at the token limit"
               if record.get("hit_max_tokens") else "")
        return f"code is not valid Python: {record['error']}{cut}"
    if reason == "timeout":
        return "code took too long to even load, probably an infinite loop"
    if reason == "load_error":
        return f"code crashed before any test ran: {record['error']}"
    return record["error"]


def _fail(test_list, reason, msg, raw=None):
    raw = raw or {}
    return {"passed": False, "error": msg, "n_tests": len(test_list),
            "n_passed": 0, "fail_reason": reason,
            "function": raw.get("function"),
            "defined_functions": raw.get("defined_functions", []),
            "failed_tests": []}
