"""Sanity checks for runner.py (no GPU needed).

    python test_runner.py

Every line should end in the result named in brackets.
"""

from datasets import load_dataset

from runner import expected_function, extract_code, run_tests


def main():
    ds = load_dataset("google-research-datasets/mbpp", "sanitized",
                      split="test")
    task = ds[0]

    print("Check 1: reference solutions (all should be PASS)")
    for t in ds.select(range(5)):
        r = run_tests(t["code"], t["test_list"], t["test_imports"])
        print("  task", t["task_id"], "PASS" if r["passed"] else "FAIL",
              r["error"][-100:])

    r = run_tests("def remove_Occ(s, ch):\n    return s", task["test_list"])
    print("Check 2: wrong code (should be FAIL, wrong_answer):",
          "PASS" if r["passed"] else "FAIL", r["fail_reason"],
          f"{r['n_passed']}/{r['n_tests']}")
    for f in r["failed_tests"]:
        print("    ", f["test"], "-> expected", f["expected"],
              "got", f["got"])

    r = run_tests("while True:\n    pass", task["test_list"], timeout=3)
    print("Check 3: infinite loop (should be timeout):",
          r["fail_reason"], "|", r["error"])

    r = run_tests("def remove_Occ(s, ch):\n    return s[100]",
                  task["test_list"])
    print("Check 4: crash (should be runtime_error):",
          r["fail_reason"], "|", r["error"])

    r = run_tests("def remove_Occ(s, ch):\n    return (s +",
                  task["test_list"])
    print("Check 5: cut-off code (should be syntax_error):",
          r["fail_reason"], "|", r["error"])

    r = run_tests("def remove_occ(s, ch):\n    return s", task["test_list"])
    print("Check 5b: wrong function name (should be missing_function):",
          r["fail_reason"], "|", r["error"])

    reply = ("```python\ndef add(a, b):\n    return a + b\n```\n"
             "This function adds two numbers.")
    print("Check 6: extracted code:")
    print(extract_code(reply))

    reply = "Here you go:\n```python\ndef add(a, b):\n    return a + b"
    print("Check 7: extracted code from unclosed block:")
    print(extract_code(reply))

    # Several blocks, the longest is NOT the solution (seen with Llama)
    reply = (
        "```python\ndef add_numbers(a, b):\n    return a + b\n```\n"
        "Example:\n```python\nresult = add_numbers(5, 10)\n"
        "print(result)\n```\n"
        "Another:\n```python\ndef greet_name(name, num):\n"
        "    \"\"\"Prints a long greeting.\"\"\"\n"
        "    print(f\"Hello, {name}! You are {num} years old.\")\n\n"
        "greet_name(\"John\", 30)\n```"
    )
    fn = expected_function(["assert add_numbers(1, 2) == 3"])
    print("Check 8: expected function:", fn,
          "| extracted (should be add_numbers):")
    print(extract_code(reply, fn))

    # The model's own assert / print lines must be ignored
    code = ("def remove_Occ(s, ch):\n    return s\n\n"
            "print(remove_Occ('a', 'b'))\n"
            "assert remove_Occ('x', 'y') == 'WRONG'")
    r = run_tests(code, task["test_list"])
    print("Check 9: model's own asserts ignored "
          "(should be wrong_answer, not load_error):", r["fail_reason"])


if __name__ == "__main__":
    main()
