import json
import os
import re
import time

from pathlib import Path

from app.llm_service import generate_response


TEST_CASES_FILE = (
    Path(__file__).resolve().parent / "test_cases.json"
)


def evaluate_response(response, case):

    check = case["check"]

    expected = case["expected"]

    if check == "keyword":

        pattern = (
            r"\b" + re.escape(expected) + r"\b"
        )

        return bool(
            re.search(
                pattern,
                response,
                re.IGNORECASE
            )
        )

    elif check == "exact":

        return (
            response.strip().casefold()
            == str(expected).strip().casefold()
        )

    elif check == "json":

        try:
            actual = json.loads(response)

            return actual == expected

        except json.JSONDecodeError:
            return False

    else:
        raise ValueError(
            f"Unsupported evaluation check: {check}"
        )


def run_evals():

    with TEST_CASES_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        test_cases = json.load(file)

    if not test_cases:
        raise ValueError("Evaluation dataset is empty.")

    threshold = float(
        os.getenv("EVAL_THRESHOLD", "0.8")
    )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Evaluation threshold must be between 0 and 1."
        )

    passed = 0
    request_errors = 0

    print("\nStarting LLM Evaluations")
    print("=" * 60)

    for case in test_cases:

        start_time = time.perf_counter()

        try:

            response = generate_response(
                case["input"]
            )

            success = evaluate_response(
                response,
                case
            )

        except Exception as error:

            response = f"ERROR: {error}"

            success = False
            request_errors += 1

        latency = time.perf_counter() - start_time

        if success:
            passed += 1

        print(f"\nTest ID: {case['id']}")

        print(f"Input: {case['input']}")

        print(f"Expected: {case['expected']}")

        print(f"Actual: {response}")

        print(f"Latency: {latency:.2f} seconds")

        print(
            f"Result: {'PASS' if success else 'FAIL'}"
        )

    total = len(test_cases)

    score = passed / total

    print("\n" + "=" * 60)

    print(f"Total Tests: {total}")

    print(f"Passed: {passed}")

    print(f"Failed: {total - passed}")

    print(f"Request Errors: {request_errors}")

    print(f"Eval Score: {score:.2%}")

    print(f"Required Score: {threshold:.2%}")

    if request_errors > 0:

        raise SystemExit(
            "LLM quality gate failed: execution error."
        )

    if score < threshold:

        raise SystemExit(
            "LLM quality gate failed: score below threshold."
        )

    print("LLM quality gate passed.")

    return score


if __name__ == "__main__":
    run_evals()