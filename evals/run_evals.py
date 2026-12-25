import json
import os
import re
import time

from pathlib import Path

from app.llm_service import generate_response


# Evaluation dataset location

TEST_CASES_FILE = (
    Path(__file__).resolve().parent / "test_cases.json"
)


# Validate LLM response

def evaluate_response(response, case):

    if not isinstance(response, str):
        return False

    check = case["check"]

    expected = case["expected"]

    # Keyword validation

    if check == "keyword":

        pattern = r"\b" + re.escape(str(expected)) + r"\b"

        return bool(
            re.search(
                pattern,
                response,
                re.IGNORECASE
            )
        )

    # Exact output validation

    elif check == "exact":

        return (
            response.strip().casefold()
            == str(expected).strip().casefold()
        )

    # JSON output validation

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


# Execute evaluations

def run_evals():

    # Verify dataset exists

    if not TEST_CASES_FILE.exists():

        raise FileNotFoundError(
            f"Evaluation file not found: {TEST_CASES_FILE}"
        )

    # Load evaluation dataset

    with TEST_CASES_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        test_cases = json.load(file)

    if not isinstance(test_cases, list) or not test_cases:

        raise ValueError(
            "Evaluation dataset must contain at least one test case."
        )

    # Evaluation configuration

    threshold = float(
        os.getenv("EVAL_THRESHOLD", "0.8")
    )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Evaluation threshold must be between 0 and 1."
        )

    model = os.getenv(
        "MODEL_NAME",
        "qwen3:1.7b"
    )

    passed = 0

    request_errors = 0

    latencies = []

    failed_cases = []

    # Display configuration

    print("\n" + "=" * 60)

    print("LLM APPLICATION EVALUATION")

    print("=" * 60)

    print(f"Model: {model}")

    print(f"Total Test Cases: {len(test_cases)}")

    print(f"Required Score: {threshold:.2%}")

    print("=" * 60)

    # Execute each test case

    for case in test_cases:

        start_time = time.perf_counter()

        try:

            # Generate response with optional structured output

            response = generate_response(
                prompt=case["input"],
                output_format=case.get("output_format")
            )

            # Validate the actual response

            success = evaluate_response(
                response,
                case
            )

        except Exception as error:

            response = (
                f"ERROR: {type(error).__name__}: {error}"
            )

            success = False

            request_errors += 1

        # Calculate latency

        latency = time.perf_counter() - start_time

        latencies.append(latency)

        # Update results

        if success:

            passed += 1

            status = "PASS"

        else:

            status = "FAIL"

            failed_cases.append(case["id"])

        # Display individual test results

        print(f"\nTest ID: {case['id']}")

        print(f"Input: {case['input']}")

        print(f"Check Type: {case['check']}")

        print(f"Expected: {case['expected']}")

        print(f"Actual: {response}")

        print(f"Latency: {latency:.2f} seconds")

        print(f"Result: {status}")

        print("-" * 60)

    # Calculate evaluation metrics

    total = len(test_cases)

    failed = total - passed

    score = passed / total

    average_latency = (
        sum(latencies) / len(latencies)
        if latencies else 0
    )

    total_latency = sum(latencies)

    # Evaluation summary

    print("\n" + "=" * 60)

    print("EVALUATION SUMMARY")

    print("=" * 60)

    print(f"Model: {model}")

    print(f"Total Tests: {total}")

    print(f"Passed: {passed}")

    print(f"Failed: {failed}")

    print(f"Request Errors: {request_errors}")

    print(f"Eval Score: {score:.2%}")

    print(f"Required Score: {threshold:.2%}")

    print(
        f"Average Latency: {average_latency:.2f} seconds"
    )

    print(
        f"Total Latency: {total_latency:.2f} seconds"
    )

    if failed_cases:

        print(
            f"Failed Test Cases: {', '.join(failed_cases)}"
        )

    print("=" * 60)

    # CI/CD quality gate: Execution errors

    if request_errors > 0:

        print("QUALITY GATE: FAILED")

        raise SystemExit(
            "LLM quality gate failed: execution error."
        )

    # CI/CD quality gate: Evaluation threshold

    if score < threshold:

        print("QUALITY GATE: FAILED")

        raise SystemExit(
            "LLM quality gate failed: score below threshold."
        )

    # Successful evaluation

    print("QUALITY GATE: PASSED")

    print("LLM application is eligible for Docker build.")

    return score


# Application entry point

if __name__ == "__main__":

    run_evals()