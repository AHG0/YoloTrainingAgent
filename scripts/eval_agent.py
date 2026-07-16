import json
import os
import time
from pathlib import Path

import httpx

API_URL = f"{os.getenv('API_BASE_URL', 'http://127.0.0.1:7000').rstrip('/')}/api/agent/analyze"
CASES_PATH = Path("data/eval_cases.json")


def contains_any(text: str, keywords: list[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def contains_all_joined(items: list[str], keywords: list[str]) -> bool:
    text = "\n".join(items)
    return all(keyword in text for keyword in keywords)


def evaluate_case(client: httpx.Client, case: dict) -> dict:
    start = time.perf_counter()

    response = client.post(
        API_URL,
        json={
            "alarm_id": case["alarm_id"],
            "question": case["question"],
        },
        timeout=120,
    )

    latency = time.perf_counter() - start

    if response.status_code != 200:
        return {
            "case_id": case["case_id"],
            "passed": False,
            "latency": latency,
            "reason": f"HTTP {response.status_code}: {response.text}",
        }

    payload = response.json()

    evidence_text = "\n".join(
        item.get("snippet", "") for item in payload.get("evidence", [])
    )
    next_actions = payload.get("next_actions", [])

    checks = {
        "risk_level": payload.get("risk_level") in case["expected_risk_levels"],
        "evidence_keywords": contains_any(
            evidence_text,
            case["required_evidence_keywords"],
        ),
        "summary_keywords": contains_any(
            payload.get("summary", ""),
            case["required_summary_keywords"],
        ),
        "action_keywords": contains_all_joined(
            next_actions,
            case["required_action_keywords"],
        ),
    }

    return {
        "case_id": case["case_id"],
        "passed": all(checks.values()),
        "latency": latency,
        "checks": checks,
        "risk_level": payload.get("risk_level"),
        "summary": payload.get("summary"),
    }


def main() -> None:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    results = []

    with httpx.Client() as client:
        for case in cases:
            result = evaluate_case(client, case)
            results.append(result)
            status = "PASS" if result["passed"] else "FAIL"
            print(f"{status} {result['case_id']} ({result['latency']:.2f}s)")

    passed = sum(1 for item in results if item["passed"])
    avg_latency = sum(item["latency"] for item in results) / len(results)

    print()
    print(f"Passed: {passed}/{len(results)}")
    print(f"Pass rate: {passed / len(results):.2%}")
    print(f"Average latency: {avg_latency:.2f}s")

    failed = [item for item in results if not item["passed"]]
    if failed:
        print()
        print("Failed cases:")
        for item in failed:
            print(json.dumps(item, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
