import json
import os

import httpx

API_URL = f"{os.getenv('API_BASE_URL', 'http://127.0.0.1:7000').rstrip('/')}/api/agent/analyze/stream"

EXPECTED_NODES = [
    "prepare_context",
    "check_rules",
    "retrieve_evidence",
    "retrieve_cases",
    "generate_analysis",
    "parse_analysis",
]


def parse_sse_events(response: httpx.Response) -> list[dict]:
    events: list[dict] = []

    for line in response.iter_lines():
        if not line.startswith("data: "):
            continue

        payload = line.removeprefix("data: ")
        events.append(json.loads(payload))

    return events


def main() -> None:
    with httpx.stream(
        "POST",
        API_URL,
        json={
            "alarm_id": "alarm_001",
            "question": "这个漏水告警是否可能误报？",
        },
        timeout=120,
    ) as response:
        response.raise_for_status()
        events = parse_sse_events(response)

    step_events = [event for event in events if event.get("event") == "step"]
    final_events = [event for event in events if event.get("event") == "final"]
    error_events = [event for event in events if event.get("event") == "error"]

    nodes = [event.get("node") for event in step_events if event.get("node")]
    missing_nodes = [node for node in EXPECTED_NODES if node not in nodes]

    elapsed_values = [
        event.get("elapsed_ms")
        for event in step_events + final_events + error_events
        if event.get("elapsed_ms") is not None
    ]

    print("Observed nodes:")
    for node in nodes:
        print(f"- {node}")

    print()
    print(f"Missing nodes: {missing_nodes}")
    print(f"Final events: {len(final_events)}")
    print(f"Error events: {len(error_events)}")
    print(f"Elapsed values: {elapsed_values}")

    if missing_nodes:
        raise SystemExit("FAIL: missing expected LangGraph nodes")

    if not final_events:
        raise SystemExit("FAIL: missing final event")

    if error_events:
        raise SystemExit("FAIL: stream returned error event")

    final_data = final_events[-1].get("data", {})
    if not final_data.get("risk_level"):
        raise SystemExit("FAIL: final data missing risk_level")

    if not final_data.get("summary"):
        raise SystemExit("FAIL: final data missing summary")

    if not elapsed_values:
        raise SystemExit("FAIL: no elapsed_ms values found")

    print()
    print("PASS stream eval")


if __name__ == "__main__":
    main()
