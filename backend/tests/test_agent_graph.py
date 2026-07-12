from backend.app.services.agent_graph import parse_analysis


def test_parse_analysis_falls_back_when_llm_returns_invalid_json() -> None:
    state = {
        "summary": "not json",
    }

    result = parse_analysis(state)

    assert result["structured_analysis"]["risk_level"] == "unknown"
    assert result["structured_analysis"]["next_actions"] == ["人工查看告警图片、规则命中结果和知识库依据"]
