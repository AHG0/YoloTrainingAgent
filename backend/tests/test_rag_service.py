from __future__ import annotations

from backend.app.services.rag_service import RagService


def test_rag_service_defers_vector_store_build_until_retrieval(monkeypatch) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(RagService, "_load_vector_store", lambda self: calls.append(True) or None)

    service = RagService()

    assert calls == []
    assert service.retrieve("water leak") == []
    assert calls == [True]
    # A failed optional dependency is rate-limited instead of being retried on
    # every graph node or request.
    assert service.retrieve("water leak again") == []
    assert calls == [True]
