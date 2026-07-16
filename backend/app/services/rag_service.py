import logging
from pathlib import Path
from threading import Lock
from time import monotonic

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.models.alarm import Evidence

logger = logging.getLogger(__name__)


class RagService:
    def __init__(self) -> None:
        self.knowledge_base_path = Path(settings.knowledge_base_path).expanduser()
        if not self.knowledge_base_path.is_absolute():
            self.knowledge_base_path = (PROJECT_ROOT / self.knowledge_base_path).resolve()
        # Embedding generation is an optional runtime capability, not an API
        # boot dependency.  Building the index here made every Uvicorn/Celery
        # import wait for Ollama and emitted a misleading startup error when
        # the model service was offline.
        self.embeddings: OllamaEmbeddings | None = None
        self.vector_store: FAISS | None = None
        self._build_lock = Lock()
        self._last_build_attempt: float | None = None
        self._build_retry_seconds = 60.0

    def _load_markdown_document(self) -> list[Document]:
        if not self.knowledge_base_path.exists():
            return []

        document: list[Document] = []

        for path in self.knowledge_base_path.glob("**/*.md"):
            if path.name.lower() == "readme.md":
                continue

            content = path.read_text(encoding="utf-8").strip()
            if not content:
                continue

            document.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": str(path),
                        "title": path.stem,
                    }
                )
            )

        return document

    def _load_vector_store(self) -> FAISS | None:
        document = self._load_markdown_document()
        if not document:
            return None

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )

        chunks = splitter.split_documents(document)
        if not chunks:
            return None

        try:
            if self.embeddings is None:
                self.embeddings = OllamaEmbeddings(
                    model=settings.embedding_model,
                    base_url=settings.ollama_base_url,
                )
            return FAISS.from_documents(chunks, self.embeddings)
        except Exception as exc:
            logger.warning("Knowledge retrieval is temporarily unavailable: %s", exc)
            return None

    def _ensure_vector_store(self) -> None:
        if self.vector_store is not None:
            return
        now = monotonic()
        if (
            self._last_build_attempt is not None
            and now - self._last_build_attempt < self._build_retry_seconds
        ):
            return
        with self._build_lock:
            now = monotonic()
            if self.vector_store is not None:
                return
            if (
                self._last_build_attempt is not None
                and now - self._last_build_attempt < self._build_retry_seconds
            ):
                return
            self._last_build_attempt = now
            self.vector_store = self._load_vector_store()

    def retrieve(self, query: str, top_k: int = 3) -> list[Evidence]:
        self._ensure_vector_store()
        if self.vector_store is None:
            return []

        try:
            docs = self.vector_store.similarity_search(query, k=top_k)
        except Exception as exc:
            logger.warning("Failed to retrieve knowledge documents: %s", exc)
            return []

        evidence: list[Evidence] = []

        for doc in docs:
            evidence.append(
                Evidence(
                    title=str(doc.metadata.get("title", "知识库片段")),
                    source=str(doc.metadata.get("source", "未知来源")),
                    snippet=doc.page_content[:500],
                )
            )

        return evidence

rag_service = RagService()
