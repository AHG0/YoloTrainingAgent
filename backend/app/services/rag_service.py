import logging
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.core.config import settings
from backend.app.models.alarm import Evidence

logger = logging.getLogger(__name__)


class RagService:
    def __init__(self) -> None:
        self.knowledge_base_path = Path(settings.knowledge_base_path)
        self.embeddings = OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
        )
        self.vector_store = self._load_vector_store()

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
            return FAISS.from_documents(chunks, self.embeddings)
        except Exception as e:
            logger.error(f"Failed to build vector store: {e}")
            return None

    def retrieve(self, query: str, top_k: int = 3) -> list[Evidence]:
        if self.vector_store is None:
            return []

        try:
            docs = self.vector_store.similarity_search(query, k=top_k)
        except Exception as e:
            logger.error(f"Failed to retrieve documents: {e}")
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
