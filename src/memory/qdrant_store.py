"""
Qdrant vector store — shared memory layer for all agents.

Stores and retrieves:
  • Resume embeddings (for semantic matching)
  • Job description embeddings (for compatibility scoring)
  • Interview question banks (RAG)
  • User profile history
"""

from __future__ import annotations

from typing import Any

from src.config import get_settings


class QdrantMemory:
    """Wrapper around Qdrant for multi-agent shared memory.

    Uses sentence-transformers for free local embeddings (no API cost).
    """

    def __init__(self, collection_name: str | None = None):
        cfg = get_settings()
        self.collection_name = collection_name or cfg.qdrant_collection
        self.qdrant_url = cfg.qdrant_url
        self.qdrant_api_key = cfg.qdrant_api_key or None
        self.embedding_model_name = cfg.embedding_model
        self._client = None
        self._embedder = None

    @property
    def client(self):
        """Lazy-init Qdrant client."""
        if self._client is None:
            from qdrant_client import QdrantClient

            if self.qdrant_api_key:
                self._client = QdrantClient(
                    url=self.qdrant_url,
                    api_key=self.qdrant_api_key,
                    timeout=5.0,
                )
            else:
                self._client = QdrantClient(url=self.qdrant_url, timeout=5.0)
        return self._client

    @property
    def embedder(self):
        """Lazy-init sentence-transformers embedder (runs locally, free)."""
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def ensure_collection(self, vector_size: int = 384):
        """Create the collection if it doesn't exist.

        Default vector_size=384 matches all-MiniLM-L6-v2.
        """
        from qdrant_client.models import Distance, VectorParams

        collections = [c.name for c in self.client.get_collections().collections]

        if self.collection_name not in collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ),
            )
            return True
        return False

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        embeddings = self.embedder.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def upsert_documents(
        self,
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
        namespace: str = "default",
    ) -> int:
        """Store documents with their embeddings in Qdrant.

        Args:
            documents: List of text strings to embed and store.
            metadatas: Optional metadata dicts for each document.
            ids: Optional string IDs. Auto-generated if not provided.
            namespace: Logical grouping (stored as payload field).

        Returns:
            Number of documents upserted.
        """
        import uuid

        from qdrant_client.models import PointStruct

        self.ensure_collection()

        vectors = self.embed(documents)

        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]
        if metadatas is None:
            metadatas = [{} for _ in documents]

        points = []
        for doc_id, vector, text, meta in zip(ids, vectors, documents, metadatas):
            payload = {
                "text": text,
                "namespace": namespace,
                **meta,
            }
            points.append(PointStruct(
                id=doc_id,
                vector=vector,
                payload=payload,
            ))

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

        return len(points)

    def search(
        self,
        query: str,
        namespace: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Semantic search over stored documents.

        Args:
            query: Search query text.
            namespace: Optional filter by namespace.
            top_k: Number of results to return.

        Returns:
            List of dicts with keys: id, text, score, metadata.
        """
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        self.ensure_collection()

        query_vector = self.embed([query])[0]

        search_filter = None
        if namespace:
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key="namespace",
                        match=MatchValue(value=namespace),
                    )
                ]
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=search_filter,
            limit=top_k,
        ).points

        return [
            {
                "id": str(hit.id),
                "text": hit.payload.get("text", ""),
                "score": hit.score,
                "metadata": {
                    k: v for k, v in hit.payload.items()
                    if k not in ("text", "namespace")
                },
            }
            for hit in results
        ]

    def delete_namespace(self, namespace: str) -> bool:
        """Delete all documents in a namespace."""
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="namespace",
                        match=MatchValue(value=namespace),
                    )
                ]
            ),
        )
        return True


# ── Module-level convenience ────────────────────────────────────

_default_memory: QdrantMemory | None = None


def get_memory() -> QdrantMemory:
    """Get the default QdrantMemory instance (singleton)."""
    global _default_memory
    if _default_memory is None:
        _default_memory = QdrantMemory()
    return _default_memory
