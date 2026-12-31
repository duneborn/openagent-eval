"""Qdrant retriever adapter for OpenAgent Eval.

Connects to a Qdrant vector store (gRPC/REST URL or Qdrant Cloud) and performs
similarity search. Documents/queries are embedded
locally with the configured
:class:`~openagent_eval.providers.embedders.base.Embedder`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers._api_keys import clean_api_key
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document
from openagent_eval.providers.retrievers._scoring import normalize_distance

if TYPE_CHECKING:
    from openagent_eval.providers.embedders.base import Embedder

logger = logging.getLogger(__name__)

# Euclid and Manhattan return unbounded distances. Cosine and Dot already
# return higher-is-better similarities.
_SCORE_SPACES = {
    "cosine": "similarity",
    "dot": "similarity",
    "euclid": "l2",
    "manhattan": "l2",
}


def _normalize_metric_name(raw: Any) -> str | None:
    """Return a canonical lowercase Qdrant metric name, or None if unrecognized."""
    if raw is None:
        return None
    value = getattr(raw, "value", raw)
    if not isinstance(value, str):
        return None
    name = value.lower()
    return name if name in _SCORE_SPACES else None


def _is_access_denied(exc: Exception) -> bool:
    """Return True if *exc* indicates 401/403 access denial on metadata read."""
    status = getattr(exc, "status_code", None)
    if status in (401, 403):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "401",
            "403",
            "unauthorized",
            "forbidden",
            "permission_denied",
            "permission denied",
            "unauthenticated",
        )
    )


def _is_not_found(exc: Exception) -> bool:
    """Return True if *exc* indicates a missing collection (404)."""
    status = getattr(exc, "status_code", None)
    if status == 404:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("404", "not found", "doesn't exist", "does not exist")
    )


class QdrantRetriever(Retriever):
    """Qdrant-backed dense vector retriever."""

    name: str = "qdrant"
    description: str = "Qdrant vector database retriever"

    #: Setting keys accepted via ``retriever.settings``. Used by the provider
    #: factory to catch typos/unknown keys early. Note the constructor swallows
    #: unknown kwargs via ``**_``, so without this a typo would pass silently.
    SETTINGS_KEYS: frozenset[str] = frozenset(
        {
            "collection_name",
            "embedder",
            "url",
            "api_key",
            "prefer_grpc",
            "distance",
            "timeout",
        }
    )

    def __init__(
        self,
        collection_name: str,
        embedder: Embedder | None = None,
        url: str | None = None,
        api_key: str | None = None,
        prefer_grpc: bool = False,
        distance: str | None = None,
        timeout: int = 5,
        **_: Any,
    ) -> None:
        """Initialize the Qdrant retriever.

        Args:
            collection_name: Qdrant collection to query.
            embedder: Required embedder for query/document vectors.
            url: Qdrant URL (omit to connect to ``http://localhost:6333``).
            api_key: API key for Qdrant Cloud.
            prefer_grpc: Use gRPC transport.
            distance: Optional metric of the existing collection,
                case-insensitive. When omitted or None, the retriever detects
                the collection's metric on first query and falls back to Cosine
                only if access to collection metadata is denied (401/403).
            timeout: Qdrant client request timeout in seconds. Defaults to 5.

        Raises:
            ProviderError: If the distance metric or timeout is invalid.
        """
        if embedder is None:
            raise ProviderConnectionError(
                message="QdrantRetriever requires an embedder (set retriever.embedder)",
                provider_name=self.name,
            )
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise ProviderError(
                message="Qdrant timeout must be a positive integer number of seconds",
                provider_name=self.name,
            )

        api_key = clean_api_key(api_key, self.name)
        self._collection = collection_name
        self._embedder = embedder
        self._configured_distance: str | None = None
        if distance is not None:
            metric = str(distance).lower()
            if metric not in _SCORE_SPACES:
                raise ProviderError(
                    message=(
                        f"Unknown Qdrant distance {distance!r}. "
                        "Choose Cosine, Dot, Euclid or Manhattan."
                    ),
                    provider_name=self.name,
                )
            self._configured_distance = metric
            self._score_space = _SCORE_SPACES[metric]
        else:
            self._score_space = _SCORE_SPACES["cosine"]
        self._metric_resolved = False
        self._metric_error: ProviderError | None = None

        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:  # pragma: no cover - depends on installed dep
            raise ImportError(
                "qdrant-client is required for the qdrant retriever. "
                "Install it with: pip install openagent-eval[qdrant]"
            ) from exc

        try:
            self._client = QdrantClient(
                url=url,
                api_key=api_key,
                prefer_grpc=prefer_grpc,
                timeout=timeout,
            )
        except Exception as exc:
            raise ProviderConnectionError(
                message=f"Failed to connect to Qdrant: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

    async def _resolve_score_space(self) -> str:
        """Detect and validate the collection distance metric once per retriever."""
        metric_error = getattr(self, "_metric_error", None)
        if metric_error is not None:
            raise metric_error
        if getattr(self, "_metric_resolved", True):
            return self._score_space

        try:
            info = await asyncio.to_thread(
                self._client.get_collection, collection_name=self._collection
            )
        except Exception as exc:
            if _is_access_denied(exc):
                logger.warning(
                    "Access denied reading Qdrant collection metadata for %r (%s); "
                    "falling back to %s score normalization.",
                    self._collection,
                    exc,
                    self._configured_distance or "cosine",
                )
                self._metric_resolved = True
                return self._score_space
            if _is_not_found(exc):
                # Let query_points report the missing collection as ProviderExecutionError
                # without permanently caching a fallback metric.
                return self._score_space
            raise ProviderConnectionError(
                message=f"Failed to read Qdrant collection metadata for {self._collection!r}: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

        config = getattr(info, "config", None)
        params = getattr(config, "params", None)
        vectors = getattr(params, "vectors", None)

        if isinstance(vectors, dict):
            err = ProviderError(
                message=(
                    f"Qdrant collection {self._collection!r} uses named vectors, "
                    "which QdrantRetriever does not currently support."
                ),
                provider_name=self.name,
            )
            self._metric_error = err
            raise err

        collection_metric = _normalize_metric_name(getattr(vectors, "distance", None))
        if collection_metric is None:
            self._metric_resolved = True
            return self._score_space

        if (
            self._configured_distance is not None
            and self._configured_distance != collection_metric
        ):
            err = ProviderError(
                message=(
                    f"Qdrant collection {self._collection!r} uses distance "
                    f"{collection_metric!r}, which does not match configured "
                    f"distance {self._configured_distance!r}."
                ),
                provider_name=self.name,
            )
            self._metric_error = err
            raise err

        self._score_space = _SCORE_SPACES[collection_metric]
        self._metric_resolved = True
        return self._score_space

    async def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        ground_truth_contexts: list[str] | None = None,
    ) -> list[Document]:
        """Embed the query and search the Qdrant collection."""
        self.validate_inputs(query=query, k=k)
        score_space = await self._resolve_score_space()
        try:
            vector = await self._embedder.embed_query(query)
            # ``search`` was removed from qdrant-client; ``query_points``
            # replaces it and returns the hits under ``.points``.
            response = await asyncio.to_thread(
                self._client.query_points,
                collection_name=self._collection,
                query=vector,
                limit=k,
                with_payload=True,
            )
            hits = response.points
        except Exception as exc:
            raise ProviderExecutionError(
                message=f"Qdrant search failed: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

        documents: list[Document] = []
        for hit in hits:
            payload = hit.payload or {}
            documents.append(
                Document(
                    content=str(payload.get("content", "")),
                    metadata={k: v for k, v in payload.items() if k != "content"},
                    score=normalize_distance(float(hit.score), space=score_space),
                    id=str(hit.id),
                )
            )
        return documents
