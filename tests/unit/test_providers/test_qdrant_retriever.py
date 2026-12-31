"""Exercise Qdrant retrieval and metric-specific score normalization."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

qdrant_client = pytest.importorskip("qdrant_client")
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: E402

from openagent_eval.exceptions.provider import (  # noqa: E402
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers.embedders.mock import MockEmbedder  # noqa: E402
from openagent_eval.providers.retrievers.qdrant import QdrantRetriever  # noqa: E402


@pytest.fixture(
    params=[Distance.COSINE, Distance.DOT, Distance.EUCLID, Distance.MANHATTAN]
)
def retriever(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> QdrantRetriever:
    distance: Distance = request.param
    embedder = MockEmbedder(dimension=8)
    client = qdrant_client.QdrantClient(location=":memory:")
    client.create_collection(
        collection_name="docs",
        vectors_config=VectorParams(size=8, distance=distance),
    )
    texts = ["Paris is the capital of France.", "The Nile is a river."]
    vectors = asyncio.run(embedder.embed(texts))
    client.upsert(
        collection_name="docs",
        points=[
            PointStruct(id=i, vector=vector, payload={"content": text, "source": i})
            for i, (text, vector) in enumerate(zip(texts, vectors, strict=True))
        ],
    )
    monkeypatch.setattr(qdrant_client, "QdrantClient", lambda **kwargs: client)
    return QdrantRetriever(
        collection_name="docs", embedder=embedder, distance=distance.value
    )


def test_retrieve_returns_documents_with_payload(retriever: QdrantRetriever) -> None:
    docs = asyncio.run(retriever.retrieve("Paris is the capital of France.", k=2))
    assert len(docs) == 2
    assert docs[0].content == "Paris is the capital of France."
    assert docs[0].metadata == {"source": 0}
    assert docs[0].id == "0"
    assert docs[0].score == pytest.approx(1.0)
    assert docs[0].score > docs[1].score
    assert all(0.0 <= doc.score <= 1.0 for doc in docs)


@pytest.mark.parametrize("distance", ["Euclidean", "L2", ""])
def test_unknown_distance_fails_before_connecting(distance: str) -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        with pytest.raises(ProviderError, match="Qdrant distance") as exc:
            QdrantRetriever("docs", embedder=MockEmbedder(), distance=distance)
        assert exc.value.provider_name == "qdrant"
        client.assert_not_called()


def test_null_distance_uses_cosine_similarity() -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        client.return_value.query_points.return_value.points = [
            qdrant_client.models.ScoredPoint(id=1, version=1, score=0.75)
        ]
        adapter = QdrantRetriever("docs", embedder=MockEmbedder(), distance=None)
        docs = asyncio.run(adapter.retrieve("runbook", k=1))

    assert docs[0].score == 0.75


@pytest.mark.parametrize("distance", ["Euclid", "Manhattan", "eUcLiD"])
def test_distances_above_one_remain_distinct(distance: str) -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        client.return_value.query_points.return_value.points = [
            qdrant_client.models.ScoredPoint(id=i, version=1, score=score)
            for i, score in enumerate([1.1, 7.0])
        ]
        adapter = QdrantRetriever(
            collection_name="docs", embedder=MockEmbedder(), distance=distance
        )
        docs = asyncio.run(adapter.retrieve("runbook", k=2))

    assert [doc.score for doc in docs] == pytest.approx([1 / 2.1, 1 / 8])


def test_retrieve_honours_k(retriever: QdrantRetriever) -> None:
    assert len(asyncio.run(retriever.retrieve("rivers", k=1))) == 1


def test_missing_collection_raises_provider_error(retriever: QdrantRetriever) -> None:
    retriever._collection = "absent"
    with pytest.raises(ProviderExecutionError, match="Qdrant search failed"):
        asyncio.run(retriever.retrieve("anything", k=1))


def test_timeout_is_forwarded_to_qdrant_client() -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        QdrantRetriever("docs", embedder=MockEmbedder(), timeout=30)
    assert client.call_args.kwargs["timeout"] == 30


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_invalid_timeout_fails_before_connecting(timeout: float) -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        with pytest.raises(ProviderError, match="Qdrant timeout"):
            QdrantRetriever("docs", embedder=MockEmbedder(), timeout=timeout)
        client.assert_not_called()


def test_factory_passes_timeout_setting() -> None:
    from openagent_eval.config.models import EmbedderConfig, RetrieverConfig
    from openagent_eval.providers.factory import get_retriever

    with patch.object(qdrant_client, "QdrantClient") as client:
        client.return_value.query_points.return_value.points = []
        retriever = get_retriever(
            RetrieverConfig(
                provider="qdrant",
                settings={"collection_name": "docs", "timeout": 30},
                embedder=EmbedderConfig(provider="mock"),
            )
        )
    assert isinstance(retriever, QdrantRetriever)
    assert client.call_args.kwargs["timeout"] == 30


@pytest.mark.parametrize("distance", [Distance.EUCLID, Distance.MANHATTAN])
def test_omitted_distance_detects_collection_metric(
    distance: Distance, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedder = MockEmbedder(dimension=8)
    client = qdrant_client.QdrantClient(location=":memory:")
    client.create_collection(
        collection_name="docs",
        vectors_config=VectorParams(size=8, distance=distance),
    )
    texts = ["Paris is the capital of France.", "The Nile is a river."]
    vectors = asyncio.run(embedder.embed(texts))
    client.upsert(
        collection_name="docs",
        points=[
            PointStruct(id=i, vector=vector, payload={"content": text})
            for i, (text, vector) in enumerate(zip(texts, vectors, strict=True))
        ],
    )
    monkeypatch.setattr(qdrant_client, "QdrantClient", lambda **kwargs: client)

    adapter = QdrantRetriever(collection_name="docs", embedder=embedder)
    docs = asyncio.run(adapter.retrieve("Paris is the capital of France.", k=2))
    assert docs[0].content == "Paris is the capital of France."
    assert docs[0].score == pytest.approx(1.0)
    assert docs[0].score > docs[1].score


def test_mismatched_distance_raises_provider_error_repeatedly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = MockEmbedder(dimension=8)
    client = qdrant_client.QdrantClient(location=":memory:")
    client.create_collection(
        collection_name="docs",
        vectors_config=VectorParams(size=8, distance=Distance.COSINE),
    )
    monkeypatch.setattr(qdrant_client, "QdrantClient", lambda **kwargs: client)

    adapter = QdrantRetriever(
        collection_name="docs", embedder=embedder, distance="Euclid"
    )
    with pytest.raises(ProviderError, match="does not match configured distance"):
        asyncio.run(adapter.retrieve("Paris", k=1))
    with pytest.raises(ProviderError, match="does not match configured distance"):
        asyncio.run(adapter.retrieve("Paris", k=1))


def test_collection_metric_is_cached_across_queries() -> None:
    with patch.object(qdrant_client, "QdrantClient") as client_cls:
        client = client_cls.return_value
        client.get_collection.return_value.config.params.vectors = VectorParams(
            size=8, distance=Distance.EUCLID
        )
        client.query_points.return_value.points = [
            qdrant_client.models.ScoredPoint(id=1, version=1, score=1.0)
        ]
        adapter = QdrantRetriever(collection_name="docs", embedder=MockEmbedder())
        first = asyncio.run(adapter.retrieve("q1", k=1))
        second = asyncio.run(adapter.retrieve("q2", k=1))

    assert first[0].score == pytest.approx(0.5)
    assert second[0].score == pytest.approx(0.5)
    client.get_collection.assert_called_once_with(collection_name="docs")


def test_access_denied_metadata_falls_back_once() -> None:
    with patch.object(qdrant_client, "QdrantClient") as client_cls:
        client = client_cls.return_value
        client.get_collection.side_effect = RuntimeError("403 forbidden")
        client.query_points.return_value.points = [
            qdrant_client.models.ScoredPoint(id=1, version=1, score=0.75)
        ]
        adapter = QdrantRetriever(collection_name="docs", embedder=MockEmbedder())
        first = asyncio.run(adapter.retrieve("q1", k=1))
        second = asyncio.run(adapter.retrieve("q2", k=1))

    assert first[0].score == pytest.approx(0.75)
    assert second[0].score == pytest.approx(0.75)
    client.get_collection.assert_called_once_with(collection_name="docs")


def test_timeout_reading_metadata_raises_connection_error() -> None:
    from openagent_eval.exceptions.provider import ProviderConnectionError

    with patch.object(qdrant_client, "QdrantClient") as client_cls:
        client = client_cls.return_value
        client.get_collection.side_effect = TimeoutError("timed out")
        adapter = QdrantRetriever(collection_name="docs", embedder=MockEmbedder())
        with pytest.raises(ProviderConnectionError, match="collection metadata"):
            asyncio.run(adapter.retrieve("q1", k=1))


def test_named_vector_collection_raises_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = MockEmbedder(dimension=8)
    client = qdrant_client.QdrantClient(location=":memory:")
    client.create_collection(
        collection_name="named_docs",
        vectors_config={"dense": VectorParams(size=8, distance=Distance.EUCLID)},
    )
    monkeypatch.setattr(qdrant_client, "QdrantClient", lambda **kwargs: client)

    adapter = QdrantRetriever(collection_name="named_docs", embedder=embedder)
    with pytest.raises(ProviderError, match="named vectors"):
        asyncio.run(adapter.retrieve("Paris", k=1))
