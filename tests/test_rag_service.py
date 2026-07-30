from unittest.mock import MagicMock, patch

from app.rag_service import RetrievedChunk, search


@patch("app.rag_service.weaviate.connect_to_custom")
@patch("app.rag_service.SentenceTransformer")
def test_search_returns_retrieved_chunks(mock_transformer_cls, mock_connect):
    mock_embedder = MagicMock()
    mock_embedder.encode.return_value = [[0.1, 0.2, 0.3]]
    mock_transformer_cls.return_value = mock_embedder

    mock_obj = MagicMock()
    mock_obj.properties = {"text": "some chunk", "source_file": "doc.pdf"}
    mock_obj.metadata.distance = 0.2

    mock_response = MagicMock()
    mock_response.objects = [mock_obj]

    mock_collection = MagicMock()
    mock_collection.query.near_vector.return_value = mock_response

    mock_client = MagicMock()
    mock_client.collections.get.return_value = mock_collection
    mock_connect.return_value = mock_client

    results = search("what is the BGV process?", top_k=3)

    assert results == [
        RetrievedChunk(text="some chunk", source_file="doc.pdf", score=0.2)
    ]
    mock_collection.query.near_vector.assert_called_once()
