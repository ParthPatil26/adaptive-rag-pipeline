"""
tests/test_pipeline.py
-----------------------
Unit tests for ingestion, embedding, retrieval, and API endpoints.
Run with: pytest tests/ -v
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# -----------------------------------------------------------------------
# Ingestion tests
# -----------------------------------------------------------------------

class TestDocumentIngestor:
    def test_chunk_and_serialize(self, tmp_path):
        from src.ingestion.ingestor import DocumentIngestor

        # Create a sample text file
        txt = tmp_path / "sample.txt"
        txt.write_text("This is a test document. " * 50)

        ingestor = DocumentIngestor(chunk_size=100, chunk_overlap=10)
        chunks = ingestor.ingest_directory(str(tmp_path))

        assert len(chunks) > 0
        assert all("text" in c for c in chunks)
        assert all("chunk_id" in c for c in chunks)
        assert all("source" in c for c in chunks)

    def test_save_chunks_locally(self, tmp_path):
        from src.ingestion.ingestor import DocumentIngestor

        ingestor = DocumentIngestor()
        chunks = [{"chunk_id": 0, "text": "hello", "source": "test.txt", "page": 0}]
        output = str(tmp_path / "chunks.json")

        ingestor.save_chunks_locally(chunks, output)
        assert Path(output).exists()

        with open(output) as f:
            loaded = json.load(f)
        assert loaded == chunks


# -----------------------------------------------------------------------
# Embedding tests
# -----------------------------------------------------------------------

class TestFAISSEmbedder:
    @pytest.fixture
    def sample_chunks(self):
        return [
            {"chunk_id": i, "text": f"Document chunk number {i} about topic {i % 3}", "source": "test.txt", "page": 0}
            for i in range(20)
        ]

    def test_build_and_search(self, sample_chunks, tmp_path):
        from src.embedding.embedder import FAISSEmbedder

        embedder = FAISSEmbedder(index_path=str(tmp_path / "index"))
        embedder.build_index(sample_chunks)

        results = embedder.search("topic 0", top_k=3)
        assert len(results) == 3
        assert all("text" in r for r in results)
        assert all("score" in r for r in results)
        # Scores should be in descending order
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_save_and_load(self, sample_chunks, tmp_path):
        from src.embedding.embedder import FAISSEmbedder

        index_path = str(tmp_path / "index")
        embedder = FAISSEmbedder(index_path=index_path)
        embedder.build_index(sample_chunks)
        embedder.save()

        # Load fresh instance
        embedder2 = FAISSEmbedder(index_path=index_path)
        embedder2.load()
        assert embedder2.index.ntotal == len(sample_chunks)

        results = embedder2.search("topic 1", top_k=2)
        assert len(results) == 2


# -----------------------------------------------------------------------
# Retrieval tests
# -----------------------------------------------------------------------

class TestRetriever:
    def test_build_context(self):
        from src.retrieval.retriever import build_context

        chunks = [
            {"text": "First chunk of text.", "source": "a.txt", "score": 0.9},
            {"text": "Second chunk of text.", "source": "b.txt", "score": 0.8},
        ]
        context = build_context(chunks, max_tokens=100)
        assert "First chunk" in context
        assert "Source 1" in context

    def test_format_rag_prompt(self):
        from src.retrieval.retriever import format_rag_prompt

        prompt = format_rag_prompt("What is RAG?", "RAG stands for Retrieval-Augmented Generation.")
        assert "### Instruction:" in prompt
        assert "What is RAG?" in prompt
        assert "### Answer:" in prompt


# -----------------------------------------------------------------------
# API tests (mocked LLM)
# -----------------------------------------------------------------------

class TestAPIEndpoints:
    @pytest.fixture
    def client(self, tmp_path):
        """Create a test client with mocked LLM and embedder."""
        from fastapi.testclient import TestClient

        # Build a tiny FAISS index for testing
        from src.embedding.embedder import FAISSEmbedder
        chunks = [
            {"chunk_id": 0, "text": "RAG combines retrieval with generation.", "source": "test.txt", "page": 0}
        ]
        embedder = FAISSEmbedder(index_path=str(tmp_path / "index"))
        embedder.build_index(chunks)

        with patch("src.api.server._embedder", embedder), \
             patch("src.api.server.get_llm") as mock_llm:

            mock_instance = MagicMock()
            mock_instance.generate.return_value = ["RAG is a technique that combines retrieval with generation."]
            mock_llm.return_value = mock_instance

            from src.api.server import app
            yield TestClient(app)

    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_metrics(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "total_requests" in resp.json()


# -----------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
