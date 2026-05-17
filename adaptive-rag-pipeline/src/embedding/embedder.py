"""
src/embedding/embedder.py
--------------------------
Generates embeddings from document chunks using a HuggingFace
sentence-transformer model and builds/saves a FAISS index.
"""

import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger
from dotenv import load_dotenv

load_dotenv()


class FAISSEmbedder:
    """
    Embeds text chunks and manages a FAISS flat-IP index for
    fast nearest-neighbour retrieval.
    """

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        index_path: str = os.getenv("FAISS_INDEX_PATH", "data/faiss_index"),
    ):
        self.model_name = model_name
        self.index_path = Path(index_path)
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

        self.index: faiss.IndexFlatIP | None = None
        self.chunk_store: List[Dict[str, Any]] = []  # parallel list to index vectors

        logger.info(f"FAISSEmbedder ready | model={model_name} | dim={self.dimension}")

    # ------------------------------------------------------------------
    # Build index
    # ------------------------------------------------------------------

    def build_index(self, chunks: List[Dict[str, Any]], batch_size: int = 64) -> None:
        """Embed all chunks and build a FAISS inner-product index."""
        texts = [c["text"] for c in chunks]
        logger.info(f"Embedding {len(texts)} chunks (batch_size={batch_size})")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,   # cosine sim via inner product
            convert_to_numpy=True,
        ).astype("float32")

        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)
        self.chunk_store = chunks

        logger.info(f"FAISS index built | total vectors={self.index.ntotal}")

    def build_index_from_file(self, chunks_path: str, batch_size: int = 64) -> None:
        with open(chunks_path) as f:
            chunks = json.load(f)
        self.build_index(chunks, batch_size)

    # ------------------------------------------------------------------
    # Persist & load
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        self.index_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path / "index.faiss"))
        with open(self.index_path / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunk_store, f)
        logger.info(f"Index saved → {self.index_path}")

    def load(self) -> None:
        """Load a persisted FAISS index from disk."""
        index_file = self.index_path / "index.faiss"
        chunks_file = self.index_path / "chunks.pkl"

        if not index_file.exists():
            raise FileNotFoundError(f"No FAISS index found at {self.index_path}")

        self.index = faiss.read_index(str(index_file))
        with open(chunks_file, "rb") as f:
            self.chunk_store = pickle.load(f)

        logger.info(f"Index loaded | vectors={self.index.ntotal}")

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Return top-k most similar chunks for a query string."""
        if self.index is None:
            raise RuntimeError("Index not built or loaded. Call build_index() or load() first.")

        q_emb = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")

        scores, indices = self.index.search(q_emb, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunk_store[idx].copy()
            chunk["score"] = float(score)
            results.append(chunk)

        return results


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="data/chunks.json")
    parser.add_argument("--index-path", default="data/faiss_index")
    parser.add_argument("--query", default=None, help="Optional test query after building")
    args = parser.parse_args()

    embedder = FAISSEmbedder(index_path=args.index_path)
    embedder.build_index_from_file(args.chunks)
    embedder.save()

    if args.query:
        results = embedder.search(args.query, top_k=3)
        for r in results:
            print(f"[{r['score']:.4f}] {r['text'][:120]}...")
