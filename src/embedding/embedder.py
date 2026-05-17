# embedding/embedder.py
# builds a FAISS index from the chunks produced by the ingestor
# using all-MiniLM-L6-v2 because its fast and good enough for this use case
# TODO: experiment with larger embedding models later

import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()


class FAISSEmbedder:

    # using MiniLM because it's fast - might switch to bge later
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

        self.index = None
        self.chunk_store: List[Dict[str, Any]] = []

        print(f"[embedder] loaded model={model_name}, dim={self.dimension}")

    def build_index(self, chunks: List[Dict[str, Any]], batch_size: int = 64) -> None:
        texts = [c["text"] for c in chunks]
        print(f"[embedder] embedding {len(texts)} chunks...")

        # normalize embeddings so we can use inner product as cosine sim
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)
        self.chunk_store = chunks

        print(f"[embedder] index built with {self.index.ntotal} vectors")

    def build_index_from_file(self, chunks_path: str, batch_size: int = 64) -> None:
        with open(chunks_path) as f:
            chunks = json.load(f)
        self.build_index(chunks, batch_size)

    def save(self) -> None:
        self.index_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path / "index.faiss"))
        with open(self.index_path / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunk_store, f)
        print(f"[embedder] saved index to {self.index_path}")

    def load(self) -> None:
        index_file = self.index_path / "index.faiss"
        chunks_file = self.index_path / "chunks.pkl"

        if not index_file.exists():
            raise FileNotFoundError(f"no index at {self.index_path} - run build first")

        self.index = faiss.read_index(str(index_file))
        with open(chunks_file, "rb") as f:
            self.chunk_store = pickle.load(f)

        print(f"[embedder] loaded index with {self.index.ntotal} vectors")

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if self.index is None:
            raise RuntimeError("index not built - call build_index() or load() first")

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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="data/chunks.json")
    parser.add_argument("--index-path", default="data/faiss_index")
    parser.add_argument("--query", default=None)
    args = parser.parse_args()

    embedder = FAISSEmbedder(index_path=args.index_path)
    embedder.build_index_from_file(args.chunks)
    embedder.save()

    if args.query:
        results = embedder.search(args.query, top_k=3)
        for r in results:
            print(f"[{r['score']:.4f}] {r['text'][:120]}...")
