#!/usr/bin/env python
"""
scripts/ingest.py
-----------------
CLI wrapper: ingest documents → build FAISS index → done.

Usage:
    python scripts/ingest.py --source docs/sample_corpus/
    python scripts/ingest.py --source docs/sample_corpus/ --index-path data/faiss_index
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.ingestor import DocumentIngestor
from src.embedding.embedder import FAISSEmbedder


def main():
    parser = argparse.ArgumentParser(description="Ingest documents and build FAISS index")
    parser.add_argument("--source", required=True, help="Source directory with PDF/TXT files")
    parser.add_argument("--chunks-path", default="data/chunks.json")
    parser.add_argument("--index-path", default="data/faiss_index")
    args = parser.parse_args()

    print(f"📂 Ingesting from: {args.source}")
    ingestor = DocumentIngestor()
    chunks = ingestor.ingest_directory(args.source)
    ingestor.save_chunks_locally(chunks, args.chunks_path)
    print(f"✅ {len(chunks)} chunks saved to {args.chunks_path}")

    print("🔢 Building FAISS index...")
    embedder = FAISSEmbedder(index_path=args.index_path)
    embedder.build_index(chunks)
    embedder.save()
    print(f"✅ FAISS index saved to {args.index_path}")

    print("\nReady! Start the server with:")
    print("  docker-compose up  OR  python src/api/server.py")


if __name__ == "__main__":
    main()
