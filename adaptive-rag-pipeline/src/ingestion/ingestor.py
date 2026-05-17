"""
src/ingestion/ingestor.py
-------------------------
Loads documents from local paths or S3, chunks them, and stores
raw chunks back to S3 for the embedding stage.
"""

import os
import json
import boto3
from pathlib import Path
from typing import List, Dict, Any

from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from loguru import logger
from dotenv import load_dotenv

load_dotenv()


class DocumentIngestor:
    """
    Loads, cleans, and chunks documents from a source directory or S3.
    Saves chunks as JSON to S3 for downstream embedding.
    """

    def __init__(
        self,
        chunk_size: int = int(os.getenv("CHUNK_SIZE", 512)),
        chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 64)),
        s3_bucket: str = os.getenv("S3_BUCKET_NAME", ""),
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.s3_bucket = s3_bucket

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        self.s3 = boto3.client("s3") if s3_bucket else None
        logger.info(f"DocumentIngestor initialized | chunk_size={chunk_size}, overlap={chunk_overlap}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest_directory(self, source_dir: str) -> List[Dict[str, Any]]:
        """Load all .pdf and .txt files from a local directory."""
        source_path = Path(source_dir)
        if not source_path.exists():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")

        logger.info(f"Loading documents from {source_dir}")
        documents = []

        # Load PDFs
        pdf_loader = DirectoryLoader(
            source_dir, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True
        )
        documents.extend(pdf_loader.load())

        # Load text files
        txt_loader = DirectoryLoader(
            source_dir, glob="**/*.txt", loader_cls=TextLoader, show_progress=True
        )
        documents.extend(txt_loader.load())

        logger.info(f"Loaded {len(documents)} raw documents")
        return self._chunk_and_serialize(documents)

    def ingest_s3(self, s3_prefix: str) -> List[Dict[str, Any]]:
        """Download documents from S3 prefix, ingest, and return chunks."""
        if not self.s3:
            raise ValueError("S3 client not configured. Set S3_BUCKET_NAME in .env")

        local_dir = Path("/tmp/s3_docs")
        local_dir.mkdir(exist_ok=True)

        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.s3_bucket, Prefix=s3_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                local_path = local_dir / Path(key).name
                logger.info(f"Downloading s3://{self.s3_bucket}/{key}")
                self.s3.download_file(self.s3_bucket, key, str(local_path))

        return self.ingest_directory(str(local_dir))

    def save_chunks_to_s3(self, chunks: List[Dict[str, Any]], s3_key: str) -> str:
        """Upload serialized chunks JSON to S3."""
        if not self.s3:
            raise ValueError("S3 not configured")

        body = json.dumps(chunks, ensure_ascii=False, indent=2)
        self.s3.put_object(Bucket=self.s3_bucket, Key=s3_key, Body=body.encode("utf-8"))
        s3_uri = f"s3://{self.s3_bucket}/{s3_key}"
        logger.info(f"Saved {len(chunks)} chunks → {s3_uri}")
        return s3_uri

    def save_chunks_locally(self, chunks: List[Dict[str, Any]], output_path: str) -> None:
        """Save chunks to local JSON file (for dev/testing)."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved {len(chunks)} chunks → {output_path}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _chunk_and_serialize(self, documents) -> List[Dict[str, Any]]:
        chunks = self.splitter.split_documents(documents)
        logger.info(f"Split into {len(chunks)} chunks")

        serialized = []
        for i, chunk in enumerate(chunks):
            serialized.append({
                "chunk_id": i,
                "text": chunk.page_content,
                "source": chunk.metadata.get("source", "unknown"),
                "page": chunk.metadata.get("page", 0),
            })
        return serialized


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest documents into chunks")
    parser.add_argument("--source", required=True, help="Source directory path")
    parser.add_argument("--output", default="data/chunks.json", help="Output JSON path")
    args = parser.parse_args()

    ingestor = DocumentIngestor()
    chunks = ingestor.ingest_directory(args.source)
    ingestor.save_chunks_locally(chunks, args.output)
    print(f"Done. {len(chunks)} chunks saved to {args.output}")
