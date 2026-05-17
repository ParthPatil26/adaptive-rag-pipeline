# ingestion/ingestor.py
# handles loading docs and splitting them into chunks
# took me a while to figure out the right chunk size - 512 seems to work ok
# might need to tune overlap later

import os
import json
import boto3
from pathlib import Path
from typing import List, Dict, Any

from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()


class DocumentIngestor:

    def __init__(
        self,
        chunk_size: int = int(os.getenv("CHUNK_SIZE", 512)),
        chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 64)),
        s3_bucket: str = os.getenv("S3_BUCKET_NAME", ""),
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.s3_bucket = s3_bucket

        # tried different separators, this order worked best for my test docs
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        self.s3 = boto3.client("s3") if s3_bucket else None
        print(f"[ingestor] chunk_size={chunk_size}, overlap={chunk_overlap}")

    def ingest_directory(self, source_dir: str) -> List[Dict[str, Any]]:
        source_path = Path(source_dir)
        if not source_path.exists():
            raise FileNotFoundError(f"directory not found: {source_dir}")

        print(f"[ingestor] loading from {source_dir}")
        documents = []

        # load pdfs first
        pdf_loader = DirectoryLoader(
            source_dir, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True
        )
        documents.extend(pdf_loader.load())

        # then text files
        txt_loader = DirectoryLoader(
            source_dir, glob="**/*.txt", loader_cls=TextLoader, show_progress=True
        )
        documents.extend(txt_loader.load())

        print(f"[ingestor] loaded {len(documents)} documents")
        return self._chunk_and_serialize(documents)

    def ingest_s3(self, s3_prefix: str) -> List[Dict[str, Any]]:
        if not self.s3:
            raise ValueError("s3 not configured - set S3_BUCKET_NAME in .env")

        local_dir = Path("/tmp/s3_docs")
        local_dir.mkdir(exist_ok=True)

        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.s3_bucket, Prefix=s3_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                local_path = local_dir / Path(key).name
                print(f"[ingestor] downloading {key}")
                self.s3.download_file(self.s3_bucket, key, str(local_path))

        return self.ingest_directory(str(local_dir))

    def save_chunks_to_s3(self, chunks: List[Dict[str, Any]], s3_key: str) -> str:
        if not self.s3:
            raise ValueError("s3 not configured")

        body = json.dumps(chunks, ensure_ascii=False, indent=2)
        self.s3.put_object(Bucket=self.s3_bucket, Key=s3_key, Body=body.encode("utf-8"))
        s3_uri = f"s3://{self.s3_bucket}/{s3_key}"
        print(f"[ingestor] saved {len(chunks)} chunks to {s3_uri}")
        return s3_uri

    def save_chunks_locally(self, chunks: List[Dict[str, Any]], output_path: str) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        print(f"[ingestor] saved {len(chunks)} chunks to {output_path}")

    def _chunk_and_serialize(self, documents) -> List[Dict[str, Any]]:
        chunks = self.splitter.split_documents(documents)
        print(f"[ingestor] got {len(chunks)} chunks after splitting")

        serialized = []
        for i, chunk in enumerate(chunks):
            serialized.append({
                "chunk_id": i,
                "text": chunk.page_content,
                "source": chunk.metadata.get("source", "unknown"),
                "page": chunk.metadata.get("page", 0),
            })
        return serialized


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="data/chunks.json")
    args = parser.parse_args()

    ingestor = DocumentIngestor()
    chunks = ingestor.ingest_directory(args.source)
    ingestor.save_chunks_locally(chunks, args.output)
    print(f"done - {len(chunks)} chunks saved to {args.output}")
