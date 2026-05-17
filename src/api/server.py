# api/server.py
# FastAPI server with dynamic request batching
#
# how batching works:
#   each request drops into an asyncio queue and awaits a Future
#   a background worker drains the queue every 50ms (or when batch is full)
#   the worker does one batched LLM call and resolves all the futures
#   this keeps GPU utilization high without making users wait too long
#
# TODO: add streaming support so users see tokens as they generate

import os
import asyncio
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from src.embedding.embedder import FAISSEmbedder
from src.retrieval.retriever import build_context, format_rag_prompt
from src.llm.inference import get_llm

load_dotenv()

MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", 16))
BATCH_TIMEOUT_MS = int(os.getenv("BATCH_TIMEOUT_MS", 50))
TOP_K = int(os.getenv("TOP_K_RETRIEVAL", 3))


class PendingRequest:
    def __init__(self, prompt: str):
        self.prompt = prompt
        self.future: asyncio.Future = asyncio.get_event_loop().create_future()


_queue: asyncio.Queue = asyncio.Queue()
_embedder = None
_stats = {"total_requests": 0, "total_batches": 0, "total_latency_ms": 0.0}


async def batch_worker():
    print("[server] batch worker started")
    llm = get_llm()

    while True:
        # block until at least one request comes in
        pending: List[PendingRequest] = [await _queue.get()]

        # collect more requests up to batch limit within the timeout window
        deadline = time.perf_counter() + BATCH_TIMEOUT_MS / 1000.0
        while len(pending) < MAX_BATCH_SIZE:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                req = await asyncio.wait_for(_queue.get(), timeout=remaining)
                pending.append(req)
            except asyncio.TimeoutError:
                break

        prompts = [r.prompt for r in pending]
        t0 = time.perf_counter()

        try:
            responses = llm.generate(prompts)
            elapsed = (time.perf_counter() - t0) * 1000

            _stats["total_batches"] += 1
            _stats["total_requests"] += len(pending)
            _stats["total_latency_ms"] += elapsed

            print(f"[server] batch={len(pending)}, latency={elapsed:.1f}ms")

            for req, resp in zip(pending, responses):
                req.future.set_result(resp)

        except Exception as e:
            print(f"[server] batch error: {e}")
            for req in pending:
                if not req.future.done():
                    req.future.set_exception(e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _embedder
    print("[server] loading faiss index...")
    _embedder = FAISSEmbedder()
    _embedder.load()

    worker_task = asyncio.create_task(batch_worker())
    print("[server] ready")

    yield

    worker_task.cancel()


app = FastAPI(
    title="Adaptive RAG Pipeline",
    description="QLoRA fine-tuned LLaMA + FAISS retrieval with dynamic batching",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=TOP_K, ge=1, le=10)
    max_new_tokens: int = Field(default=256, ge=32, le=512)


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[dict]
    latency_ms: float


class IngestRequest(BaseModel):
    source_dir: str
    output_path: Optional[str] = "data/chunks.json"


@app.get("/health")
async def health():
    return {"status": "ok", "index_loaded": _embedder is not None}


@app.get("/metrics")
async def metrics():
    avg_latency = (
        _stats["total_latency_ms"] / _stats["total_batches"]
        if _stats["total_batches"] > 0 else 0.0
    )
    return {
        "total_requests": _stats["total_requests"],
        "total_batches": _stats["total_batches"],
        "avg_batch_latency_ms": round(avg_latency, 2),
        "avg_batch_size": round(
            _stats["total_requests"] / max(_stats["total_batches"], 1), 2
        ),
    }


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    if _embedder is None:
        raise HTTPException(status_code=503, detail="index not loaded yet")

    t0 = time.perf_counter()

    chunks = _embedder.search(req.question, top_k=req.top_k)
    context = build_context(chunks)
    prompt = format_rag_prompt(req.question, context)

    pending = PendingRequest(prompt)
    await _queue.put(pending)
    answer = await pending.future

    latency_ms = (time.perf_counter() - t0) * 1000

    return QueryResponse(
        question=req.question,
        answer=answer,
        sources=[
            {"source": c.get("source", ""), "score": round(c.get("score", 0.0), 4)}
            for c in chunks
        ],
        latency_ms=round(latency_ms, 2),
    )


@app.post("/ingest")
async def ingest(req: IngestRequest, background_tasks: BackgroundTasks):
    def _run_ingest():
        from src.ingestion.ingestor import DocumentIngestor
        ingestor = DocumentIngestor()
        chunks = ingestor.ingest_directory(req.source_dir)
        ingestor.save_chunks_locally(chunks, req.output_path)

        embedder = FAISSEmbedder()
        embedder.build_index(chunks)
        embedder.save()
        print(f"[ingest] done - {len(chunks)} chunks indexed")

    background_tasks.add_task(_run_ingest)
    return {"status": "ingestion started", "source": req.source_dir}


if __name__ == "__main__":
    uvicorn.run(
        "src.api.server:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=False,
        workers=1,
    )
