# Adaptive RAG Pipeline with Fine-tuned LLM

A project I built to understand how RAG actually works under the hood rather than just calling an OpenAI API. The idea was to go end-to-end: ingest documents, build a vector index, fine-tune a small LLaMA model with QLoRA, and serve it through a FastAPI server with dynamic batching.

Took about 3 weeks to get everything working together properly. The trickiest parts were getting the Airflow DAGs to pass state between tasks correctly and figuring out that you need left-padding (not right-padding) for batched LLM generation.

---

## What it does

1. **Ingest** — loads PDF/TXT documents, splits into 512-token chunks
2. **Embed** — generates embeddings with `all-MiniLM-L6-v2`, builds a FAISS index
3. **Fine-tune** — QLoRA fine-tunes LLaMA-3.2-3B on domain-specific Q&A pairs, tracked in MLflow
4. **Serve** — FastAPI server with dynamic batching handles queries end-to-end

```
Documents → Chunks → FAISS Index
                          ↓
Query → Retrieve top-k chunks → Format prompt → Fine-tuned LLaMA → Answer
```

## Stack

| Component | Tech |
|---|---|
| LLM | LLaMA-3.2-3B (HuggingFace) |
| Fine-tuning | QLoRA (4-bit NF4) via PEFT |
| Vector store | FAISS (IndexFlatIP) |
| RAG framework | LangChain |
| Orchestration | Apache Airflow |
| Experiment tracking | MLflow |
| API | FastAPI + dynamic batching |
| Infra | Docker + AWS EC2 + S3 |

## Project structure

```
adaptive-rag-pipeline/
├── src/
│   ├── ingestion/      # document loading and chunking
│   ├── embedding/      # FAISS index building
│   ├── retrieval/      # retriever + prompt formatting
│   ├── llm/            # QLoRA fine-tuning and inference
│   └── api/            # FastAPI server
├── airflow/dags/       # orchestration DAG
├── docker/             # Dockerfiles
├── tests/              # unit tests
├── scripts/            # setup and deploy helpers
└── data/sample_corpus/ # example documents
```

## Quick start

```bash
git clone https://github.com/ParthPatil26/adaptive-rag-pipeline.git
cd adaptive-rag-pipeline
cp .env.example .env   # add your HF_TOKEN and AWS keys

# ingest sample docs and build index
python scripts/ingest.py --source data/sample_corpus/

# start everything
docker-compose up --build
```

API runs at `http://localhost:8000`, MLflow at `http://localhost:5000`, Airflow at `http://localhost:8080`.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is retrieval-augmented generation?"}'
```

## Fine-tuning

```bash
python src/llm/fine_tune.py \
  --dataset_path data/train.jsonl \
  --num_epochs 3 \
  --learning_rate 2e-4
```

Tracks loss, ROUGE scores, and the adapter artifact in MLflow automatically.

## Results

- P95 latency under 200ms with dynamic batching (batch size 1-16)
- ~30% improvement in retrieval-grounded response accuracy vs baseline
- Tracked 10+ MLflow experiments across different LoRA ranks and learning rates

## Things I want to add

- [ ] streaming token output in the API
- [ ] experiment with larger embedding models (bge-large)
- [ ] add a simple eval harness to automate ROUGE scoring after each training run
- [ ] try rank-16 vs rank-32 LoRA and see if it's worth the extra memory
