# Adaptive RAG Pipeline with Fine-tuned LLM

An end-to-end **Retrieval-Augmented Generation (RAG)** pipeline with QLoRA fine-tuning, Apache Airflow orchestration, MLflow experiment tracking, and a containerized FastAPI inference server deployed on AWS.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     Data Ingestion Layer                     │
│         (PDF / Web / Text → Chunking → S3 Storage)          │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│                   Embedding Layer                            │
│        (HuggingFace Embeddings → FAISS Vector Store)        │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│               Airflow Orchestration (DAGs)                   │
│     ingest_dag → embed_dag → fine_tune_dag → deploy_dag     │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│              MLflow Experiment Tracking                      │
│         (Params, Metrics, Artifacts, Model Registry)        │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│           FastAPI Inference Server (Docker)                  │
│     Dynamic Batching → QLoRA LLaMA → RAG Response          │
└─────────────────────────────────────────────────────────────┘
```

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | LLaMA-3.2 (3B) via HuggingFace |
| Fine-tuning | QLoRA (4-bit NF4) via PEFT |
| RAG Framework | LangChain + FAISS |
| Orchestration | Apache Airflow 2.x |
| Experiment Tracking | MLflow |
| Inference Server | FastAPI + Uvicorn |
| Containerization | Docker + Docker Compose |
| Cloud Storage | AWS S3 |
| Deployment | AWS EC2 |

---

## Project Structure

```
adaptive-rag-pipeline/
├── src/
│   ├── ingestion/          # Document loading & chunking
│   ├── embedding/          # Embedding generation & FAISS index
│   ├── retrieval/          # RAG retriever logic
│   ├── llm/                # QLoRA fine-tuning & inference
│   └── api/                # FastAPI server with dynamic batching
├── airflow/
│   └── dags/               # Airflow DAG definitions
├── mlflow/                 # MLflow tracking config
├── docker/                 # Dockerfiles
├── tests/                  # Unit & integration tests
├── scripts/                # Setup & deployment scripts
├── notebooks/              # EDA and experimentation
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/YOUR_USERNAME/adaptive-rag-pipeline.git
cd adaptive-rag-pipeline
cp .env.example .env          # fill in your keys
pip install -r requirements.txt
```

### 2. Run with Docker Compose

```bash
docker-compose up --build
```

This starts:
- FastAPI server → `http://localhost:8000`
- Airflow UI → `http://localhost:8080`
- MLflow UI → `http://localhost:5000`

### 3. Ingest Documents

```bash
python scripts/ingest.py --source ./docs/sample_corpus/
```

### 4. Query the API

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is retrieval-augmented generation?", "top_k": 3}'
```

---

## Fine-tuning

The pipeline fine-tunes LLaMA-3.2-3B using QLoRA (4-bit quantization + LoRA adapters):

```bash
python src/llm/fine_tune.py \
  --model_name meta-llama/Llama-3.2-3B \
  --dataset_path data/train.jsonl \
  --output_dir models/qlora-adapter \
  --mlflow_experiment rag-finetuning
```

MLflow automatically logs: learning rate, loss curves, ROUGE scores, and adapter artifacts.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/query` | RAG query with dynamic batching |
| `POST` | `/ingest` | Trigger document ingestion |
| `GET` | `/health` | Health check |
| `GET` | `/metrics` | Latency & throughput stats |

---

## Performance

| Metric | Value |
|---|---|
| P95 Latency | < 200ms |
| Retrieval Accuracy | +30% over baseline |
| Batch Size (dynamic) | 1–16 requests |
| Training Runs Tracked | 10+ MLflow experiments |

---

## AWS Deployment

```bash
# Push Docker image to ECR
bash scripts/deploy_aws.sh

# EC2 instance pulls and runs the container
ssh ec2-user@YOUR_EC2_IP "docker-compose up -d"
```

---

## License

MIT
