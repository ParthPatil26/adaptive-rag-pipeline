"""
airflow/dags/rag_pipeline_dag.py
---------------------------------
Full pipeline DAG: ingest → embed → fine-tune → deploy

Schedule: daily at midnight UTC.
Each task is isolated — failure in one does not cascade unless
explicitly configured with trigger_rule.
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago

# -----------------------------------------------------------------------
# Default args
# -----------------------------------------------------------------------

DEFAULT_ARGS = {
    "owner": "dev-pandhare",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# -----------------------------------------------------------------------
# Task functions
# -----------------------------------------------------------------------

def task_ingest(**context):
    """Load documents, chunk them, save to data/chunks.json"""
    from src.ingestion.ingestor import DocumentIngestor

    source_dir = context["params"].get("source_dir", "docs/sample_corpus")
    output_path = context["params"].get("chunks_path", "data/chunks.json")

    ingestor = DocumentIngestor()
    chunks = ingestor.ingest_directory(source_dir)
    ingestor.save_chunks_locally(chunks, output_path)

    # Push chunk count to XCom for downstream tasks
    context["ti"].xcom_push(key="num_chunks", value=len(chunks))
    print(f"[ingest] {len(chunks)} chunks saved to {output_path}")


def task_embed(**context):
    """Build FAISS index from chunks and save to disk."""
    import json
    from src.embedding.embedder import FAISSEmbedder

    chunks_path = context["params"].get("chunks_path", "data/chunks.json")
    index_path = context["params"].get("index_path", "data/faiss_index")

    embedder = FAISSEmbedder(index_path=index_path)
    embedder.build_index_from_file(chunks_path)
    embedder.save()

    num_chunks = context["ti"].xcom_pull(key="num_chunks", task_ids="ingest")
    print(f"[embed] FAISS index built with {num_chunks} vectors → {index_path}")


def task_fine_tune(**context):
    """Run QLoRA fine-tuning and log to MLflow."""
    import subprocess, sys

    params = context["params"]
    cmd = [
        sys.executable, "src/llm/fine_tune.py",
        "--model_name",       params.get("model_name", "meta-llama/Llama-3.2-3B"),
        "--dataset_path",     params.get("dataset_path", "data/train.jsonl"),
        "--output_dir",       params.get("adapter_output", "models/qlora-adapter"),
        "--mlflow_experiment", params.get("mlflow_experiment", "rag-finetuning"),
        "--num_epochs",       str(params.get("num_epochs", 3)),
        "--learning_rate",    str(params.get("learning_rate", 2e-4)),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        raise RuntimeError(f"Fine-tuning failed:\n{result.stderr}")


def task_validate(**context):
    """
    Quick smoke test: load the adapter, run one sample query,
    assert the response is non-empty.
    """
    from src.embedding.embedder import FAISSEmbedder
    from src.retrieval.retriever import build_context, format_rag_prompt
    from src.llm.inference import LLMInference

    index_path = context["params"].get("index_path", "data/faiss_index")
    adapter_path = context["params"].get("adapter_output", "models/qlora-adapter")

    embedder = FAISSEmbedder(index_path=index_path)
    embedder.load()

    llm = LLMInference(adapter_path=adapter_path)
    query = "What is retrieval-augmented generation?"
    chunks = embedder.search(query, top_k=3)
    context_str = build_context(chunks)
    prompt = format_rag_prompt(query, context_str)
    response = llm.generate([prompt])[0]

    assert response and len(response) > 10, "Validation failed: empty response"
    print(f"[validate] Response: {response[:200]}...")


def task_deploy(**context):
    """
    Push Docker image to ECR and restart the EC2 service via SSM.
    (Stub — fill in your ECR repo and EC2 instance details.)
    """
    import boto3

    region = context["params"].get("aws_region", "us-east-1")
    ecr_repo = context["params"].get("ecr_repo", "your-ecr-repo")
    ec2_instance_id = context["params"].get("ec2_instance_id", "i-xxxxxxxxxxxx")

    print(f"[deploy] Would push to {ecr_repo} and restart {ec2_instance_id} in {region}")
    # Uncomment for real deployment:
    # ssm = boto3.client("ssm", region_name=region)
    # ssm.send_command(
    #     InstanceIds=[ec2_instance_id],
    #     DocumentName="AWS-RunShellScript",
    #     Parameters={"commands": ["cd /app && docker-compose pull && docker-compose up -d"]},
    # )


# -----------------------------------------------------------------------
# DAG definition
# -----------------------------------------------------------------------

with DAG(
    dag_id="rag_pipeline",
    description="End-to-end RAG pipeline: ingest → embed → fine-tune → deploy",
    default_args=DEFAULT_ARGS,
    start_date=days_ago(1),
    schedule_interval="@daily",
    catchup=False,
    tags=["rag", "llm", "mlops"],
    params={
        "source_dir": "docs/sample_corpus",
        "chunks_path": "data/chunks.json",
        "index_path": "data/faiss_index",
        "dataset_path": "data/train.jsonl",
        "adapter_output": "models/qlora-adapter",
        "model_name": "meta-llama/Llama-3.2-3B",
        "mlflow_experiment": "rag-finetuning",
        "num_epochs": 3,
        "learning_rate": 2e-4,
        "aws_region": "us-east-1",
        "ecr_repo": "your-ecr-repo",
        "ec2_instance_id": "i-xxxxxxxxxxxx",
    },
) as dag:

    ingest = PythonOperator(
        task_id="ingest",
        python_callable=task_ingest,
    )

    embed = PythonOperator(
        task_id="embed",
        python_callable=task_embed,
    )

    fine_tune = PythonOperator(
        task_id="fine_tune",
        python_callable=task_fine_tune,
    )

    validate = PythonOperator(
        task_id="validate",
        python_callable=task_validate,
    )

    deploy = PythonOperator(
        task_id="deploy",
        python_callable=task_deploy,
    )

    # Pipeline order
    ingest >> embed >> fine_tune >> validate >> deploy
