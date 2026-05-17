#!/usr/bin/env bash
# scripts/setup.sh
# One-shot local setup script

set -euo pipefail

echo "=========================================="
echo "  Adaptive RAG Pipeline — Local Setup"
echo "=========================================="

# 1. Python env
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Create data directories
mkdir -p data/chunks data/faiss_index models/qlora-adapter docs/sample_corpus

# 3. Copy env template
if [ ! -f .env ]; then
  cp .env.example .env
  echo "⚠️  Created .env from .env.example — fill in your credentials!"
fi

# 4. Init Airflow DB
export AIRFLOW_HOME=$(pwd)/airflow
airflow db init
airflow users create \
  --username admin --password admin \
  --firstname Dev --lastname Pandhare \
  --role Admin --email admin@example.com || true

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Edit .env with your HF_TOKEN and AWS credentials"
echo "  2. Add documents to docs/sample_corpus/"
echo "  3. Run: python scripts/ingest.py --source docs/sample_corpus/"
echo "  4. Run: docker-compose up --build"
