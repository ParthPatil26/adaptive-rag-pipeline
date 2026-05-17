#!/usr/bin/env bash
# scripts/deploy_aws.sh
# Build Docker image, push to ECR, restart service on EC2

set -euo pipefail

# ── Config (override via env vars) ───────────────────────────────────
AWS_REGION="${AWS_REGION:-us-east-1}"
ECR_REPO="${ECR_REPO:-your-ecr-repo-name}"
EC2_INSTANCE_ID="${EC2_INSTANCE_ID:-i-xxxxxxxxxxxx}"
IMAGE_TAG="${IMAGE_TAG:-latest}"

echo "🚀 Deploying Adaptive RAG Pipeline to AWS"
echo "   Region:      $AWS_REGION"
echo "   ECR repo:    $ECR_REPO"
echo "   EC2 instance: $EC2_INSTANCE_ID"

# ── Get ECR login token ───────────────────────────────────────────────
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
ECR_URI="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}"

echo "🔑 Logging into ECR..."
aws ecr get-login-password --region "$AWS_REGION" | \
  docker login --username AWS --password-stdin "$ECR_URI"

# ── Build & push ──────────────────────────────────────────────────────
echo "🐳 Building Docker image..."
docker build -t adaptive-rag-api:$IMAGE_TAG -f docker/Dockerfile.api .

echo "📤 Tagging and pushing to ECR..."
docker tag adaptive-rag-api:$IMAGE_TAG "$ECR_URI:$IMAGE_TAG"
docker push "$ECR_URI:$IMAGE_TAG"

echo "✅ Image pushed: $ECR_URI:$IMAGE_TAG"

# ── Restart service on EC2 via SSM ───────────────────────────────────
echo "🔄 Restarting service on EC2 via SSM..."
aws ssm send-command \
  --region "$AWS_REGION" \
  --instance-ids "$EC2_INSTANCE_ID" \
  --document-name "AWS-RunShellScript" \
  --parameters "commands=[
    'cd /home/ec2-user/adaptive-rag-pipeline',
    'docker pull $ECR_URI:$IMAGE_TAG',
    'docker tag $ECR_URI:$IMAGE_TAG adaptive-rag-api:latest',
    'docker-compose up -d api'
  ]" \
  --output text

echo ""
echo "🎉 Deployment complete!"
echo "   API: http://$(aws ec2 describe-instances \
  --instance-ids $EC2_INSTANCE_ID \
  --query 'Reservations[0].Instances[0].PublicIpAddress' \
  --output text):8000"
