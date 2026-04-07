#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   MODEL_PATH=/models/v1.h5 ./deploy/ec2_run.sh
# Optional S3 bootstrap:
#   S3_MODEL_URI=s3://my-bucket/models/v1.h5 MODEL_HOST_PATH=/opt/potato-models/v1.h5 ./deploy/ec2_run.sh

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_HOST_DIR="${MODEL_HOST_DIR:-/opt/potato-models}"
MODEL_HOST_PATH="${MODEL_HOST_PATH:-${MODEL_HOST_DIR}/v1.h5}"
MODEL_PATH="${MODEL_PATH:-/models/v1.h5}"
AUTO_MODEL_SYNC="${AUTO_MODEL_SYNC:-false}"
S3_MODEL_BUCKET="${S3_MODEL_BUCKET:-}"
S3_MODEL_PREFIX="${S3_MODEL_PREFIX:-potato-models/}"
MODEL_SYNC_INTERVAL_SECONDS="${MODEL_SYNC_INTERVAL_SECONDS:-60}"
MODEL_LOCAL_DIR="${MODEL_LOCAL_DIR:-models}"
MODEL_FILE_EXTENSIONS="${MODEL_FILE_EXTENSIONS:-.h5,.keras}"

mkdir -p "${MODEL_HOST_DIR}"

if [[ -n "${S3_MODEL_URI:-}" ]]; then
  echo "Downloading model from S3: ${S3_MODEL_URI}"
  aws s3 cp "${S3_MODEL_URI}" "${MODEL_HOST_PATH}"
fi

if [[ ! -f "${MODEL_HOST_PATH}" ]]; then
  echo "Model file not found at ${MODEL_HOST_PATH}"
  exit 1
fi

docker build -t potato-classifier:ec2 "${APP_DIR}"

docker rm -f potato-classifier >/dev/null 2>&1 || true

docker run -d \
  --name potato-classifier \
  --restart unless-stopped \
  -p 80:8000 \
  -e MODEL_PATH="${MODEL_PATH}" \
  -e AUTO_MODEL_SYNC="${AUTO_MODEL_SYNC}" \
  -e S3_MODEL_BUCKET="${S3_MODEL_BUCKET}" \
  -e S3_MODEL_PREFIX="${S3_MODEL_PREFIX}" \
  -e MODEL_SYNC_INTERVAL_SECONDS="${MODEL_SYNC_INTERVAL_SECONDS}" \
  -e MODEL_LOCAL_DIR="${MODEL_LOCAL_DIR}" \
  -e MODEL_FILE_EXTENSIONS="${MODEL_FILE_EXTENSIONS}" \
  -v "${MODEL_HOST_DIR}:/models:ro" \
  potato-classifier:ec2

echo "Deployment complete: http://<ec2-public-ip>/"
