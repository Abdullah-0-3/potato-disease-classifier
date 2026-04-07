# Potato Disease Classifier

Minimal production-ready system to classify potato leaf images into:

- Healthy
- Early Blight
- Late Blight

The app is built with TensorFlow/Keras for inference and FastAPI for API + web UI.

## Project Structure

```text
potato-disease-classifier/
|- app/
|  |- __init__.py
|  |- main.py              # FastAPI routes and app startup
|  |- inference.py         # Model loading and prediction logic
|  |- model_sync.py        # Optional S3 latest-model sync logic
|  |- templates/
|  |  |- index.html        # Web UI
|  |- static/
|     |- styles.css        # UI styles
|- models/
|  |- .gitkeep
|  |- v1.h5                # Example local model file
|- deploy/
|  |- ec2_run.sh           # EC2 build and run helper script
|- docker-compose.yml      # Local container orchestration
|- Dockerfile              # App image (model not bundled)
|- requirements.txt
|- pyproject.toml
|- .env.example
|- .dockerignore
|- .gitignore
|- README.md
```

## Core Working

### 1) Request Flow

1. User uploads an image from UI or calls `/predict`.
2. FastAPI validates file type and reads image bytes.
3. Optional S3 sync checks for a newer model.
4. Inference service preprocesses image and runs prediction.
5. API returns class + confidence, UI renders result.

### 2) Model Loading Modes

You can run in either mode:

- Static model mode:
	App loads model from `MODEL_PATH` and keeps using it.
- Auto-sync mode:
	App periodically checks S3 and hot-reloads newest model.

## Environment Configuration

Copy `.env.example` to `.env` and adjust values.

```env
# Required path used by app runtime.
MODEL_PATH=/models/v1.h5

# Optional automatic latest model sync from S3.
AUTO_MODEL_SYNC=false
S3_MODEL_BUCKET=
S3_MODEL_PREFIX=potato-models/
MODEL_SYNC_INTERVAL_SECONDS=60
MODEL_LOCAL_DIR=models
MODEL_FILE_EXTENSIONS=.h5,.keras
```

## Local Run (Python)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
$env:MODEL_PATH="models/v1.h5"
python -m uvicorn app.main:app --reload --port 8000
```

Open:

- UI: http://127.0.0.1:8000
- Health: http://127.0.0.1:8000/health

## Local Run (Docker)

Model is not baked into image. It is mounted at runtime.

### Option A: Docker Compose (recommended)

```powershell
Copy-Item .env.example .env
docker compose up --build
```

### Option B: Docker CLI

```powershell
docker build -t potato-classifier:local .
$modelDir = (Resolve-Path .\models).Path
docker run --rm -p 8000:8000 -e MODEL_PATH=/models/v1.h5 -v "${modelDir}:/models:ro" potato-classifier:local
```

## Deployment (EC2)

Use the helper script to build and run on EC2:

```bash
chmod +x deploy/ec2_run.sh
MODEL_HOST_PATH=/opt/potato-models/v1.h5 MODEL_PATH=/models/v1.h5 ./deploy/ec2_run.sh
```

Optional model bootstrap from S3:

```bash
S3_MODEL_URI=s3://your-bucket/models/v1.h5 MODEL_HOST_PATH=/opt/potato-models/v1.h5 MODEL_PATH=/models/v1.h5 ./deploy/ec2_run.sh
```

For auto-sync in EC2, also set:

```bash
export AUTO_MODEL_SYNC=true
export S3_MODEL_BUCKET=your-bucket
export S3_MODEL_PREFIX=potato-models/
```

## How Latest Model Auto-Fetch Works

When `AUTO_MODEL_SYNC=true`:

1. Before prediction, app checks if sync interval has elapsed.
2. App lists objects from `s3://S3_MODEL_BUCKET/S3_MODEL_PREFIX`.
3. Latest model is selected by `LastModified`.
4. If newer than current loaded version, file is downloaded.
5. In-memory model is reloaded and used for current and next requests.

This avoids container rebuilds for every model update.

## Deployment Diagram (Mermaid)

```mermaid
flowchart LR
		U[User Browser] -->|Upload Leaf Image| ALB[Public Endpoint :80]
		ALB --> APP[FastAPI Container on EC2]
		APP --> UI[Web UI and Predict API]
		APP --> INF[Inference Service]
		INF --> MNT[/Mounted Model Path: /models/]

		subgraph AWS
			EC2[EC2 Host]
			S3[(S3 Model Bucket)]
		end

		APP -->|If AUTO_MODEL_SYNC=true| SYNC[S3 Model Sync Check]
		SYNC -->|List latest model| S3
		SYNC -->|Download newest model| MNT
		INF -->|Load or Reload model| MNT
		INF -->|Class + Confidence| APP
		APP -->|Prediction Result| U
```

## Common Notes

- On native Windows, TensorFlow runs on CPU for TF >= 2.11.
- Keep class order in inference aligned with training output order.
- If model file is missing, app health still runs but prediction will fail until model is available.
