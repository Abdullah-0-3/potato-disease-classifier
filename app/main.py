import logging
import os
import base64
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.inference import InferenceService
from app.model_sync import S3ModelSync

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

MODEL_PATH = os.getenv("MODEL_PATH", "models/potato_disease_classifier.keras")
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}


def resolve_model_path() -> str:
    configured_path = Path(MODEL_PATH)
    if configured_path.exists():
        return str(configured_path)

    fallback_paths = [Path("models/v1.h5")]
    for candidate in fallback_paths:
        if candidate.exists():
            logging.warning("Configured model not found, using fallback model: %s", candidate)
            return str(candidate)

    return str(configured_path)


def to_data_url(image_bytes: bytes, content_type: str) -> str:
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{content_type};base64,{encoded}"

app = FastAPI(title="Potato Disease Classifier", version="1.0.0")
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")

inference_service = InferenceService(model_path=MODEL_PATH)
model_sync = S3ModelSync.from_env()


def refresh_model_if_needed() -> None:
    try:
        model_sync.maybe_refresh(inference_service)
    except Exception as exc:
        logging.warning("Model sync check failed: %s", exc)


@app.on_event("startup")
def startup_event() -> None:
    model_path = resolve_model_path()
    inference_service.set_model_path(model_path)
    inference_service.load(raise_if_missing=False)
    refresh_model_if_needed()


@app.get("/health")
def health_check() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "model_loaded": inference_service.model is not None,
        "model_path": str(inference_service.model_path),
        "auto_model_sync": model_sync.enabled,
    }


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": None,
            "error": None,
            "image_preview": None,
            "model_loaded": inference_service.model is not None,
            "model_path": str(inference_service.model_path),
        },
    )


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Only JPG and PNG images are supported")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        refresh_model_if_needed()
        if inference_service.model is None:
            inference_service.load(raise_if_missing=True)
        return inference_service.predict(image_bytes=image_bytes)
    except Exception as exc:
        logging.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc


@app.post("/predict-ui", response_class=HTMLResponse)
async def predict_ui(request: Request, file: UploadFile = File(...)) -> HTMLResponse:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": None,
                "error": "Only JPG and PNG images are supported",
                "image_preview": None,
                "model_loaded": inference_service.model is not None,
                "model_path": str(inference_service.model_path),
            },
            status_code=400,
        )

    image_bytes = await file.read()
    if not image_bytes:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": None,
                "error": "Uploaded file is empty",
                "image_preview": None,
                "model_loaded": inference_service.model is not None,
                "model_path": str(inference_service.model_path),
            },
            status_code=400,
        )

    image_preview = to_data_url(image_bytes, file.content_type)

    try:
        refresh_model_if_needed()
        if inference_service.model is None:
            inference_service.load(raise_if_missing=True)
        prediction = inference_service.predict(image_bytes=image_bytes)
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": prediction,
                "error": None,
                "image_preview": image_preview,
                "model_loaded": inference_service.model is not None,
                "model_path": str(inference_service.model_path),
            },
        )
    except Exception as exc:
        logging.exception("Prediction failed")
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": None,
                "error": f"Prediction error: {exc}",
                "image_preview": image_preview,
                "model_loaded": inference_service.model is not None,
                "model_path": str(inference_service.model_path),
            },
            status_code=500,
        )
