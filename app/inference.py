import io
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

LOGGER = logging.getLogger(__name__)

CLASS_NAMES: List[str] = [
    "Healthy",
    "Early Blight",
    "Late Blight",
]

IMAGE_SIZE = (256, 256)


class InferenceService:
    def __init__(self, model_path: str) -> None:
        self.model_path = Path(model_path)
        self.model = None

    def load(self, raise_if_missing: bool = True) -> bool:
        if not self.model_path.exists():
            message = f"Model file not found: {self.model_path}"
            if raise_if_missing:
                raise FileNotFoundError(message)
            LOGGER.warning(message)
            return False

        LOGGER.info("Loading model from %s", self.model_path)
        self.model = load_model(self.model_path)
        LOGGER.info("Model loaded successfully")
        return True

    def set_model_path(self, model_path: str) -> None:
        self.model_path = Path(model_path)
        self.model = None

    def predict(self, image_bytes: bytes) -> Dict[str, float | str]:
        if self.model is None:
            raise RuntimeError("Model is not loaded")

        image_array = self._prepare_image(image_bytes)
        probabilities = self.model.predict(image_array, verbose=0)[0]

        class_index = int(np.argmax(probabilities))
        confidence = float(probabilities[class_index])

        return {
            "class": CLASS_NAMES[class_index],
            "confidence": round(confidence, 4),
        }

    @staticmethod
    def _prepare_image(image_bytes: bytes) -> np.ndarray:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image = image.resize(IMAGE_SIZE)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_array = np.expand_dims(image_array, axis=0)
        return image_array
