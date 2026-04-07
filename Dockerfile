FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app ./app

EXPOSE 8000

# Model is mounted at runtime (not baked into image).
ENV MODEL_PATH=/models/v1.h5

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
