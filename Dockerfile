FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY data ./data

# Shell form so $PORT is expanded at runtime (CONTRACT.md 3.2).
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
