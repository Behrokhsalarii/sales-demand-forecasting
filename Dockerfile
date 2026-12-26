FROM python:3.12-slim

WORKDIR /app

# Runtime deps first (layer caching); the forecasting service only needs
# the package + the trained artefact, not the raw competition data.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY models/forecast_model.joblib ./models/forecast_model.joblib
COPY pyproject.toml ./

ENV PYTHONPATH=/app/src \
    FORECAST_MODEL_PATH=/app/models/forecast_model.joblib \
    PYTHONUNBUFFERED=1

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "salesforecast.api:app", "--host", "0.0.0.0", "--port", "8000"]
