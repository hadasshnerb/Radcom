FROM python:3.11-slim

WORKDIR /app

# system deps for pandas/scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY radcom_ml ./radcom_ml
COPY app ./app
# Copy all model files from models directory
COPY models ./models

ENV PYTHONPATH=/app
EXPOSE 8000 8501

# Default: run API. Streamlit runs via docker-compose.
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
