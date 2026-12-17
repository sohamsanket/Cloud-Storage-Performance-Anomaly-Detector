FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    useradd --create-home --uid 10001 monitor && chown monitor /app

USER monitor
RUN mkdir -p data/raw data/processed reports
COPY --chown=monitor src/ src/
COPY --chown=monitor data/raw/storage_metrics.csv data/raw/storage_metrics.csv
RUN python src/detect_anomalies.py

CMD ["python", "src/monitor.py"]
