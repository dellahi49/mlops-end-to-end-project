# Dockerfile sécurisé — Cours 8 (TP 5, p. 16) & Cours 10 (TP 7, p. 9)
# - Image de base minimale et maintenue
# - Utilisateur non-root (appuser)
# - Aucun secret embarqué dans les couches Docker
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser params.yaml ./params.yaml

# Répertoire pour les artefacts locaux/MLflow si exécuté en conteneur mlflow
RUN mkdir -p /mlflow /mlartifacts && chown -R appuser:appuser /mlflow /mlartifacts

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
