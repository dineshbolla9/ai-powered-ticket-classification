# syntax=docker/dockerfile:1
# Stage 1: download the dataset (checksum verified) and train the classic models.
# The transformer experiments are not part of the image (they need PyTorch and were not selected).
FROM python:3.13-slim AS train
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PYTHONWARNINGS=ignore
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e . \
 && ticketclf download && ticketclf prepare && ticketclf train --no-transformer --no-mlflow

# Stage 2: serving image with the trained bundle and evaluation reports, no training data.
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONWARNINGS=ignore
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e .
COPY app ./app
COPY --from=train /app/models ./models
COPY --from=train /app/reports ./reports
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8000 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "ticketclf.api:app", "--host", "0.0.0.0", "--port", "8000"]
