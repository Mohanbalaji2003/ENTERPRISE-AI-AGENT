FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agentnet ./agentnet
COPY sql ./sql
COPY scripts ./scripts
COPY pyproject.toml README.md .env.example ./

EXPOSE 8000

CMD ["sh", "-c", "uvicorn agentnet.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
