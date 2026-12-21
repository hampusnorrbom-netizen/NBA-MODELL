FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY data/odds_input.csv ./seed/odds_input.csv
COPY data/nba_modell.db ./seed/nba_modell.db

RUN uv sync --frozen --no-dev

EXPOSE 8000

CMD ["sh", "-c", "mkdir -p /app/data && if [ ! -f /app/data/nba_modell.db ]; then cp /app/seed/nba_modell.db /app/data/nba_modell.db; fi && if [ ! -f /app/data/odds_input.csv ]; then cp /app/seed/odds_input.csv /app/data/odds_input.csv; fi && exec uv run uvicorn nba_modell.asgi:app --host 0.0.0.0 --port ${PORT:-8000}"]
