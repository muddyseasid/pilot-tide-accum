FROM python:3.11-slim

WORKDIR /app

COPY src /app/src
COPY tests /app/tests
COPY docs /app/docs
COPY pyproject.toml /app/pyproject.toml
COPY README.md /app/README.md

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["python3", "-m", "pilot_tide_accum.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
