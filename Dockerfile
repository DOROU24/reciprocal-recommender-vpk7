FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && adduser --system --group --no-create-home --uid 10001 api

COPY app/ app/
COPY config/ config/
COPY migrations/ migrations/
COPY alembic.ini ./

USER api
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
