FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install . && useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "--factory", "thetalab.api:app_factory", "--host", "0.0.0.0", "--port", "8000"]
