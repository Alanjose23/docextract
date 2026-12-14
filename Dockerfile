# The demo app only: eval and dev dependencies stay out of the image.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /bin/uv

WORKDIR /srv
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --frozen --no-default-groups
COPY app app

RUN useradd --create-home demo && mkdir -p data && chown demo data
USER demo
ENV PATH="/srv/.venv/bin:$PATH"
EXPOSE 8000
# --proxy-headers: behind a load balancer, rate limits must key on the real client IP
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
