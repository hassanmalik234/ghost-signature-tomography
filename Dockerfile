FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements-web.txt /app/requirements-web.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements-web.txt

COPY --chown=user:user ghost /app/ghost
COPY --chown=user:user web /app/web
COPY --chown=user:user artifacts /app/artifacts
COPY --chown=user:user vault /app/vault
COPY --chown=user:user web_app.py /app/web_app.py

RUN mkdir -p /app/vault && chown -R user:user /app/vault

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH"

EXPOSE 7860

CMD ["sh", "-c", "uvicorn web_app:app --host 0.0.0.0 --port ${PORT:-7860}"]
