FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN groupadd --system transit && useradd --system --gid transit transit
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=transit:transit . .
RUN chown transit:transit /app
USER transit
EXPOSE 5000
HEALTHCHECK --start-period=60s --interval=30s --timeout=15s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/healthz', timeout=10)"
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--timeout", "90", "app:app"]
