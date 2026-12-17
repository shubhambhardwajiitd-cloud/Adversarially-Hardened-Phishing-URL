# CPU inference image: ~1 GB with CPU-only torch.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

COPY config.py .
COPY src/ src/
COPY artifacts/stage1.pt artifacts/stage2.pt artifacts/
# Tranco top-1M powers the domain_in_tranco feature. Without it the model
# loses its reputation signal, so the build fetches it (or COPY your own).
RUN python -m src.data.fetch_tranco

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://localhost:8000/ready').status != 200)"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
