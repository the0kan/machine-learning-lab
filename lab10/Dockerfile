FROM python:3.11-slim
WORKDIR /app
COPY lab10/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home service && mkdir -p lab10/logs && chown service lab10/logs
COPY lab07/src/models.py lab07/src/
COPY lab08/artifacts/baseline.pt lab08/artifacts/
COPY lab10/src lab10/src
COPY lab10/fixtures/reference.npy lab10/fixtures/
USER service
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=4s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python","-m","uvicorn","lab10.src.app:app","--host","0.0.0.0","--port","8000"]
