FROM python:3.12-slim AS build
COPY requirements.txt .
RUN pip install --no-cache-dir --only-binary=:all: --prefix=/install -r requirements.txt

FROM python:3.12-slim
# pip is not needed at runtime and would show up in the SBOM.
RUN pip uninstall -y pip && useradd --system --uid 10001 app
COPY --from=build /install /usr/local
WORKDIR /srv
# Weights come from Hugging Face, pinned to a commit and verified by checksum.
# The target directory must already exist: ADD would create it with mode 444 too.
ADD --chmod=444 --checksum=sha256:5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd \
    https://huggingface.co/onnxmodelzoo/mnist-12/resolve/1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5/mnist-12.onnx \
    /srv/mnist-12.onnx
COPY app ./app

ARG SERVER_VERSION=dev
# One BLAS thread per process: parallelism comes from the workers.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    SERVER_VERSION=$SERVER_VERSION \
    PORT=8080 \
    WEB_CONCURRENCY=4

USER 10001
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s CMD \
    ["python", "-c", "import os, urllib.request as r; r.urlopen(f\"http://127.0.0.1:{os.environ['PORT']}/v2/health/ready\", timeout=2)"]
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port $PORT --no-access-log --timeout-keep-alive 65"]
