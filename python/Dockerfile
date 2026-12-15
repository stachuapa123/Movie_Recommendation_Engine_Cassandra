FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # pure-Python cassandra-driver, no C compiler needed
    CASS_DRIVER_NO_CYTHON=1 \
    HF_HOME=/root/.cache/huggingface \
    KAGGLEHUB_CACHE=/data/kagglehub

WORKDIR /app

# CPU build of PyTorch by default (small image). The GPU override passes a CUDA index.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --index-url ${TORCH_INDEX} torch

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src

CMD ["python", "-m", "src.pipeline"]
