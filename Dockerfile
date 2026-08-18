FROM node:22-bookworm-slim AS frontend
WORKDIR /app
COPY package.json package-lock.json* tsconfig.json ./
RUN npm install
COPY frontend ./frontend
RUN npm run build

FROM rust:1.93-bookworm AS webui-ffi
RUN git clone --depth 1 --branch v0.0.25 https://github.com/microsoft/webui.git /webui
WORKDIR /webui
RUN cargo build --package microsoft-webui-ffi --release

FROM python:3.11-slim-bookworm AS runtime
LABEL org.opencontainers.image.source="https://github.com/mohamedmansour/watermark-lab" \
      org.opencontainers.image.description="Local key-based statistical LLM text watermarking demo"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/huggingface \
    MODEL_NAME=distilgpt2 \
    MODEL_DEVICE=cpu \
    WEBUI_FFI_LIBRARY=/usr/local/lib/libwebui_ffi.so
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements*.txt ./
RUN pip install --no-cache-dir \
        --index-url https://packagefeedproxy.microsoft.io/pypi/simple/ \
        -r requirements-base.txt \
        "filelock>=3.13" "fsspec>=2023.5" "jinja2>=3.1" \
        "networkx>=2.5.1" "setuptools>=77" "sympy>=1.13.3" \
        "typing-extensions>=4.10" \
    && pip install --no-cache-dir --no-deps \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.7.1 \
    && pip check
COPY backend ./backend
COPY --from=frontend /app/frontend/dist ./frontend/dist
COPY --from=webui-ffi /webui/target/release/libwebui_ffi.so /usr/local/lib/libwebui_ffi.so
RUN python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; AutoTokenizer.from_pretrained('distilgpt2'); AutoModelForCausalLM.from_pretrained('distilgpt2')"
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
