# glibc-based image so that official PyTorch wheels are available.
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

COPY . /workspace

# Pre-warm the persistent uv environment used by run.py, including CPU PyTorch.
ENV TOPOLAB_VENV=/opt/topolab-venv
RUN uv venv --python 3.12 /opt/topolab-venv \
    && uv pip install --python /opt/topolab-venv/bin/python -r requirements.txt \
    && uv pip install --python /opt/topolab-venv/bin/python "torch>=2.5" \
         --index-url https://download.pytorch.org/whl/cpu \
         --extra-index-url https://pypi.org/simple \
         --index-strategy unsafe-best-match \
    && uv pip install --python /opt/topolab-venv/bin/python "ripser>=0.6,<1"

EXPOSE 8000

CMD ["python3", "run.py", "--host", "0.0.0.0", "--no-browser"]
