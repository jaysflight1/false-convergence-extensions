# The default base mirrors the clean collection's PyTorch/CUDA toolchain.
# Override PYTORCH_IMAGE only when the target cluster cannot run CUDA 13.0;
# any override must receive a distinct experiment ID and be documented.
ARG PYTORCH_IMAGE=pytorch/pytorch:2.11.0-cuda13.0-cudnn9-runtime
FROM ${PYTORCH_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/src \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace
COPY requirements /workspace/requirements
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements/analysis.txt

COPY pyproject.toml /workspace/pyproject.toml
COPY src /workspace/src
COPY configs /workspace/configs
COPY cluster /workspace/cluster
RUN python -m pip install --no-deps .

ENTRYPOINT ["python", "-m", "false_convergence.cli"]
