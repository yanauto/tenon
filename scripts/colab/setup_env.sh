#!/usr/bin/env bash
# Idempotent Google Colab GPU environment bootstrap for Tenon.
# Env vars:
#   INSTALL_VLLM=none|stable|nightly (default: none)
#   INSTALL_FLA=1|0                  (default: 1)
set -euo pipefail

REPO_DIR=${1:-/content/tenon}
INSTALL_VLLM=${INSTALL_VLLM:-none}
INSTALL_FLA=${INSTALL_FLA:-1}

export TZ=Asia/Shanghai
export TOKENIZERS_PARALLELISM=false
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[tenon-setup] $(date '+%F %T %Z') GPU & disk:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 --version
df -h /content | tail -1
free -g | sed -n 2p

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q uv
fi

# Colab images preinstall torchao 0.10.0, which causes peft>=0.21 to crash on LoRA injection.
python3 -m pip uninstall -y -q torchao >/dev/null 2>&1 || true

echo "[tenon-setup] Installing core + Colab training/eval dependencies via uv..."
uv pip install --system --quiet \
  "transformers>=5.26.0" \
  "peft>=0.22.0" \
  "trl>=1.19.0" \
  "accelerate>=1.16.0" \
  "bitsandbytes>=0.50.2" \
  "safetensors>=0.8.0" \
  "huggingface-hub[hf_transfer]>=0.30.0" \
  "datasets>=5.2.0" \
  "tiktoken>=0.14.0" \
  "einops>=0.8.0" \
  "typer>=0.12.0" \
  "pydantic>=2.7.0" \
  "pyyaml>=6.0.1" \
  "httpx>=0.27.0" \
  "rich>=13.7.0" \
  "datasketch>=1.6.5" \
  "rank-bm25>=0.2.2" \
  "pytest>=9.0.0" \
  "pytest-asyncio>=0.24.0"

if [ "${INSTALL_VERIFIERS:-0}" = "1" ]; then
  uv pip install --system --quiet "semgrep>=1.188.0" "evalplus>=0.3.1"
fi

if [ "$INSTALL_FLA" = "1" ]; then
  # Install with --no-deps so flash-linear-attention cannot downgrade pinned transformers.
  # Skip causal-conv1d intentionally: Colab lacks prebuilt wheels and F.conv1d (k=4) is fast.
  echo "[tenon-setup] Attempting flash-linear-attention (Triton Gated DeltaNet kernels)..."
  uv pip install --system --quiet --no-deps "flash-linear-attention>=0.6.0" "fla-core>=0.6.0" 2>&1 | tail -n 5 \
    || echo "[tenon-setup] flash-linear-attention skipped (using PyTorch reference fallback)"
fi

if [ "$INSTALL_VLLM" = "stable" ]; then
  echo "[tenon-setup] Installing stable vLLM (Qwen3.8-27B)..."
  uv pip install --system --quiet "vllm>=0.34.0"
elif [ "$INSTALL_VLLM" = "nightly" ]; then
  # PyPI vllm 0.34.0 predates Qwen4-35B-A3B; nightly wheels include Qwen4Exp + SupportsLoRA.
  echo "[tenon-setup] Installing vLLM nightly wheel (Qwen4-35B-A3B + Qwen3.8-27B)..."
  uv pip install --system --quiet --pre "vllm" --extra-index-url "https://wheels.vllm.ai/nightly/" \
    || uv pip install --system --quiet --pre "vllm" --extra-index-url "https://wheels.vllm.ai/nightly/cu128"
  # Re-assert transformers>=5.26.0 in case vLLM wheel pins an older upper bound.
  uv pip install --system --quiet --no-deps "transformers>=5.26.0"
fi

if [ -f "$REPO_DIR/pyproject.toml" ]; then
  uv pip install --system --quiet --no-deps -e "$REPO_DIR"
fi

python3 - <<'PY'
import importlib
import torch, transformers, peft, trl, tiktoken, safetensors
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

info = {
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    "transformers": transformers.__version__,
    "peft": peft.__version__,
    "trl": trl.__version__,
    "tiktoken": tiktoken.__version__,
    "safetensors": safetensors.__version__,
    "qwen3_5": Qwen3_5ForCausalLM.__name__,
    "qwen4_moe": Qwen4MoeForCausalLM.__name__,
}
try:
    vllm = importlib.import_module("vllm")
    info["vllm"] = getattr(vllm, "__version__", "installed")
except Exception:
    info["vllm"] = "not_installed"
print("[tenon-setup] OK:", info)
PY
