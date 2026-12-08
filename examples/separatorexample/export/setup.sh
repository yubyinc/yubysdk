#!/bin/sh
# Creates the two Python 3.12 environments of the exporter next to this script, with the exact package versions the shipped models
# were made with (the Core ML / ONNX converters and the LiteRT converter need different PyTorch versions):
#   .venv-convert  Core ML and ONNX (torch 2.7.0, coremltools 9.0, onnxruntime 1.32.0)
#   .venv-litert   LiteRT (torch 2.14.1, litert-torch 0.10.0, ai-edge-litert 2.3.0)
# Needs uv (https://docs.astral.sh/uv/), which also downloads Python 3.12 if it is missing. macOS (Apple silicon) or Linux (x86-64).
set -e
cd "$(dirname "$0")"
command -v uv >/dev/null 2>&1 || { echo "uv not found: install it from https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
for env in convert litert; do
    uv venv --python 3.12 ".venv-$env"
    if [ "$(uname -s)" = Linux ]; then
        # PyTorch's own CPU-only Linux builds: the PyPI ones pull in several GB of CUDA libraries
        uv pip install --python ".venv-$env/bin/python" --no-deps --index-strategy unsafe-best-match \
            --extra-index-url https://download.pytorch.org/whl/cpu -r "requirements-$env.txt"
    else
        uv pip install --python ".venv-$env/bin/python" --no-deps -r "requirements-$env.txt"
    fi
done
echo "Ready: python3 export_htdemucs.py <model.th> --out <folder>"
