#!/usr/bin/env bash
# Installs what the app needs and fetches the model. Quick to re-run: it skips what is already done.
# Used when the codespace is created and every time it opens, so a half-finished setup repairs itself.
set -u
cd "$(dirname "$0")/.."
MODEL_URL=https://github.com/pravalikareddy3110/road-damage-detector/releases/download/v1.0/model.pth

if ! python -c "import flask, torch, torchvision, PIL" 2>/dev/null; then
  echo ">> Installing requirements (PyTorch is large: this takes a few minutes the first time)..."
  pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu || exit 1
fi

model_size() { stat -c %s model/model.pth 2>/dev/null || echo 0; }
if [ "$(model_size)" -lt 1000000 ]; then
  echo ">> Downloading the model..."
  (git lfs install && git lfs pull) >/dev/null 2>&1 || true
  if [ "$(model_size)" -lt 1000000 ]; then
    curl -fsSL -o model/model.pth "$MODEL_URL" || exit 1
  fi
fi
echo ">> Setup complete."
