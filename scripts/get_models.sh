#!/usr/bin/env bash
# Fallback model download (used by install_pi.sh only when the files in models/ are missing or damaged).
# Fetches InsightFace buffalo_l (det_10g.onnx + w600k_r50.onnx) and YOLOX-Nano, then verifies SHA-256.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

need_face=0
for f in det_10g.onnx w600k_r50.onnx; do [ -f "models/$f" ] || need_face=1; done
if [ "$need_face" = 1 ]; then
  SRC="$HOME/.insightface/models/buffalo_l"
  if [ -f "$SRC/det_10g.onnx" ] && [ -f "$SRC/w600k_r50.onnx" ]; then
    cp -v "$SRC/det_10g.onnx" "$SRC/w600k_r50.onnx" models/
  else
    echo "Downloading buffalo_l.zip (~280 MB)..."
    curl -fL --retry 3 --retry-delay 3 -o "$tmp/buffalo_l.zip" \
      https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
    unzip -o -j "$tmp/buffalo_l.zip" det_10g.onnx w600k_r50.onnx -d models
  fi
fi
if [ ! -f models/yolox_nano.onnx ]; then
  echo "Downloading YOLOX-Nano..."
  curl -fL --retry 3 --retry-delay 3 -o models/yolox_nano.onnx \
    https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
fi
sha256sum -c models/SHA256SUMS
