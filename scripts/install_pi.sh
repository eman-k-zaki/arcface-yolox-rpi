#!/usr/bin/env bash
# One-command setup for a Raspberry Pi (Raspberry Pi OS 64-bit, Bookworm or newer).
# Installs packages, fetches ONNX Runtime, assembles/verifies the models, builds the program and runs a self-test.
# Safe to run again: every step is skipped when it is already done.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
ORT_VER="1.24.4"
chmod +x scripts/*.sh 2>/dev/null || true     # execute bit can be lost when files travel through Windows/zip

say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33mWARNING: %s\033[0m\n' "$*" >&2; }
die()  { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
trap 'printf "\n\033[1;31mSetup stopped (line %s). Read the message above, fix it, then run: bash scripts/install_pi.sh again.\033[0m\n" "$LINENO" >&2' ERR

# ---------------------------------------------------------------- 1. platform
ARCH="$(uname -m)"
case "$ARCH" in
  aarch64|arm64) ORT_ARCH="aarch64" ;;
  x86_64)        ORT_ARCH="x64"; warn "This is a PC (x86_64), not a Pi. Continuing - handy for testing." ;;
  armv7l|armv6l) die "32-bit Raspberry Pi OS detected ($ARCH). ONNX Runtime has no 32-bit build. Re-flash 'Raspberry Pi OS (64-bit)'." ;;
  *)             die "Unsupported CPU architecture: $ARCH" ;;
esac
say "Platform: $ARCH  ($(tr -d '\0' </proc/device-tree/model 2>/dev/null || echo 'unknown board'))"

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  command -v sudo >/dev/null 2>&1 || die "Run as root or install sudo."
  SUDO="sudo"
fi

# ---------------------------------------------------------------- 2. packages
say "Installing system packages (needs internet)"
$SUDO apt-get update || warn "apt-get update reported problems (often an unrelated third-party repo) - continuing."
$SUDO apt-get install -y build-essential cmake pkg-config libopencv-dev curl ca-certificates unzip v4l-utils \
  || die "Could not install the build packages."
# Pi camera tools (CSI camera module). Name changed between OS releases; failure is not fatal (USB webcams still work).
if ! command -v rpicam-vid >/dev/null 2>&1 && ! command -v libcamera-vid >/dev/null 2>&1; then
  $SUDO apt-get install -y rpicam-apps 2>/dev/null || $SUDO apt-get install -y libcamera-apps 2>/dev/null \
    || warn "Could not install rpicam-apps. Only needed for the Pi camera module (not for USB webcams)."
fi

# ---------------------------------------------------------------- 3. ONNX Runtime
ORT_NAME="onnxruntime-linux-${ORT_ARCH}-${ORT_VER}"
ORT_DIR="$ROOT/third_party/$ORT_NAME"
if [ -f "$ORT_DIR/lib/libonnxruntime.so" ]; then
  say "ONNX Runtime $ORT_VER already present"
else
  say "Downloading ONNX Runtime $ORT_VER ($ORT_ARCH)"
  mkdir -p third_party
  rm -rf "$ORT_DIR" "third_party/$ORT_NAME.tgz"
  curl -fL --retry 3 --retry-delay 3 -o "third_party/$ORT_NAME.tgz" \
    "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/${ORT_NAME}.tgz" \
    || die "Could not download ONNX Runtime. Check internet access to github.com."
  tar -xzf "third_party/$ORT_NAME.tgz" -C third_party
  rm -f "third_party/$ORT_NAME.tgz"
  [ -f "$ORT_DIR/lib/libonnxruntime.so" ] || die "ONNX Runtime archive looks wrong (lib/libonnxruntime.so missing)."
fi

# ---------------------------------------------------------------- 4. models
say "Preparing models"
if [ ! -f models/w600k_r50.onnx ]; then
  if ls models/w600k_r50.onnx.part* >/dev/null 2>&1; then
    cat models/w600k_r50.onnx.part* > models/w600k_r50.onnx
  fi
fi
if ! sha256sum --quiet -c models/SHA256SUMS 2>/dev/null; then
  warn "Some model files are missing or damaged - trying the online fallback."
  rm -f models/w600k_r50.onnx
  ./scripts/get_models.sh
fi
sha256sum -c models/SHA256SUMS | sed 's/^/   /'

# ---------------------------------------------------------------- 5. build
say "Building (a few minutes on a Pi)"
MEM_KB="$(awk '/MemTotal/ {print $2}' /proc/meminfo)"
JOBS="$(nproc)"
[ "$MEM_KB" -lt 1500000 ] && JOBS=1
[ "$MEM_KB" -ge 1500000 ] && [ "$JOBS" -gt 3 ] && JOBS=3     # keeps small boards from running out of RAM
cmake -S . -B build -DORT_DIR="$ORT_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$JOBS"
[ -x build/arcface_live ] || die "Build finished but build/arcface_live is missing."

# ---------------------------------------------------------------- 6. self-test (no camera needed)
say "Self-test: loading every model and timing it"
./build/arcface_live --selftest || die "Self-test failed. Send the output above to the developer."

# ---------------------------------------------------------------- 7. camera check (informational)
say "Camera check (up to 25 s)"
if timeout 25 ./build/arcface_live --camera-test; then
  CAM_OK=1
else
  CAM_OK=0
  warn "No working camera found. Connect it and run: ./scripts/check_camera.sh"
fi

printf '\n\033[1;32mDONE.\033[0m\n'
cat <<'MSG'
  Run with a monitor attached :  ./scripts/run.sh
  Run over SSH (no monitor)   :  ./scripts/run.sh --no-window
  Camera problems             :  ./scripts/check_camera.sh
  All options                 :  ./scripts/run.sh --help
MSG
