#!/usr/bin/env bash
# Starts the attendance program from the project folder (so models/, face_gallery.bin and the CSV/Excel files are found).
cd "$(dirname "$0")/.."
[ -x build/arcface_live ] || { echo "Not built yet. Run first:  bash scripts/install_pi.sh"; exit 1; }
exec ./build/arcface_live "$@"
