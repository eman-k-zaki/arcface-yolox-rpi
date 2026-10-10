#!/usr/bin/env bash
# Shows what cameras the Pi can see and tests the one the program will use.
cd "$(dirname "$0")/.."
echo "== Pi camera module (CSI) =="
if   command -v rpicam-hello    >/dev/null 2>&1; then rpicam-hello --list-cameras 2>&1 | head -20
elif command -v libcamera-hello >/dev/null 2>&1; then libcamera-hello --list-cameras 2>&1 | head -20
else echo "rpicam-apps not installed (sudo apt install rpicam-apps)"; fi
echo; echo "== USB / V4L2 devices =="
command -v v4l2-ctl >/dev/null 2>&1 && v4l2-ctl --list-devices 2>&1 | head -30 || ls /dev/video* 2>&1
echo; echo "== Program camera test =="
[ -x build/arcface_live ] || { echo "Not built yet. Run first:  bash scripts/install_pi.sh"; exit 1; }
./build/arcface_live --camera-test "$@" && echo "The picture was saved to /tmp/camera_test.jpg"
