#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -O3 -shared -fPIC yolo26_ops.cpp -o libyolo26_ops.so \
  -I/usr/local/include/opencv4 -L/usr/local/lib \
  -lopencv_core -lopencv_imgcodecs -lopencv_imgproc
ls -lh libyolo26_ops.so
