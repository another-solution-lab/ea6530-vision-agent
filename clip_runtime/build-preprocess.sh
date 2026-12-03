#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -fPIC -shared -I/usr/local/include/opencv4 \
    preprocess.cpp -L/usr/local/lib -Wl,-rpath,/usr/local/lib \
    -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -o "libclip_preprocess.so.$$"
mv "libclip_preprocess.so.$$" libclip_preprocess.so
