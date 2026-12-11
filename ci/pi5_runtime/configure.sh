#!/bin/sh
# Native dependency acquisition and patching belong to the selected CMake project.
# This stage runs in a credentialless container with restricted public egress.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
test "$(uname -m)" = aarch64
cmake -S "$root/source/yolo26-raspberry-pi-5/src/runtime" -B /work/runtime \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_ASM_COMPILER=gcc-14 -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  '-DCMAKE_INSTALL_RPATH=$ORIGIN/../runtime/lib'
