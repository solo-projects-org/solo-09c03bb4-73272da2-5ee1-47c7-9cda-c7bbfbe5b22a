#!/usr/bin/env bash
# 编译 C++ 后验聚合热路径为共享库（无需 Python 开发头，运行期经 ctypes 加载）。
# 产物：app/native/libctc_native.so
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${HERE}/libctc_native.so"
SRC="${HERE}/ctc_native.cpp"

CXX="${CXX:-g++}"
CXXFLAGS=(-O3 -std=c++17 -fPIC -fvisibility=hidden -Wall -Wextra -fno-math-errno)

# 静态链接 libstdc++/libgcc，降低运行镜像的 ABI 耦合
"${CXX}" "${CXXFLAGS[@]}" -shared "${SRC}" -o "${OUT}" \
    -Wl,-Bstatic -lstdc++ -lpthread -Wl,-Bdynamic -lm

echo "built ${OUT}"
