#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
engine=${OPENGP_SOURCE:-../opengp_dis_libp2p}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
c++ -std=c++17 -ffunction-sections -fdata-sections -Wl,--gc-sections \
    -I"$engine/include" -I"$engine/vendor/ggml/include" -I"$engine/src" \
    tests/executor_contract.cpp "$engine/src/server/mini_json.cpp" \
    "$engine/src/server/tool_parser.cpp" "$engine/src/perception/prompt_template.cpp" \
    -o "$tmp/contract"
OPENGP_CONTRACT="$tmp/contract" python -m unittest discover -s tests -p test_executor.py -v
