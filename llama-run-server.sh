#!/bin/bash

set -eu

: ${MODEL:=models/ggml-org_gemma-3n-E4B-it-GGUF_gemma-3n-E4B-it-Q8_0.gguf}
: ${CONTEXT:=0} # Model default

CUDAENV=~/bin/cuda.env
source $CUDAENV

cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=ON
cmake --build build --config Release -j8

# - Download model at: ~/.cache/llama.cpp
# ./build/bin/llama-cli -hf ggml-org/gemma-3n-E4B-it-GGUF:Q8_0
#
# (More models at: https://huggingface.co/ggml-org)
#
# Example to run:
# env MODEL=../Ternary-Bonsai-27B-Q2_g64.gguf GPU_LAYERS=25 ./llama-run-server.sh --cpu-moe
# Ternary-Bonsai with MTP:
# env MODEL=../Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf CONTEXT=$((32 * 1024)) ./llama-run-server.sh --spec-type draft-mtp

# - Chat:
# ./build/bin/llama-cli -m models/ggml-org_gemma-3n-E4B-it-GGUF_gemma-3n-E4B-it-Q8_0.gguf -ngl 9999 --color --multiline-input
# - Server:
./build/bin/llama-server --model $MODEL --ctx-size $CONTEXT $@
