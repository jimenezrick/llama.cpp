#!/bin/bash

set -eu

DIR=$(cd $(dirname $0); pwd)

: ${MODEL:=ggml-org/gemma-4-E4B-it-GGUF:Q8_0}
: ${CONTEXT:=0} # Model default

CUDAENV=~/bin/cuda.env
source $CUDAENV

cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j8

arg=${1:-gemma-4}
shift || true
case $arg in
    nemochonk)
        # See: https://unsloth.ai/docs/models/mistral-5-nemochonk
        export LLAMA_CACHE="$DIR/../unsloth"
        ./build/bin/llama-server \
            --ctx-size $((128 * 1024)) \
            --spec-type draft-mtp --spec-draft-n-max 2 \
            --cpu-moe \
            --moe-cache-mib $((2 * 1024)) \
            --cache-type-k q8_0 --cache-type-v q8_0 \
            --ubatch-size 2048 \
            --no-mmproj \
            -hf unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q4_K_XL \
            --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
            --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 \
            $@
        ;;
    inkling)
        # See: https://unsloth.ai/docs/models/inkling-2-mini
        export LLAMA_CACHE="$DIR/../unsloth"
        ./build/bin/llama-server \
            --ctx-size $((64 * 1024)) \
            -ngl 99 -ot "blk\.([0-5]|1[89]|2[0-3])\.ffn_.*_exps=CPU" \
            --cache-type-k q8_0 --cache-type-v q8_0 \
            --ubatch-size 2048 \ # Halve to fit more context
            --no-mmproj \
            -hf unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS \
            --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
            $@
        ;;
    qwen4)
        # See: https://unsloth.ai/docs/models/qwen4#run-qwen4-in-llama-cpp
        export LLAMA_CACHE="$DIR/../unsloth"
        ./build/bin/llama-server \
            --ctx-size $((128 * 1024)) \
            --spec-type draft-mtp --spec-draft-n-max 2 \
            --cpu-moe \
            --moe-cache-mib $((2 * 1024)) \
            --cache-type-k q8_0 --cache-type-v q8_0 \
            --ubatch-size 2048 \
            --no-mmproj \
            -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL \
            --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
            --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
            $@
        ;;
    gemma-4-12b)
        # See: https://unsloth.ai/docs/models/gemma-4#llama.cpp-guide
        export LLAMA_CACHE="$DIR/../unsloth"
        ./build/bin/llama-server \
            --ctx-size $((128 * 1024)) \
            --spec-type draft-mtp --spec-draft-n-max 2 \
            --no-mmproj \
            -hf unsloth/gemma-4-12b-it-GGUF:UD-Q4_K_XL \
            --temp 1.0 \
            --top-p 0.95 \
            --top-k 64 \
            $@
        ;;
    gemma-4)
        export LLAMA_CACHE="$DIR/../ggml-org"
        ./build/bin/llama-server \
            --ctx-size $CONTEXT \
            --spec-type draft-mtp --spec-draft-n-max 2 \
            --no-mmproj \
            -hf $MODEL \
            $@
        ;;
    -h)
        echo "Usage: $0 {qwen4|gemma-4|gemma-4-12b} [args...]"
        ;;
    *)
        echo "Error: unknown model $arg" >&2
        exit 1
        ;;
esac
