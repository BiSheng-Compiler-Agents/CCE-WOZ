#!/bin/bash

set -e

sock="$HOME/vllm.socket"
export API_URL="${sock//\//%2F}"
rm $sock

# Serve vLLM Model
CUDA_VISIBLE_DEVICES=$GPU_IDS vllm serve $TLLM_MODEL_PATH/Qwen2.5-Coder-32B-Instruct/ \
--dtype=auto --tensor-parallel-size 2 --gpu-memory-utilization 0.9 --max-model-len 130000 \
--uds $sock --quantization bitsandbytes --max-num-seqs 1 & # run in background

SERVER_PID=$!

count=0
sleep_time=10
while ! nc -zU $sock 2>/dev/null; do
    if (( count == 3600 )); then
        echo "❌ Server did not start within an hour!"
        exit 1 
    fi
    echo "Waiting for server..."
    sleep $sleep_time
    count=$((count + sleep_time))
done

failed=0
for test_file in kernel_mas/tests/*.sh; do
    echo "Running $test_file..."
    output=$("$test_file" 2>&1) || {
        echo "❌ $test_file failed!"
        echo "$output"
        failed=1
    }
done

if [ $failed -eq 1 ]; then
    kill $SERVER_PID 
    exit 1 
fi

kill $SERVER_PID 
echo "✅ All tests passed"
