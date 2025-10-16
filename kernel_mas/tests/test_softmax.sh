#!/bin/bash

set -e 

python3 kernel_mas/flow/run_kernel_mas.py --config optimize_vllm_jenkins \
--kernel Triton_kernels/02-fused-softmax/02-fused-softmax.py \
--experiment "jenkins_softmax"

output_path=kernel_mas/outputs/jenkins_softmax/Triton_kernels/02-fused-softmax/02-fused-softmax_manager.cce

if [ ! -e "$output_path" ]; then
    echo "❌ test_softmax.sh failed!"
    exit 1
fi

echo "✅ test_softmax.sh passed!"
