#!/bin/bash

set -e 

python3 kernel_mas/flow/run_kernel_mas.py --config optimize_vllm_jenkins \
--kernel Triton_kernels/01-vector-add/01-vector-add-kernel.py \
--experiment "jenkins_add"

output_path=kernel_mas/outputs/jenkins_add/Triton_kernels/01-vector-add/01-vector-add-kernel_manager.cce

if [ ! -e "$output_path" ]; then
    echo "❌ test_add.sh failed!"
    exit 1
fi

echo "✅ test_add.sh passed!"
