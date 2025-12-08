#!/bin/bash

if ! command -v python >/dev/null 2>&1; then
  echo "No python detected" >&2
  exit 1
else
    PYTHON=$(command -v python)
fi
kernels=$(jq -r '.kernels[]' kernel_mas_langgraph/bash/tests.json)
config=$(jq -r '.config' kernel_mas_langgraph/bash/tests.json)
repeat=$(jq -r '.repeat' kernel_mas_langgraph/bash/tests.json)
experiment_raw=$(jq -r '.experiment' kernel_mas_langgraph/bash/tests.json)

for kernel in ${kernels[@]}; do
    for i in $(seq 1 $repeat); do
        echo "Running kernel $kernel, Run number: $i..."
        experiment="$experiment_raw"_"$i"
        python kernel_mas_langgraph/flow/run_kernel_mas.py --config $config --kernel_path $kernel --experiment $experiment
        echo "Running kernel $kernel in run $i successfully completed."       
    done
done

