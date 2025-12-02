#!/bin/bash

if ! command -v python >/dev/null 2>&1; then
  echo "No python detected" >&2
  exit 1
else
    PYTHON=$(command -v python)
fi
read -p "Enter the experiment name: " experiment
read -p "Enter the json config file name: " config
kernels=$(cat kernel_mas_langgraph/bash/kernels.txt)
for kernel in ${kernels[@]}; do
    echo "Running kernel $kernel..."
    python kernel_mas_langgraph/flow/run_kernel_mas.py --config $config --kernel_path $kernel --experiment $experiment
    echo "Running kernel $kernel successfully completed."        
done

