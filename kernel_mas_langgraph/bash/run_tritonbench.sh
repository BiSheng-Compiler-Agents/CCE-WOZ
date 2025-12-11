#!/bin/bash

if ! command -v python >/dev/null 2>&1; then
  echo "No python detected" >&2
  exit 1
else
    PYTHON=$(command -v python)
fi

export CCEC_PATH="$HOME/llvm-project/build/bin"
config="optimize_vllm_fsm"
metadata="kernel_mas_langgraph/datasets/TritonBench_G_v1/kernels.json"
repeat=4 # pass@4
declare -A DIFFICULTIES
DIFFICULTIES=(
    ["difficulty_2"]=1
)

if [[ -e "$metadata" ]]; then
    echo "Found the metadata file!"
else
    echo "Error: Metadata file could not be found! Make sure to run prepare_tritonbench.py before running this script." >&2
    exit 1
fi

keys=($(jq -r 'keys[]' "$metadata"))
for key in "${keys[@]}"; do
    if [[ -n "${DIFFICULTIES[$key]}" ]]; then
        kernels=$(jq -r --arg k "$key" '.[$k][]' "$metadata")
        for kernel in $kernels; do
            dir="${kernel%/*}"
            kernel_name="${dir##*/}"
            count=0
            while [ $count -lt $repeat ]; do
                echo "Running kernel $kernel, Run number: $count..."
                experiment="$kernel_name"_"$count"
                [ -d "kernel_mas_langgraph/outputs/$experiment/" ] && rm -r "kernel_mas_langgraph/outputs/$experiment/"
                python kernel_mas_langgraph/flow/run_kernel_mas.py --config $config --kernel_path $kernel --experiment $experiment 
                echo "Running kernel $kernel in run $count successfully completed."   
                if [ -e "kernel_mas_langgraph/outputs/$experiment/$dir/$kernel_name"_"kernel_optimizer_manager.cce" ]; then
                    echo "Congratulations! Translating $kernel_name was successfull."
                    break
                fi
                ((count++))    
            done
        done
    fi
done


