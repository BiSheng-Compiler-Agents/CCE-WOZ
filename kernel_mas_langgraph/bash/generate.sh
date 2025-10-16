#!/bin/bash

if ! command -v python >/dev/null 2>&1; then
  echo "No python detected" >&2
  exit 1
else
    PYTHON=$(command -v python)
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT"

kernels=$(jq -r '.kernels[]' kernel_mas_langgraph/bash/tests.json)
config=$(jq -r '.config' kernel_mas_langgraph/bash/tests.json)
repeat=$(jq -r '.repeat' kernel_mas_langgraph/bash/tests.json)
metric=$(jq -r '.metric' kernel_mas_langgraph/bash/tests.json)
prohibited_kernels=$(jq -r '.prohibited_kernels[]' kernel_mas_langgraph/bash/tests.json)
experiment_raw=$(jq -r '.experiment' kernel_mas_langgraph/bash/tests.json)
dsl=$(jq -r '.dsl' kernel_mas_langgraph/bash/tests.json)
resume=$(jq -r '.resume' kernel_mas_langgraph/bash/tests.json)
ccec_path=$(jq -r '.ccec_path' kernel_mas_langgraph/bash/tests.json)
bishengir_path=$(jq -r '.bishengir_path' kernel_mas_langgraph/bash/tests.json)
export CCEC_PATH=$ccec_path
export BISHENGIR_PATH=$bishengir_path
if [[ $metric == "success" ]]; then
    echo "Using success rate as metric..."
elif [[ $metric == "pass" ]]; then
    echo "Using pass as metric..."
else
    echo "Unknown metric!" >&2
    exit 1
fi 

for kernel in $kernels; do
    dir="${kernel%/*}"
    kernel_name="${dir##*/}"
    for i in $(seq 0 $((repeat - 1))); do
        echo "Running kernel $kernel, Run number: $i..."
        experiment="$experiment_raw"_"$i"
        [[ -d "kernel_mas_langgraph/outputs/$experiment/" && $resume == false ]] && rm -r "kernel_mas_langgraph/outputs/$experiment/"
        if [[ $resume == false ]]; then
            python kernel_mas_langgraph/flow/run_kernel_mas.py --config $config --kernel_path $kernel --experiment $experiment --prohibited_kernels $prohibited_kernels --dsl $dsl
        else
            python kernel_mas_langgraph/flow/run_kernel_mas.py --config $config --kernel_path $kernel --experiment $experiment --prohibited_kernels $prohibited_kernels --dsl $dsl --resume
        fi
        if [[ $metric == "pass" ]]; then
            if  [ -e "kernel_mas_langgraph/outputs/$experiment/$dir/$kernel_name"_"kernel_optimizer_manager.cce" ] || \
                [ -e "kernel_mas_langgraph/outputs/$experiment/$dir/$kernel_name"_"kernel_optimizer_manager.py" ] || \
                [ -e "kernel_mas_langgraph/outputs/$experiment/$dir/$kernel_name"_"kernel_optimizer.cce" ] || \
                [ -e "kernel_mas_langgraph/outputs/$experiment/$dir/$kernel_name"_"kernel_optimizer.py" ]; then
                echo "Congratulations! Translating $kernel_name was successfull."
                break
            fi
        fi 
        echo "Running kernel $kernel in run $i successfully completed."       
    done
done

