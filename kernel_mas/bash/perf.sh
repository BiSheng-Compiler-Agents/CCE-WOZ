#!/bin/bash

if ! command -v python >/dev/null 2>&1; then
  echo "No python detected" >&2
  exit 1
else
    PYTHON=$(command -v python)
fi
experiments=()
while true; do
    read -p "Enter the experiment name (Press Enter without typing to when you are done): " experiment
    if [ -z $experiment ]; then
        break
    fi
    experiments+=("$experiment")
done
start=10000 
step=10000 
stop=50000
size=$(seq $start $step $stop)
for exp in ${experiments[@]}; do
    python kernel_mas/flow/run_perf.py --experiment $exp --dataset-size $size
done
all_df=kernel_mas/outputs/perf_df_all.csv
for i in ${!experiments[@]}; do
    if [ $i -eq "0" ]; then
        cat kernel_mas/outputs/${experiments[i]}/perf_df.csv > $all_df
    else
        cat kernel_mas/outputs/${experiments[i]}/perf_df.csv | sed '1d' >> $all_df  
    fi
done 

