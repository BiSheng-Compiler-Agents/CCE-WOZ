# Multi-Agent System CCE Kernel Generation

Multi-Agent System CCE Kernel Generation is a tool to translate Triton kernels to cce kernels and optimize them. 

## Installation

Run the following:
```
pip install -r kernel_mas/requirements.txt
```

## Usage 
### Dataset structure

The kernels that you want to translate should have the following structure:

```text
kernel_mas/
├── datasets/
    ├── kernel_name1/
    │    ├── input_data
    │    ├── golden_data
    │    ├── kernel_name1.py
    │    ├── kernel_name1-kernel.py
    │    └── kernel_name1-host.cpp
    ├── kernel_name2/
    │    ├── input_data
    │    ├── golden_data
    │    ├── kernel_name2.py
    │    ├── kernel_name2-kernel.py
    │    └── kernel_name2-host.cpp
```

In this structure, `input_data` folder should contain all the array inputs to the kernel and `golden_data` folder should contain the expected output of the kernel. These folders are created by running `kernel_name1.py` which is the Triton kernel host script. These data will be used by the cce kernel host script, `kernel_name1-host.cpp`, to validate the results of the generated cce kernel by the tool. Note that, the cce kernel host script **MUST** have a `host` in its name. 

Finally, the `kernel_name1-kernel.py` **MUST ONLY** include the Triton kernel you want to translate. This will be the input to the tool to translate. 

### Kernel generation

To generate cce kernels, first you must serve the model you want to use.

For ollama models, you can use the following command:

```
CUDA_VISIBLE_DEVICES=0,1 OLLAMA_MODELS="/opt/ollama/share/.ollama/models/" OLLAMA_HOST="127.0.0.1:11435" OLLAMA_KEEP_ALIVE="-1" OLLAMA_NOHISTORY=1 ollama serve
```

For vllm models, you can use the following command with A100 GPUs:

```
CUDA_VISIBLE_DEVICES=2,3 vllm serve /home/s00929845/base_llm_models/Qwen3-Coder-30B-A3B-Instruct/ --dtype=auto --tensor-parallel-size 2 --gpu-memory-utilization 0.9 --max-model-len 262000 --port 3261 --quantization bitsandbytes --max-num-seqs 2 --enable-auto-tool-choice --tool-call-parser qwen3_coder --uvicorn-log-level debug
```

with V100 GPUs, use the following:

```
CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 vllm serve /nfs/ptlaby33/home/j84389114/LLM_ZOO_V100/Qwen2.5-32B-Instruct-AWQ/ --dtype=auto --tensor-parallel-size 2 --gpu-memory-utilization 0.7 --max-model-len 32000 --port 3260
```

Second, you can run the tool by either putting the relative path of the Triton kernels in `kernel_mas/bash/kernels.txt` e.g., `kernel_name1/kernel_name1-kernel.py` and running the following command:

```
./kernel_mas/bash/generate.sh
```

or by running the python script directly and providing the required arguments:

```
python kernel_mas/flow/run_kernel_mas.py --config config_file_name --kernel kernel_relative_path --experiment experiment_name
```

The generated cce kernels will be in the following directory:

```text
kernel_mas/
├── outputs/
    ├── experiment_name/
        ├── kernel_name1/
        │    ├── kernel_name1-kernel.cce
        ├── kernel_name2/
        │    ├── kernel_name2-kernel.cce
```

The log of the experiments will be in the following directory:

```text
kernel_mas/
├── logs/
    ├── experiment_name/
        ├── kernel_name1/
        │    ├── log.txt
        ├── kernel_name2/
        │    ├── log.txt
```


### Performance monitoring

Similar to kernel generation, you can run performance monitoring either by the following

```
./kernel_mas/bash/perf.sh
```

or: 

```
python kerne_mas/flow/run_perf.py --experiment experiment_name
```

The `experiment_name` should be the same as the one used during kernel generation. 

The outputs will be saved in `perf_df.csv` in the following directory:

```text
kernel_mas/
├── outputs/
    ├── experiment_name/
        ├── kernel_name1/
        │    ├── kernel_name1-kernel.cce
        ├── kernel_name2/
        │    ├── kernel_name2-kernel.cce
        └── perf_df.csv
```

You can concatenate the results of multiple experiments into one csv file by providing experiments' name when running the bash file. In this case, the cocnatenated results will be saved in `perf_df_all.csv` in the following directory:

```text
kernel_mas/
├── outputs/
    ├── experiment_name1/
    │    ├── kernel_name1/
    │    │    ├── kernel_name1-kernel.cce
    │    ├── kernel_name2/
    │    │    ├── kernel_name2-kernel.cce
    │    └── perf_df.csv
    ├── experiment_name2/
    │    ├── kernel_name1/
    │    │    ├── kernel_name1-kernel.cce
    │    ├── kernel_name2/
    │    │    ├── kernel_name2-kernel.cce
    │    └── perf_df.csv
    └── perf_df_all.csv
```

### Inspecting Agents with OpenTelemetry

To monitor and analyze agent runs, we integrate **OpenTelemetry**.

1. **Install dependencies**  
   ```bash
   pip install 'smolagents[telemetry,toolkit]'
   ```

2. **Launch the Phoenix server**  
   ```bash
   export export PHOENIX_SQL_DATABASE_URL="postgresql+psycopg2://s00929845:temp4now%21@ptlaby10:5432/s00929845"
   phoenix serve
   ```

3. **(Optional) Remote setup**  
If running on a remote machine, set up port forwarding from `remote:6006` to `localhost:6006`. After that, open http://localhost:6006/projects/ in your browser to inspect and analyze your runs in real time.
