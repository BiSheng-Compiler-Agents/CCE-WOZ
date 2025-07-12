import sys
import os
script_path = os.path.dirname(__file__)
sys.path.append(os.path.join(script_path, "../src"))
sys.path.append(os.path.join(script_path, "../src/agents/"))
sys.path.insert(0, '.')

from smolagents.monitoring import (
    LogLevel,
)

from agents import (
    TranslateAgent,
)

from tools.tools import (
    FileSaveTool,
    FileLoadTool,
    CCECompileTool,
)

from translate_config import qwen_32b_quantized_model_vllm_web

# import debugpy
# debugpy.listen(("0.0.0.0", 5678))
# print("Waiting for debugger to attach...")
# debugpy.wait_for_client()

def main(task_description: str):
    managed_agents = [
        TranslateAgent(
            tools = [CCECompileTool(env_path=".env")],
            prompt_path="triton_syntax_check.yaml",
            model=qwen_32b_quantized_model_vllm_web,
            max_steps=10,
            verbosity_level=LogLevel.INFO,
            name="SyntaxCheckAgent",
            description="A validation agent responsible for checking the **syntax correctness** of Ascend C (`.cce`) kernel files using the 'CCECompileTool'. Accept positional argument: 'cce_path'",            
            managed_agents=[],
        )
    ]

    agent = TranslateAgent(
        tools=[FileSaveTool()],
        prompt_path="triton_transform.yaml",
        model=qwen_32b_quantized_model_vllm_web,
        max_steps=10,
        verbosity_level=LogLevel.INFO,
        managed_agents=managed_agents,
    )
    agent.run(task_description)

fused_softmax = '''
Below is a Triton softmax kernel. Please **convert it to a compilable CCE kernel** by following this sequence. You must call exactly **one tool per step**, and do NOT output explanations or Python code.

Follow this strict procedure:

1. Convert to CCE kernel (do NOT call final_answer yet).
2. Save the code using `save_cce_file(destination_path="softmax.cce", ...)`.
3. Call the SyntaxCheckAgent in the managed agents list to check syntax.
4. If the syntax checker agent reports errors, fix the code, and **overwrite** using `save_cce_file`.
5. Repeat step 3–4 until there are no syntax errors.
6. Once compilation succeeds, call `final_answer(...)` to finish.

⚠️ You must not repeat saving if already done. Always proceed to compilation after saving. Do not skip or change the order. Only one tool call per step.

@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr,
                   num_stages: tl.constexpr):
    # starting row of the program
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # The stride represents how much we need to increase the pointer to advance 1 row
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # The block size is the next power of two greater than n_cols, so we can fit each
        # row in a single block
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Load the row into SRAM, using a mask since BLOCK_SIZE may be > than n_cols
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
        # Subtract maximum for numerical stability
        row_minus_max = row - tl.max(row, axis=0)
        # Note that exponentiation in Triton is fast but approximate (i.e., think __expf in CUDA)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # Write back output to DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)
'''

if __name__ == '__main__':
    main(fused_softmax)
