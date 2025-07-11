import sys
import os
script_path = os.path.dirname(__file__)
sys.path.append(os.path.join(script_path, "../src"))
sys.path.append(os.path.join(script_path, "../src/agents/"))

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

def main(task_description: str):
    tools = [
        FileSaveTool(), 
        # FileLoadTool(),
        CCECompileTool(env_path=".env"),
    ]
    managed_agents = []

    agent = TranslateAgent(
        tools=tools,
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

1. Call `compile_cce(cce_path="softmax.cce")` to check syntax.
2. If `compile_cce` reports errors, FIX the code first.
3. **overwrite** using `save_cce_file`.
4. Repeat step 1–3 until there are no syntax errors.
4. Once compilation succeeds, call `final_answer(...)` to finish.

⚠️ You must not repeat saving if already done. Always proceed to compilation after saving. Do not skip or change the order. Only one tool call per step.
'''

if __name__ == '__main__':
    main(fused_softmax)
