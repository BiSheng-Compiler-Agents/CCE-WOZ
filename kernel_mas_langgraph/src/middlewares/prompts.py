import sys
sys.path.insert(0, '.')

from langchain.agents.middleware import dynamic_prompt
from langchain.agents.middleware import ModelRequest
from kernel_mas_langgraph import PROMPT_PATH
import os
import yaml

@dynamic_prompt
def dynamic_system_prompt(request: ModelRequest) -> str:
    """
    dynamically generate system prompt for model requests
    
    """
    prompts_path = os.path.join(PROMPT_PATH, request.system_prompt) 
    with open(prompts_path, 'r') as f:
        prompts = yaml.safe_load(f)

    key = request.state.get("fsm_state", None)
    if not key:
        return prompts['system_prompt_init']

    return prompts[f'system_prompt_{key.name.lower()}']