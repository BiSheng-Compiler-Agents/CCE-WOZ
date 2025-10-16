import yaml
from langchain.agents.middleware import ModelRequest
from langchain.agents.middleware import dynamic_prompt


@dynamic_prompt
def dynamic_system_prompt(request: ModelRequest) -> str:
    """
    dynamically generate system prompt for model requests

    """
    prompts_path = request.system_prompt
    with open(prompts_path, 'r') as f:
        prompts = yaml.safe_load(f)

    key = request.state.get("fsm_state", None)
    if not key:
        return prompts['system_prompt_init']

    return prompts[f'system_prompt_{key.name.lower()}']
