import sys
sys.path.insert(0, '.')

from abc import ABC, abstractmethod
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from collections.abc import Callable, Sequence
from langchain_core.tools import BaseTool
from langchain_core.messages import SystemMessage
from typing import Any
from langchain.agents.middleware.types import AgentMiddleware, StateT_co, ResponseT, AgentState
from langgraph.typing import ContextT
from langgraph.types import Checkpointer
from langchain.agents.structured_output import ResponseFormat
from langgraph.store.base import BaseStore
from langgraph.cache.base import BaseCache
from kernel_mas_langgraph.src.utils import AgentLogger
from langmem import create_manage_memory_tool, create_search_memory_tool, create_prompt_optimizer
from langmem.prompts.gradient import DEFAULT_GRADIENT_PROMPT, DEFAULT_GRADIENT_METAPROMPT 
from langmem.prompts.metaprompt import DEFAULT_METAPROMPT
from kernel_mas_langgraph import PROMPT_PATH, OUTPUT_PATH
from langmem.prompts.types import AnnotatedTrajectory
from langgraph.types import StateSnapshot
from langchain_core.runnables.config import RunnableConfig
from typing import * 
import os
import yaml

class BaseAgent(ABC):
    def __init__(self,
                 model: str | BaseChatModel,
                 tools: Sequence[BaseTool | Callable | dict[str, Any]] | None = None,
                 system_prompt: str | SystemMessage | None = None,
                 middleware: Sequence[AgentMiddleware[StateT_co, ContextT]] = (),
                 response_format: ResponseFormat[ResponseT] | type[ResponseT] | None = None,
                 state_schema: type[AgentState[ResponseT]] | None = None,
                 context_schema: type[ContextT] | None = None,
                 checkpointer: Checkpointer | None = None,
                 store: BaseStore | None = None,
                 interrupt_before: list[str] | None = None,
                 interrupt_after: list[str] | None = None,
                 debug: bool = False,
                 name: str | None = None,
                 cache: BaseCache | None = None,
                 kernel_path: str | None = None,
                 experiment: str | None = None,
                 **kwargs
                 ):

  
        
        self.model = model
        self.tools = tools
        self.system_prompt = system_prompt
        self.middleware = middleware
        self.response_format = response_format
        self.state_schema = state_schema
        self.context_schema = context_schema
        self.checkpointer = checkpointer
        self.store = store
        self.interrupt_before = interrupt_before
        self.interrupt_after = interrupt_after
        self.debug = debug
        self.name = name
        self.cache = cache
        self.logger = AgentLogger()
        self.experiment = experiment
        self.kernel_path = kernel_path
        self.num_retries = kwargs.get("num_retries", 1)
        self.recursion_limit = kwargs.get("recursion_limit", 25)
        self.time_limit = kwargs.get("time_limit", None)
        self.terminate_when_failed = kwargs.get("terminate_when_failed", False)
        self.prompt_optimizer_config = kwargs.get("prompt_optimizer", None)

        assert not (checkpointer is False and self.prompt_optimizer_config is not None), \
        "checkpointer cannot be False for prompt optimization!"     
        
        self._create_prompt_optimizer()
        self._create_update_agent()

    def _create_update_agent(self):
        self.agent = create_agent(model=self.model,
                                  tools=self.tools,
                                  system_prompt=self.system_prompt,
                                  middleware=self.middleware,
                                  response_format=self.response_format,
                                  state_schema=self.state_schema,
                                  context_schema=self.context_schema,
                                  checkpointer=self.checkpointer,
                                  store=self.store,
                                  interrupt_before=self.interrupt_before,
                                  interrupt_after=self.interrupt_after,
                                  debug=self.debug,
                                  name=self.name,
                                  cache=self.cache
                                  )

    def _create_prompt_optimizer(self):
        # gradient_prompt and meta_prompt can be specified in the 'config' of prompt_optimizer_config
        # to provide custom prompts for critiquing and updating.
        self.prompt_optimizer = None
        if self.prompt_optimizer_config:
            if self.prompt_optimizer_config.get('kind', "gradient") == "gradient":
                gradient_prompt_file = self.prompt_optimizer_config.get('config', {}).get('gradient_prompt', None)
                gradient_prompt = DEFAULT_GRADIENT_PROMPT
                if gradient_prompt_file:
                    with open(os.path.join(PROMPT_PATH, f'{gradient_prompt_file}.yaml'), 'r') as f:
                        gradient_prompt = yaml.safe_load(f)
                    self.prompt_optimizer_config.setdefault("config", {})["gradient_prompt"] = gradient_prompt
                metaprompt_file = self.prompt_optimizer_config.get('config', {}).get('metaprompt', None)
                metaprompt = DEFAULT_GRADIENT_METAPROMPT
                if metaprompt_file:
                    with open(os.path.join(PROMPT_PATH, f'{metaprompt_file}.yaml'), 'r') as f:
                        metaprompt = yaml.safe_load(f)
                    self.prompt_optimizer_config.setdefault("config", {})["metaprompt"] = metaprompt
            elif self.prompt_optimizer_config.get('kind', "gradient") == "metaprompt":
                metaprompt_file = self.prompt_optimizer_config.get('config', {}).get('metaprompt', None)
                metaprompt = DEFAULT_METAPROMPT
                if metaprompt_file:
                    with open(os.path.join(PROMPT_PATH, f'{metaprompt_file}.yaml'), 'r') as f:
                        metaprompt = yaml.safe_load(f)
                    self.prompt_optimizer_config.setdefault("config", {})["metaprompt"] = metaprompt

            self.prompt_optimizer = create_prompt_optimizer(self.model, **self.prompt_optimizer_config)

    def _optimize_prompt(self,
                        config: RunnableConfig,
                        iteration: int, 
                        key: str,
                        feedback: dict[str, str | int | bool] | str | None = None) -> None:
        
        states = list(self.agent.get_state_history(config))
        trajectories = self._get_trajectories(states, feedback)
        if not trajectories:
            self.logger.log_human_messages('Could not find any messages in the last state! Terminating prompt optimizer...')
            return None
        
        prompts_file = self.system_prompt
        with open(prompts_file, 'r') as f:
            prompts = yaml.safe_load(f) 
        prompt_to_optimize = prompts.get(f'system_prompt_{key.lower()}', None)
        if not prompt_to_optimize:
            raise Exception(f"Could not find key {key} in prompt file {prompts_file}!")

        # "prompt" can be string including current prompt or key of prompts including:
        # 1- prompt: current_prompt
        # 2- update_instructions: Instructions on how to update the prompt
        # 3- feedback: Feedback of developer (it may also be included in the trajectories) 
        # may return the original prompt
        updated_prompt = self.prompt_optimizer.invoke(
            {"trajectories": trajectories, "prompt": prompt_to_optimize}
            )
        prompts[f'system_prompt_{key.lower()}'] = updated_prompt
        self._save_prompt(prompts, iteration)
            
    def _save_prompt(self, prompts: str, iteration: int):
        kernel_name = os.path.basename(self.kernel_path).split('.')[0]
        kernel_dir = os.path.dirname(self.kernel_path)
        output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
        os.makedirs(output_dir, exist_ok=True)
        prompt_file_name = f'{kernel_name}_prompt_{self.agent.name.lower()}_{iteration}.yaml'
        prompt_file = os.path.join(output_dir, prompt_file_name)
        # prompts = make_literal_strings(prompts)
        with open(prompt_file, 'w') as f:
            yaml.safe_dump(prompts, f, sort_keys=False, indent=2)
        self.system_prompt = prompt_file
        self._create_update_agent()

    def _get_trajectories(self, states: List[StateSnapshot], feedback: dict[str, str | int | bool] | str | None) -> Union[Sequence[AnnotatedTrajectory], str]:
        # Get the latest state 
        last_state = states[0]

        # Get messages list 
        # Should not exceed context length of the model!
        messages = last_state.values.get('messages', [])

        if not messages:
            return None

        trajectory = AnnotatedTrajectory(messages=messages, feedback=feedback) 

        return trajectory
        
    @property
    @abstractmethod
    def agent_call(self) -> str:
        """This method must be implemented in child classes that uses @tool decorator to create a langchain tool."""
        pass