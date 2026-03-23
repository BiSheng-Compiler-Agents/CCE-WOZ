from typing import Union, Dict, List
from kernel_mas_langgraph.src.tools import MemoryManager
import time
import subprocess
import tempfile
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, Interrupt, StateSnapshot
from langchain.agents.middleware.human_in_the_loop import ApproveDecision, EditDecision, RejectDecision
import yaml
import os
from langchain_core.runnables.config import RunnableConfig
from langmem.prompts.types import AnnotatedTrajectory
from kernel_mas_langgraph import OUTPUT_PATH
from kernel_mas_langgraph.src.utils import AgentLogger, LogLevel
from langchain.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langgraph.cache.base import BaseCache
from langgraph.store.base import BaseStore
from langchain.agents.structured_output import ResponseFormat
from langgraph.types import Checkpointer
from langgraph.typing import ContextT
from langchain.agents.middleware.types import AgentMiddleware, StateT_co, ResponseT, AgentState
from typing import Any
from langchain_core.tools import BaseTool
from collections.abc import Callable, Sequence
from langchain_core.language_models.chat_models import BaseChatModel
from langchain.agents import create_agent
from abc import ABC, abstractmethod
import sys
sys.path.insert(0, '.')


Decision = ApproveDecision | EditDecision | RejectDecision


class BaseAgent(ABC):
    def __init__(self,
                 *,
                 model: str | BaseChatModel,
                 tools: Sequence[BaseTool | Callable |
                                 dict[str, Any]] | None = None,
                 system_prompt: str | SystemMessage | None = None,
                 middleware: Sequence[AgentMiddleware[StateT_co, ContextT]] = (
                 ),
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
                 prompt_optimizer=None,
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
        loglevel = int(os.getenv('VERBOSITY', 1))
        self.logger = AgentLogger(level=loglevel)
        self.experiment = experiment
        self.kernel_path = kernel_path
        self.num_retries = kwargs.get("num_retries", 1)
        self.recursion_limit = kwargs.get("recursion_limit", 25)
        self.time_limit = kwargs.get("time_limit", None)
        self.terminate_when_failed = kwargs.get("terminate_when_failed", False)
        self.prompt_optimizer = prompt_optimizer
        self.hitl_cooldown_time = kwargs.get("hitl_cooldown_time", None)
        self.dsl = kwargs.get("dsl", "cce")
        self.resume = kwargs.get("resume", False)
        self.extract_episodes = kwargs.get("extract_episodes", True)

        assert not (checkpointer is False and self.prompt_optimizer is not None), \
            "checkpointer cannot be False for prompt optimization!"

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

    def _optimize_prompt(self,
                         config: RunnableConfig,
                         iteration: int,
                         key: str,
                         feedback: dict[str,
                                        str | int | bool] | str | None = None) -> None:

        states = list(self.agent.get_state_history(config))
        trajectories = self._get_trajectories(states, feedback)
        if not trajectories:
            self.logger.log_human_messages(
                'Could not find any messages in the last state! Terminating prompt optimizer...')
            return None

        prompts_file = self.system_prompt
        with open(prompts_file, 'r') as f:
            prompts = yaml.safe_load(f)
        prompt_to_optimize = prompts.get(f'system_prompt_{key.lower()}', None)
        if not prompt_to_optimize:
            raise Exception(
                f"Could not find key {key} in prompt file {prompts_file}!")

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

    def _get_trajectories(self,
                          states: List[StateSnapshot],
                          feedback: dict[str,
                                         str | int | bool] | str | None) -> Union[Sequence[AnnotatedTrajectory],
                                                                                  str]:
        # Get the latest state
        if not states:
            return None

        last_state = states[0]

        # Get messages list
        # Should not exceed context length of the model!
        messages = last_state.values.get('messages', [])

        if not messages:
            return None

        trajectory = AnnotatedTrajectory(messages=messages, feedback=feedback)

        return trajectory

    def _handle_interrupts(self, interrupt: Interrupt):
        def edit_in_editor(initial_text: str = '') -> str:
            editor = os.environ.get("EDITOR", "nano")

            with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
                tf.write(initial_text.encode())
                tf.flush()
                path = tf.name

            subprocess.call([editor, path])

            with open(path, "r") as f:
                edited = f.read()

            os.remove(path)

            return edited

        action_requests = interrupt[0].value['action_requests']
        review_configs = interrupt[0].value['review_configs']
        modified_requests = []
        print("Asking for human decision...")
        time_diff = int((time.time() - self.interrupt_start_time) / 60)
        prompt_start_time = time.time()
        reset_interrupt_time = False
        for request, review_config in zip(action_requests, review_configs):
            allowed_decisions = review_config.get("allowed_decisions")
            if self.hitl_cooldown_time and time_diff < self.hitl_cooldown_time:
                modified_request = ApproveDecision(type='approve')
            else:
                reset_interrupt_time = True
                while True:
                    prompt = "Available decisions:\n"
                    prompt += '\n'.join([f"{d} [{i}]" for i,
                                        d in enumerate(allowed_decisions)])
                    prompt += "\nEnter your decision [0]: "
                    while True:
                        decision_idx = input(prompt).strip()
                        if decision_idx:
                            try:
                                decision_idx = int(decision_idx)
                                break
                            except ValueError:
                                print(f"Invalid input: '{decision_idx}' is not a valid number. Please try again.")
                        else:
                            decision_idx = 0
                    if 0 <= decision_idx < len(allowed_decisions):
                        break
                decision = allowed_decisions[decision_idx]
                if decision == "approve":
                    modified_request = ApproveDecision(type='approve')
                elif decision == "edit":
                    args = request['args']
                    args_keys = list(args.keys())
                    while True:
                        prompt = "Available arguments:\n"
                        prompt += '\n'.join([f"{a} [{i}]" for i,
                                            a in enumerate(args_keys)])
                        prompt += "\nEnter the argument which you want to modify [0]: "
                        arg_idx = input(prompt).strip()
                        if arg_idx:
                            arg_idx = int(arg_idx)
                        else:
                            arg_idx = 0
                        if 0 <= arg_idx < len(args_keys):
                            break
                    arg_key = args_keys[arg_idx]
                    value = edit_in_editor(args[arg_key])
                    if value:
                        args.update({arg_key: value})
                    modified_request = EditDecision(
                        type='edit', edited_action=request)
                elif decision == "reject":
                    message = edit_in_editor()
                    modified_request = RejectDecision(
                        type='reject', message=message)
            modified_requests.append(modified_request)

        # This does not include the time it takes for human to give the
        # feedback.
        if reset_interrupt_time:
            self.interrupt_start_time = time.time()
        time_spent_in_hitl = time.time() - prompt_start_time

        print("Asking for human decision finished!")

        return modified_requests, time_spent_in_hitl

    def _reset_state(self, thread_id: str):
        if isinstance(self.checkpointer, InMemorySaver):
            self.checkpointer.delete_thread(thread_id=thread_id)

    def _extract_episodes(self, config: RunnableConfig, max_steps: int = 1):
        self.logger.log_human_messages(
            f"Extracting episodes for agent {self.name}...")
        last_state = list(self.agent.get_state_history(config))[0].values
        if self.extract_episodes:
            messages = last_state.get('messages', [])
            if messages:
                memory_manager = MemoryManager(
                    dsl=self.dsl,
                    agent=self.name.lower(),
                    model=self.model,
                    store=self.store
                )
                memory_manager.invoke(
                    'put', messages=messages, max_steps=max_steps)
        self.logger.log_human_messages(
            f"Extracting episodes for agent {self.name} completed.")

    def stream_agent(self, config: RunnableConfig, user_prompt: str,
                     context: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.log_task(user_prompt, self.agent.name)
        interrupted = False
        for namespace, step in self.agent.stream(
                {"messages": {"role": "user", "content": user_prompt}},
                config,
                context=context,
                subgraphs=True,
                stream_mode="updates"
        ):
            for node_name, update in step.items():
                if update:
                    if node_name in ['Trimming.before_model']:
                        continue
                    if node_name == "__interrupt__":
                        interrupted = True
                        continue
                    for message in update.get("messages", []):
                        if isinstance(message, AIMessage):
                            usage_metadata = message.usage_metadata
                            self.logger.log_ai_messages(
                                message.pretty_repr(),
                                usage_metadata,
                                level=LogLevel.INFO,
                            )
                        elif isinstance(message, ToolMessage):
                            self.logger.log_tool_messages(
                                message.pretty_repr(),
                                level=LogLevel.INFO,
                            )
                        elif isinstance(message, HumanMessage):
                            self.logger.log_human_messages(
                                message.pretty_repr(),
                                level=LogLevel.INFO,
                            )
                        else:
                            pass

        self.interrupt_start_time = time.time()
        while interrupted:
            decisions, time_spent_in_hitl = self._handle_interrupts(update)
            for namespace, step in self.agent.stream(
                Command(update={"cumulative_hitl_time": time_spent_in_hitl}, resume={
                        "decisions": decisions}),
                config,
                context=context,
                subgraphs=True,
                stream_mode="updates"
            ):
                for node_name, update in step.items():
                    if not update and node_name in [
                            'check_agent_output.after_agent']:
                        interrupted = False
                    if update:
                        if node_name in ['Trimming.before_model']:
                            continue
                        if node_name == "__interrupt__":
                            continue
                        for message in update.get("messages", []):
                            if isinstance(message, AIMessage):
                                usage_metadata = message.usage_metadata
                                self.logger.log_ai_messages(
                                    message.pretty_repr(),
                                    usage_metadata,
                                    level=LogLevel.INFO,
                                )
                            elif isinstance(message, ToolMessage):
                                self.logger.log_tool_messages(
                                    message.pretty_repr(),
                                    level=LogLevel.INFO,
                                )
                            elif isinstance(message, HumanMessage):
                                self.logger.log_human_messages(
                                    message.pretty_repr(),
                                    level=LogLevel.INFO,
                                )
                            else:
                                pass

        result = list(self.agent.get_state_history(config))[0].values

        return result

    @property
    @abstractmethod
    def agent_call(self) -> str:
        """This method must be implemented in child classes that uses @tool decorator to create a langchain tool."""
        pass
