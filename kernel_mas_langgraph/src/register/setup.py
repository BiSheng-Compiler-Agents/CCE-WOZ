from langmem.prompts.gradient import DEFAULT_GRADIENT_PROMPT, DEFAULT_GRADIENT_METAPROMPT
from langchain_core.language_models import BaseChatModel, GenericFakeChatModel
from langmem import create_prompt_optimizer
from langmem.prompts.metaprompt import DEFAULT_METAPROMPT
from langgraph.store.postgres import PostgresStore
from langchain.embeddings import init_embeddings
from langgraph.store.postgres.base import PostgresIndexConfig, ANNIndexConfig
from langgraph.store.base import IndexConfig
from langgraph.store.memory import InMemoryStore
from langgraph.checkpoint.memory import InMemorySaver
from langchain.messages import AIMessage
import inspect
import importlib
import yaml
import os
from kernel_mas_langgraph import PROMPT_PATH, DB_URI
from functools import partial
from kernel_mas_langgraph.src.tools import BaseTool
from kernel_mas_langgraph.src.models import CustomGenericFakeChatModel
from kernel_mas_langgraph.src.utils import get_logger
from typing import Any, Dict

logger = get_logger(__name__, enable_console=True)


class ToolFactory:
    def __init__(self):
        self._tools = {}
        self._register_tools()

    def _register_tools(self):
        discovered_tools = {}
        package_name = "kernel_mas_langgraph.src.tools"
        try:
            # Import the tools package
            tools_modules = importlib.import_module(package_name)

            if hasattr(tools_modules, '__all__'):
                for tool_name in tools_modules.__all__:
                    tool_class = getattr(tools_modules, tool_name, None)
                    if tool_class is None:
                        continue
                    discovered_tools[tool_name] = tool_class
                    print(f"Discovered tool from __all__: {tool_name}")
            else:
                raise ImportError(
                    f"'{package_name}' has no __all__ defined in its __init__.py")
        except ImportError as e:
            raise ImportError(e)

        self._tools.update(discovered_tools)

    def create_tool(self, tool_config: Dict[str, Any]):
        tool_class = tool_config["class"]
        params = tool_config.get("params", {})
        available_tools = list(self._tools.keys())
        available_tools_str = '\n'.join(available_tools)
        if tool_class not in available_tools:
            raise ValueError(
                f"Cannot find tool with name {tool_class}.\nAvailable tools are:\n{available_tools_str}\n")
        tool_cls = self._tools[tool_class]
        if issubclass(tool_cls, BaseTool):
            return tool_cls(**params).tool_call
        elif inspect.isclass(tool_cls):
            return tool_cls(**params)
        elif inspect.isfunction(tool_cls):
            return partial(tool_cls, **params)

        return tool_cls


class ModelFactory:
    def __init__(self):
        self._models = {}
        self._register_models()

    def _register_models(self):
        discovered_models = {}
        package_name = "kernel_mas_langgraph.src.models"
        try:
            # Import the tools package
            models_modules = importlib.import_module(package_name)

            if hasattr(models_modules, '__all__'):
                for model_name in models_modules.__all__:
                    model_class = getattr(models_modules, model_name, None)
                    if model_class is None:
                        continue
                    discovered_models[model_name] = model_class
                    print(f"Discovered model from __all__: {model_name}")
            else:
                raise ImportError(
                    f"'{package_name}' has no __all__ defined in its __init__.py")
        except ImportError as e:
            raise ImportError(e)

        self._models.update(discovered_models)

    def create_model(self, model_config: Dict[str, Any]):
        model_name = model_config["name"]
        model_class = model_config["class"]
        params = model_config.get("params", {})
        params.update({"name": model_name})
        available_models = list(self._models.keys())
        available_models_str = '\n'.join(available_models)
        if model_class not in available_models:
            raise ValueError(
                f"Cannot find model with name {model_class}.\nAvailable models are:\n{available_models_str}\n")
        model_cls = self._models[model_class]
        if inspect.isclass(model_cls):
            if model_cls in [GenericFakeChatModel, CustomGenericFakeChatModel]:
                messages = params.pop("messages", [])
                new_messages = [AIMessage(content=m['content'],
                                          tool_calls=m['tool_calls'],
                                          usage_metadata=m['usage_metadata']) for m in messages]
                return model_cls(messages=iter(new_messages), **params)
            return model_cls(**params)
        elif inspect.isfunction(model_cls):
            return partial(model_cls, **params)

        return model_cls


class MiddlewareFactory:
    def __init__(self):
        self._middlewares = {}
        self._register_middlewares()

    def _register_middlewares(self):
        discovered_middlewares = {}
        package_name = "kernel_mas_langgraph.src.middlewares"
        try:
            # Import the tools package
            middlewares_modules = importlib.import_module(package_name)

            if hasattr(middlewares_modules, '__all__'):
                for middleware_name in middlewares_modules.__all__:
                    middleware_class = getattr(
                        middlewares_modules, middleware_name, None)
                    if middleware_class is None:
                        continue
                    discovered_middlewares[middleware_name] = middleware_class
                    print(f"Discovered model from __all__: {middleware_name}")
            else:
                raise ImportError(
                    f"'{package_name}' has no __all__ defined in its __init__.py")
        except ImportError as e:
            raise ImportError(e)

        self._middlewares.update(discovered_middlewares)

    def create_middleware(self, middleware_config: Dict[str, Any]):
        middleware_class = middleware_config["class"]
        params = middleware_config.get("params", {})
        available_middlewares = list(self._middlewares.keys())
        available_middlewares_str = '\n'.join(available_middlewares)
        if middleware_class not in available_middlewares:
            raise ValueError((f"Cannot find middleware with name {middleware_class}.\n"
                              f"Available middlewares are:\n{available_middlewares_str}\n"))
        middleware_cls = self._middlewares[middleware_class]
        if inspect.isclass(middleware_cls):
            return middleware_cls(**params)
        elif inspect.isfunction(middleware_cls):
            return partial(middleware_cls, **params)

        return middleware_cls


class StateFactory:
    def __init__(self):
        self._states = {}
        self._register_states()

    def _register_states(self):
        discovered_states = {}
        package_name = "kernel_mas_langgraph.src.states"
        try:
            # Import the tools package
            states_modules = importlib.import_module(package_name)

            if hasattr(states_modules, '__all__'):
                for state_name in states_modules.__all__:
                    state_class = getattr(states_modules, state_name, None)
                    if state_class is None:
                        continue
                    discovered_states[state_name] = state_class
                    print(f"Discovered model from __all__: {state_name}")
            else:
                raise ImportError(
                    f"'{package_name}' has no __all__ defined in its __init__.py")
        except ImportError as e:
            raise ImportError(e)

        self._states.update(discovered_states)

    def create_state(self, state_class: str, context: bool):
        if state_class:
            available_states = list(self._states.keys())
            available_states_str = '\n'.join(available_states)
            if state_class not in available_states:
                raise ValueError((f"Cannot find state schema with name {state_class}.\n"
                                  f"Available state schemas are:\n{available_states_str}\n"))
            state_cls = self._states[state_class]

            return state_cls

        if context:
            return None

        return self._states["AgentState"]


class AgentFactory:
    EMBED_MODELS = {
        "all-MiniLM-L6-v2": {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "provider": "huggingface",
            "dims": 384
        }
    }

    def __init__(self):
        self._agents = {}
        self._register_agents()
        self.tool_factory = ToolFactory()
        self.model_factory = ModelFactory()
        self.middleware_factory = MiddlewareFactory()
        self.state_factory = StateFactory()

    def _register_agents(self):
        discovered_agents = {}
        package_name = "kernel_mas_langgraph.src.agents"
        try:
            # Import the tools package
            agents_modules = importlib.import_module(package_name)

            if hasattr(agents_modules, '__all__'):
                for agent_name in agents_modules.__all__:
                    agent_class = getattr(agents_modules, agent_name, None)
                    if agent_class is None:
                        continue
                    discovered_agents[agent_name] = agent_class
                    print(f"Discovered agent from __all__: {agent_name}")
            else:
                raise ImportError(
                    f"'{package_name}' has no __all__ defined in its __init__.py")
        except ImportError as e:
            raise ImportError(e)

        self._agents.update(discovered_agents)

    @staticmethod
    def register_checkpointer(checkpoint_config: str | bool | None = None):
        """
        - True enables persistent checkpointing for this subgraph. (Same behaviour as the InMemorySaver)
        - False disables checkpointing, even if the parent graph has a checkpointer.
        - None inherits checkpointer from the parent graph. Or use system checkpointer e.g. LangSmith
        False: No persistence for subgraphs even though parent has checkpoint
        True: Still no persisting!
        Passing config when invoking subagent only works when we set checkpointer to InMemorySaver()
        None: Inherits parents checkpointer. Does not matter if we pass runtime.config (parent's config) to invoke.
        The states won't persist in this case across invokations but agent history will be available after invokation.
        InMemorySaver(): If config is not passed during invoke, same behaviour as setting to None.
        If we pass a separate RunnableConfig, the states of subgraphs \
        will be persisted across invokations. Same as root agents.
        In this case, the agents will see previous invokations history. However, it will only see the latest snapshot.
        So, if an update is made, the last snapshot history may not contain messages from all the \
        invokations and the next invokation will only see the latest messages.
        If we use same thread_id for config of all agents we can see their \
        individual snapeshots using a single config object \
        with different thread_ids each agent should use its own config object to view snapshots.
        """
        if isinstance(checkpoint_config, str):
            return InMemorySaver()

        return checkpoint_config

    @staticmethod
    def register_store(store_config: Dict[str, Any] | None = None):
        if store_config:
            store_type = store_config.get("class")
            if store_type == "InMemory":
                index_config = store_config.get("index_config")
                index = None
                if index_config:
                    embed_type = index_config.get(
                        "embed_type", "all-MiniLM-L6-v2")
                    if embed_type not in list(
                            AgentFactory.EMBED_MODELS.keys()):
                        raise ValueError(
                            f"Unspported embedding model type: {embed_type}!")
                    embed_metadata = AgentFactory.EMBED_MODELS[embed_type]
                    embed = init_embeddings(
                        embed_metadata["model"],
                        provider=embed_metadata["provider"])
                    fields = index_config.get("fields", None)
                    index = IndexConfig(
                        dims=embed_metadata["dims"], embed=embed, fields=fields)
                return InMemoryStore(index=index)
            elif store_type == "DataBase":
                index_config = store_config.get("index_config")
                index = None
                if index_config:
                    distance_type = index_config.get("distance_type", "cosine")
                    kind = index_config.get("kind", "hnsw")
                    vector_type = index_config.get("vector_type", "vector")
                    ann_index_config = ANNIndexConfig(
                        kind=kind, vector_type=vector_type)
                    embed_type = index_config.get(
                        "embed_type", "all-MiniLM-L6-v2")
                    if embed_type not in list(
                            AgentFactory.EMBED_MODELS.keys()):
                        raise ValueError(
                            f"Unspported embedding model type: {embed_type}!")
                    embed_metadata = AgentFactory.EMBED_MODELS[embed_type]
                    embed = init_embeddings(
                        embed_metadata["model"],
                        provider=embed_metadata["provider"])
                    fields = index_config.get("fields", None)
                    index = PostgresIndexConfig(
                        ann_index_config=ann_index_config,
                        distance_type=distance_type,
                        dims=embed_metadata["dims"],
                        embed=embed,
                        fields=fields)
                return lambda: PostgresStore.from_conn_string(
                    DB_URI, index=index)
            else:
                raise ValueError(f"Unknown store type: {store_type}!")

        return None

    @staticmethod
    def register_prompt_optimizer(
            prompt_optimizer_config: dict, model: BaseChatModel):
        # gradient_prompt and meta_prompt can be specified in the 'config' of prompt_optimizer_config
        # to provide custom prompts for critiquing and updating.
        if prompt_optimizer_config:
            if prompt_optimizer_config.get('kind', "gradient") == "gradient":
                gradient_prompt_file = prompt_optimizer_config.get(
                    'config', {}).get('gradient_prompt', None)
                gradient_prompt = DEFAULT_GRADIENT_PROMPT
                if gradient_prompt_file:
                    with open(os.path.join(PROMPT_PATH, f'{gradient_prompt_file}.yaml'), 'r') as f:
                        gradient_prompt = yaml.safe_load(f)
                    prompt_optimizer_config.setdefault(
                        "config", {})["gradient_prompt"] = gradient_prompt
                metaprompt_file = prompt_optimizer_config.get(
                    'config', {}).get('metaprompt', None)
                metaprompt = DEFAULT_GRADIENT_METAPROMPT
                if metaprompt_file:
                    with open(os.path.join(PROMPT_PATH, f'{metaprompt_file}.yaml'), 'r') as f:
                        metaprompt = yaml.safe_load(f)
                    prompt_optimizer_config.setdefault(
                        "config", {})["metaprompt"] = metaprompt
            elif prompt_optimizer_config.get('kind', "gradient") == "metaprompt":
                metaprompt_file = prompt_optimizer_config.get(
                    'config', {}).get('metaprompt', None)
                metaprompt = DEFAULT_METAPROMPT
                if metaprompt_file:
                    with open(os.path.join(PROMPT_PATH, f'{metaprompt_file}.yaml'), 'r') as f:
                        metaprompt = yaml.safe_load(f)
                    prompt_optimizer_config.setdefault(
                        "config", {})["metaprompt"] = metaprompt

            return create_prompt_optimizer(model, **prompt_optimizer_config)

        return None

    def create_agent(self, mas_config: Dict[str, Any]):
        agent_name = mas_config["name"]
        agent_class = mas_config["class"]
        agent_params = mas_config["params"]
        logger.info(f'Registering agent {agent_name}...')

        available_agents = list(self._agents.keys())
        available_agents_str = '\n'.join(available_agents)
        if agent_class not in available_agents:
            raise ValueError(
                f"Cannot find agent with class {agent_class}.\nAvailable agents are:\n{available_agents_str}\n")
        agent_cls = self._agents[agent_class]

        # Create model
        core_agent_model_config = agent_params.pop("model")
        model = self.model_factory.create_model(core_agent_model_config)

        # Create tools
        tools = []
        tools_configs = agent_params.pop("tools")
        for tool_config in tools_configs:
            tools += [self.tool_factory.create_tool(tool_config)]

        # Create managed agents as tools
        managed_agent_configs = agent_params.pop("managed_agents")
        for managed_agent_config in managed_agent_configs:
            managed_agent, _, _ = self.create_agent(managed_agent_config)
            tools += [managed_agent.agent_call]

        # Register middlewares
        middlewares = []
        middlewares_configs = agent_params.pop("middlewares")
        for middleware_config in middlewares_configs:
            middlewares += [
                self.middleware_factory.create_middleware(middleware_config)]

        # Register prompt
        prompt_file_name = agent_params.pop("prompt")
        prompt_file = os.path.join(PROMPT_PATH, f'{prompt_file_name}.yaml')
        with open(prompt_file, 'r') as f:
            prompts = yaml.safe_load(f)
        user_prompt = prompts.pop("user_prompt", None)

        # Register checkpointer
        checkpointer_config = agent_params.pop("checkpointer", None)
        checkpointer = self.register_checkpointer(checkpointer_config)

        # Register store
        store_config = agent_params.pop("store", None)
        store = AgentFactory.register_store(store_config)

        # Register prompt optimizer
        prompt_optimizer_config = agent_params.pop("prompt_optimizer", None)
        prompt_optimizer = AgentFactory.register_prompt_optimizer(
            prompt_optimizer_config, model)

        # Register state schema
        state_schema_class = agent_params.pop("state_schema", None)
        state_schema = self.state_factory.create_state(
            state_schema_class, context=False)

        # Register context schema
        context_schema_class = agent_params.pop("context_schema", None)
        context_schema = self.state_factory.create_state(
            context_schema_class, context=True)

        agent = agent_cls(
            model=model,
            tools=tools,
            system_prompt=prompt_file,
            middleware=middlewares,
            checkpointer=checkpointer,
            state_schema=state_schema,
            context_schema=context_schema,
            store=store,
            name=agent_name,
            prompt_optimizer=prompt_optimizer,
            **agent_params)

        logger.info(f'Registering agent {agent_name} successfully completed.')
        return agent, agent.agent, user_prompt


if __name__ == "__main__":
    tool_factory = AgentFactory()
