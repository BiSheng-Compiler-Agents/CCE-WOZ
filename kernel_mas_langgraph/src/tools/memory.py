import json
from langchain.messages import AIMessage, ToolCall
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.language_models import BaseChatModel
from enum import Enum
from langgraph.store.base import BaseStore
from langchain_core.runnables import RunnableConfig
from langchain.messages import AnyMessage
from langmem.knowledge.extraction import _MEMORY_INSTRUCTIONS, MemoryStoreManagerInput
from langmem import create_memory_store_manager
from typing import Annotated
from langchain.tools import InjectedToolCallId
from pydantic import BaseModel, Field
from langgraph.types import Command
from kernel_mas_langgraph.src.utils import get_logger
from kernel_mas_langgraph.src.tools import BaseTool
from langchain.tools import tool, ToolRuntime
from typing import Any, Optional, List


class ArgsSchema(BaseModel):
    query: str = Field(...,
                       description=("The query to perform. "
                                    "This should be semantically close to your target information. "
                                    "Use the affirmative form rather than a question."))


class Episode(BaseModel):
    """Write the episode from the perspective of the agent within it.
    Use the benefit of hindsight to record the memory, \
    saving the agent's key internal thought process so it can learn over time."""

    observation: str = Field(...,
                             description="The context and setup - what happened")
    thoughts: str = Field(
        ...,
        description="Internal reasoning process and observations of the agent in the episode that let it arrive"
        ' at the correct action and result. "I ..."',
    )
    action: str = Field(
        ...,
        description=("What was done, how, "
                     "and in what format. "
                     "(Include whatever is salient to the success of the action). I .."),
    )
    result: str = Field(
        ...,
        description="Outcome and retrospective. What did you do well? What could you do better next time? I ...",
    )


class MemoryArchives(Enum):
    EPISODES = "episodes"
    INSTRUCTIONS = "instructions"
    EXAMPLES = "examples"


logger = get_logger(__name__, enable_console=True)


class MemoryManager(BaseTool):
    def __init__(self,
                 dsl: str,
                 agent: str,
                 model: str | BaseChatModel = None,
                 query_limit: int = 5,
                 store: BaseStore | None = None,
                 ):

        self._store = store
        self.config: RunnableConfig = {
            "configurable": {"agent": agent, "dsl": dsl}}
        self.namespace = ("episodes", "{agent}", "{dsl}")
        self.model = model
        # Model is not used for retrieval
        if not model:
            self.model = GenericFakeChatModel(messages=iter([
                AIMessage(content="", tool_calls=[ToolCall(
                    name="foo", args={"bar": "baz"}, id="call_1")]),
                "bar"]))
        self.query_limit = query_limit

    def _get(self, query: str, limit: int = 1,
             filter: Optional[dict[str, Any]] = None) -> str:
        items = self.memory_manager.search(
            query=query, limit=limit, config=self.config, filter=filter)
        if items:
            retrieved = [
                f"\n\n===== EPISODE {str(i)} =====\n" +
                json.dumps(item.dict()["value"])
                for i, item in enumerate(items)
            ]

            return "\nRetrieved documents:\n" + "".join(retrieved)

        return "\nRetrieved documents:\n" + \
            f"Could not find any information for query: {query}."

    def _put(self, messages: List[AnyMessage], max_steps: int = 1) -> None:

        manager_input = MemoryStoreManagerInput(
            messages=messages, max_steps=max_steps)
        _ = self.memory_manager.invoke(manager_input, self.config)

    def _delete(self, key: str) -> None:
        self.memory_manager.delete(config=self.config, key=key)

    def update(self,
               op: str,
               *,
               key: str = None,
               messages: List[AnyMessage] = None,
               max_steps: int = 1,
               query: str = None,
               limit: int = 1,
               filter: Optional[dict[str, Any]] = None
               ) -> None | str:
        if callable(self._store):
            with self._store() as store:
                self.memory_manager = create_memory_store_manager(
                    self.model,
                    schemas=[Episode],
                    instructions=_MEMORY_INSTRUCTIONS,
                    default=None,
                    default_factory=None,
                    enable_inserts=True,
                    enable_deletes=False,
                    query_model=None,  # If none uses primary model
                    query_limit=self.query_limit,
                    namespace=self.namespace,
                    store=store,
                    phases=[]
                )
                if op == "put":
                    self._put(messages=messages, max_steps=max_steps)
                elif op == "get":
                    retrieved = self._get(
                        query=query, limit=limit, filter=filter)

                    return retrieved

                elif op == "delete":
                    self._delete(key=key)
                else:
                    raise ValueError(f"Unknown memory operation: {op}")
        else:
            self.memory_manager = create_memory_store_manager(
                self.model,
                schemas=[Episode],
                instructions=_MEMORY_INSTRUCTIONS,
                default=None,
                default_factory=None,
                enable_inserts=True,
                enable_deletes=False,
                query_model=None,  # If none uses primary model
                query_limit=self.query_limit,
                namespace=self.namespace,
                store=self._store,
                phases=[]
            )
            if op == "put":
                self._put(messages=messages, max_steps=max_steps)
            elif op == "get":
                retrieved = self._get(query=query, limit=limit, filter=filter)

                return retrieved

            elif op == "delete":
                self._delete(key=key)
            else:
                raise ValueError(f"Unknown memory operation: {op}")

    @property
    def tool_call(self):
        @tool(name_or_callable='episode_retriever', args_schema=ArgsSchema)
        def wrapped_tool_call(query: str,
                              runtime: ToolRuntime,
                              tool_call_id: Annotated[str,
                                                      InjectedToolCallId]) -> str | Command:
            """
            Uses semantic search to retrieve information that could be most relevant to answer your query.

            """
            if not self._store:
                self._store = runtime.store
            return self.update('get', query=query)

        return wrapped_tool_call


if __name__ == "__main__":
    from kernel_mas_langgraph.src.register import AgentFactory
    store_config = {
        "class": "DataBase",
        "index_config": {
            "embed_type": "all-MiniLM-L6-v2",
            "fields": None
        }
    }
    store = AgentFactory.register_store(store_config=store_config)
    retriever = MemoryManager(
        dsl='cce', agent='debugger', model=None, store=store)
    info = retriever.update(
        'get', query="CCE kernel for computing sum of exponentials per row ")
    print(info)
