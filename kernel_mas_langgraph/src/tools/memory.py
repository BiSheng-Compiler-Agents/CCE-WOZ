import sys
sys.path.insert(0, '.')

from typing import *
from pathlib import Path
import os
from kernel_mas_langgraph import DATASET_PATH, OUTPUT_PATH
import textwrap
from langchain.tools import tool, ToolRuntime
from kernel_mas_langgraph.src.tools import BaseTool, CCECTool, CorrectnessTool
from kernel_mas_langgraph.src.utils import get_logger, find_host_code
import tempfile
import shutil
from textwrap import dedent
import re
from langgraph.types import Command
from pydantic import BaseModel, Field
from kernel_mas_langgraph.src.states import TranslatorFSM
from langchain.tools import InjectedToolCallId
from typing import Annotated
from langchain.messages import ToolMessage
from langchain.agents.middleware import hook_config
from langmem import create_manage_memory_tool, create_search_memory_tool, create_memory_manager, create_memory_store_manager
from kernel_mas_langgraph.src.models import ChatOpenAI
from langmem.knowledge.extraction import _MEMORY_INSTRUCTIONS, MemoryPhase, MemoryStoreManagerInput, SearchItem
from langgraph.func import entrypoint
from langchain.messages import AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

class AgentMemory(BaseModel):
    """Store the agent's intemediate information"""
    category: str
    preference: str
    context: str


class ArgsSchema(BaseModel):
    answer: str = Field(..., description="The final cce code to output without any additional text around it.")

logger = get_logger(__name__, enable_console=True)

class MemoryManager(BaseTool):
    def __init__(self,
                openai_api_base: str,
                model: str,
                kernel: str,
                agent: str,
                store: BaseStore,   
                openai_api_key: str = "EMPTY", 
                temperature: float = 0.7,
                max_tokens: int = 10000,
                top_p: float = 0.8,
                query_limit: int = 5,
                ):
        
        self.kernel = kernel 
        self.agent = agent
        model = ChatOpenAI(openai_api_base=openai_api_base,
                           openai_api_key=openai_api_key,
                           model=model,
                           temperature=temperature,
                           max_tokens=max_tokens,
                           top_p=top_p
                           )


        # searches, updates, deletes, add new entries ot the dataabse based on extracted strucutred memories from conversations
        self.memory_manager = create_memory_store_manager(model,
                                                          schemas=[AgentMemory],
                                                          instructions=_MEMORY_INSTRUCTIONS,
                                                          default=None,
                                                          default_factory=None,
                                                          enable_inserts=True,
                                                          enable_deletes=False,
                                                          query_model=None, # If none uses primary model
                                                          query_limit=query_limit,
                                                          namespace=("memories", "{kernel}", "{agent}"),
                                                          store=store,
                                                          phases=[])
        
    def update_memory(self, messages: List[AnyMessage], max_steps: int = 1) -> list[dict]:
        manager_input = MemoryStoreManagerInput(messages=messages, max_steps=max_steps)
        config: RunnableConfig = {"configurable": {"kernel": self.kernel, "agent": self.agent}}
        new_puts = self.memory_manager.invoke(manager_input, config)

        return new_puts
    
    def search_memory(self, query: str, limit: int = 10) -> list[SearchItem]:
        config: RunnableConfig = {"configurable": {"kernel": self.kernel, "agent": self.agent}}
        results = self.memory_manager.search(query=query, limit=limit, config=config)
    
        return results
        
    async def asearch_memory(self, query: str, limit: int = 10) -> list[SearchItem]:
        config: RunnableConfig = {"configurable": {"kernel": self.kernel, "agent": self.agent}}
        results = await self.memory_manager.asearch(query=query, limit=limit, config=config)
    
        return results

    @property
    def tool_call(self):
        raise NotImplementedError
    
if __name__ == "__main__":
    import asyncio
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.store.postgres import PostgresStore  
    DB_URI = "postgresql://s00929845:temp4now%21@ptlaby10:5432/s00929845"

    store_cm = PostgresStore.from_conn_string(DB_URI)
    store = store_cm.__enter__()
    store.setup()
    mm = MemoryManager(openai_api_base="http://ptlaby32.rnd.huawei.com:3261/v1",
                  model="/home/s00929845/base_llm_models/Qwen3-Coder-30B-A3B-Instruct/",
                  kernel="test", agent="test", store=store)
    results = mm.search_memory(query="An example for vector add")
    # results = asyncio.run(mm.asearch_memory(query="An example for vector add"))
    # loop = asyncio.new_event_loop()
    # asyncio.set_event_loop(loop)
    # task = loop.create_task(mm.asearch_memory(query="An example for vector add"))
    # loop.run_until_complete(asyncio.sleep(0)) 
    # while not task.done():
    #     print("Async task still running")
    #     await asyncio.sleep(0.1)
    # print("Async task finished:", task.result())

    print("Ready:", results)
    store_cm.__exit__(None, None, None)

