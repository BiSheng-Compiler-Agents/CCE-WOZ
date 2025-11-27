import os

cwd = os.getcwd()
head, tail = os.path.split(cwd)
assert tail == "t-llm-compiler", "Please run the tool from t-llm-compiler directory!"

import sys
sys.path.insert(0, '.')

import uuid

from typing_extensions import TypedDict, NotRequired
from typing import Annotated, Literal, Dict
from langgraph.graph import StateGraph, START, END, MessagesState
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver, MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.store.base import BaseStore
import os
import getpass
from langchain.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage, AnyMessage
from langgraph.graph.message import add_messages
from langgraph.types import Command
from langchain_core.prompts.chat import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langgraph.func import task
from langchain.tools import tool
from langchain.embeddings import init_embeddings
from pydantic import BaseModel, Field
from IPython.display import Image, display
import shutil
import logging
import tempfile
import subprocess
from functools import partial
from textwrap import dedent
from langgraph.types import RetryPolicy
from dataclasses import dataclass
from langgraph.config import get_stream_writer
from phoenix.otel import register
from kernel_mas_langgraph.src.tools import CCECTool
from langgraph.agents import create_agent

# configure the Phoenix tracer
tracer_provider = register(
  project_name="kernel_mas", # Default is 'default'
  auto_instrument=True # Auto-instrument your app based on installed OI dependencies
)
os.environ["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"
os.environ["REQUESTS_CA_BUNDLE"] = "/etc/ssl/certs/ca-certificates.crt"

# store.put(("user_123", "memories"), str(uuid.uuid4()), {"text": "I love pizza"})
# store.put(("user_123", "memories"), "2", {"text": "I am a plumber"})

# items = store.search(
#     ("user_123", "memories"), query="I'm hungry", limit=1
# )

# class TaskConfig(BaseModel):
#     mode: Literal["fast", "safe"] = Field("safe", description="Execution mode")
#     retries: int = Field(3, ge=0, le=10, description="Number of retry attempts")
# class WeatherInput(BaseModel):
#     """Input for weather queries."""
#     location: str = Field(description="City name or coordinates")
#     units: Literal["celsius", "fahrenheit"] = Field(
#         default="celsius",
#         description="Temperature unit preference"
#     )
#     include_forecast: bool = Field(
#         default=False,
#         description="Include 5-day forecast"
#     )

SYSTEM_PROMPT = dedent('''
    You are an expert assistant who can solve any task using tool calls. You will be given a task to solve as best you can.
    To do so, you have been given access to some tools.

    The tool call you write is an action: after the tool is executed, you will get the result of the tool call as an "observation".
    This Action/Observation can repeat N times, you should take several steps when needed.

    You can use the result of the previous action as input for the next action.
    The observation will always be a string: it can represent a file, like "image_1.jpg".
    Then you can use it as input for the next action.

    Here are the rules you should always follow to solve your task:
    1. Use `syntax_verifier` to get a compiler feedback. 

    If you fail to follow any of the rules, the answer will be considered invalid.

    You should pay attention to every detail in the example kernels you retrieve using `example_retriever` tool including but not limited to:
    1- How variables are declared in the function signature
    2- The function attributes
    3- How local variables are declared 
    4- How variable length arrays are defined
    5- How instructions in Triton are mapped to their corresponding cce instructions.  

    Now Begin!''').strip()

TRITON_CODE = dedent('''
    Translate the following Triton kernel to cce kernel:
    @triton.jit
    def add_kernel(x_ptr,  # *Pointer* to first input vector.
                y_ptr,  # *Pointer* to second input vector.
                output_ptr,  # *Pointer* to output vector.
                n_elements,  # Size of the vector.
                BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
                # NOTE: `constexpr` so it can be used as a shape value.
                ):
        # There are multiple 'programs' processing different data. We identify which program
        # we are here:
        pid = tl.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
        # This program will process inputs that are offset from the initial data.
        # For instance, if you had a vector of length 256 and block_size of 64, the programs
        # would each access the elements [0:64, 64:128, 128:192, 192:256].
        # Note that offsets is a list of pointers:
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        # Create a mask to guard memory operations against out-of-bounds accesses.
        mask = offsets < n_elements
        # Load x and y from DRAM, masking out any extra elements in case the input is not a
        # multiple of the block size.
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x + y
        # Write x + y back to DRAM.
        tl.store(output_ptr + offsets, output, mask=mask)''').strip()

class OverallState(MessagesState):
    compiled: bool 

model = ChatOpenAI(
    openai_api_base="http://ptlaby32.rnd.huawei.com:3261/v1", 
    openai_api_key="EMPTY", 
    model="/home/s00929845/base_llm_models/Qwen3-Coder-30B-A3B-Instruct/", 
    temperature=0.7,
    max_tokens=10000,
    frequency_penalty=1.05
    )

compiler_options = {
    "compiler_flags": ["-c", "--cce-aicore-only", "-O2", "-std=c++17",
    "--cce-aicore-arch=dav-m300",
    "-mllvm", "-cce-aicore-function-stack-size=16000",
    "-mllvm", "-cce-aicore-fp-ceiling=2",
    "-mllvm", "-cce-aicore-record-overflow=false",
    "--cce-auto-sync",
    "-mllvm", "-api-deps-filter"],
    "includes": ["/usr/include/c++/12",
    "/usr/include/x86_64-linux-gnu/c++/12"]
}       

ccec_tool = CCECTool(compiler_options)
tools = [ccec_tool.tool_call]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools=tools, tool_choice="syntax_verifier")

# def call_model(state: State):
#     # Search based on user's last message
#     items = store.search(
#         ("user_123", "memories"), query=state["messages"][-1].content, limit=2
#     )
#     memories = "\n".join(item.value["text"] for item in items)
#     memories = f"## Memories of user\n{memories}" if memories else ""
#     return {"topic": msg.content}

def translator_node(state: OverallState, store: BaseStore) -> OverallState:
    writer = get_stream_writer()
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    messages.extend(state["messages"])
    response = model_with_tools.invoke(messages)
    writer({"message": response})  

    return {"messages": [response]}

def tool_node(state: OverallState) -> OverallState: 
    result = []
    writer = get_stream_writer()
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        writer({"message": observation})
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))

    return {"messages": result}

def routing_function(state: OverallState) -> Literal["translator_node", END]:
    compiled = state.get("compiled", False)
    if compiled:
        return END
    
    return "translator_node"


# Build workflow
agent_builder = StateGraph(OverallState)

# Add nodes
agent_builder.add_node("translator_node", translator_node)
# workflow.add_node("translator_node", translator_node, retry_policy=RetryPolicy())
agent_builder.add_node("tool_node", tool_node)

# Add edges to connect nodes
agent_builder.add_edge(START, "translator_node")
agent_builder.add_edge("translator_node", "tool_node")
agent_builder.add_conditional_edges("tool_node", routing_function)

# Compile
embeddings = init_embeddings("sentence-transformers/all-MiniLM-L6-v2", provider="huggingface")
store = InMemoryStore(
    index={
        "embed": embeddings,
        "dims": 1536,
    }
)
checkpointer = InMemorySaver()
agent = agent_builder.compile()
config = {
    "configurable": {
        "thread_id": uuid.uuid4(),
    }
}

display(Image(agent.get_graph().draw_mermaid_png()))
agent.get_graph().draw_mermaid_png(output_file_path="my_agent.png")


# for chunk in agent.stream(
#     {"messages": {"role": "user", "content": TRITON_CODE}, "compiled": False},
#     config=config,
#     stream_mode="custom",  
# ):
#     try:
#         chunk['message'].pretty_print()
#     except AttributeError:
#         print(chunk['message'])


# states = list(agent.get_state_history(config))
# print(states)
# selected_state = states[1]
# new_config = agent.update_state(selected_state.config, values={"compiled": False})
# state = graph.invoke(None, new_config)

