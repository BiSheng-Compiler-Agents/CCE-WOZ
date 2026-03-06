from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import tool, ToolRuntime
from langchain_core.runnables import RunnableConfig

model = ChatOpenAI(
    openai_api_base="http://ptlaby32.rnd.huawei.com:3261/v1", 
    openai_api_key="EMPTY", 
    temperature=0.7,
    max_tokens=10000,
    top_p=0.8,
    model="/home/s00929845/base_llm_models/Qwen3-Coder-30B-A3B-Instruct/",
    extra_body={
        "top_k": 20,
        "repetition_penalty": 1.05
    }
)

agent1_graph = create_agent(
    model=model,
    checkpointer=None,
)

# False: No persistence for subgraphs even though parent has checkpoint
# True: Still no persisting!
# Passing config when invoking subagent only works when we set checkpointer to InMemorySaver()
# None: Inherits parents checkpointer. Does not matter if we pass runtime.config (parent's config) to invoke. 
# The states won't persist in this case across invokations but agent history will be available after invokation.
# InMemorySaver(): If config is not passed during invoke, same behaviour as setting to None. 
# If we pass a separate RunnableConfig, the states of subgraphs will be persisted across invokations. Same as root agents.
# In this case, the agents will see previous invokations history. However, it will only see the latest snapshot. 
# So, if an update is made, the last snapshot history may not contain messages from all the invokations and the next invokation will only see the latest messages.  
# If we use same thread_id for config of all agents we can see their individual snapeshots using a single config object
# With different thread_ids each agent should use its own config object to view snapshots 


@tool(name_or_callable="agent1")
def agent1(task: str, runtime: ToolRuntime):
    """
    An agent that can write jokes about a subject
    
    :param task: Task description
    :type task: str
    """
    config: RunnableConfig = {"configurable": {"thread_id": 2}}
    result = agent1_graph.invoke({"messages": task})

    states1 = list(agent1_graph.get_state_history(runtime.config))
    print(states1)

    return result["messages"][-1].content



agent2_graph = create_agent(
    model=model,
    tools=[agent1],
    checkpointer=InMemorySaver(),
)

config: RunnableConfig = {"configurable": {"thread_id": 1}}
result = agent2_graph.invoke(
    {"messages": "Give agent1 a subject to write a joke about it with a clear task description. I don't want dad type jokes, I want a very funny joke to make my day!"},
    config
    )
print(result["messages"][-1].content)
