import pytest
from kernel_mas_langgraph.src.tools import MemoryManager
from kernel_mas_langgraph.src.register import AgentFactory

store_config = {
    "class": "DataBase",
    "index_config":{
        "embed_type": "all-MiniLM-L6-v2",
        "fields": None
    }
}
store = AgentFactory.register_store(store_config)

@pytest.fixture
def memory_manager():
    retriever = MemoryManager(
        dsl='cce',
        agent='translator',
        store=store
    )
    
    return retriever

def test_memory_manager1(memory_manager):
    _ = memory_manager.invoke('get', query='How to translate add kernel from Triton to cce')
