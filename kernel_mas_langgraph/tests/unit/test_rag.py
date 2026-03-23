import pytest
from kernel_mas_langgraph.src.tools import (
    FileExampleRetrieverTool,
    StoreExampleRetrieverTool,
    FileInstructionRetrieverTool,
    StoreInstructionRetrieverTool,
    FileHostRetrieverTool,
    StoreHostRetrieverTool
)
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
def file_example_retriever1():
    retriever = FileExampleRetrieverTool(
        doc_paths=[
            "triton2cce/kernels/translator_example_kernels.jsonl",
            "triton2cce/kernels/optimizer_example_kernels.jsonl",
            "triton2triton/kernels/translator_example_kernels.jsonl",
            "triton2triton/kernels/optimizer_example_kernels.jsonl"
        ],
        split=False,
        topk=1,
        retriever='bm25'
    )
    
    return retriever

@pytest.fixture
def file_example_retriever2():
    retriever = FileExampleRetrieverTool(
        doc_paths=[
            "triton2cce/kernels/translator_example_kernels.jsonl",
            "triton2cce/kernels/optimizer_example_kernels.jsonl",
            "triton2triton/kernels/translator_example_kernels.jsonl",
            "triton2triton/kernels/optimizer_example_kernels.jsonl"
        ],
        split=False,
        topk=1,
        retriever='tfidf'
    )
    
    return retriever

@pytest.fixture
def file_example_retriever3():
    retriever = FileExampleRetrieverTool(
        doc_paths=[
            "triton2cce/kernels/translator_example_kernels.jsonl",
            "triton2cce/kernels/optimizer_example_kernels.jsonl",
            "triton2triton/kernels/translator_example_kernels.jsonl",
            "triton2triton/kernels/optimizer_example_kernels.jsonl"
        ],
        split=False,
        topk=1,
        retriever='vector'
    )
    
    return retriever


@pytest.fixture
def file_instruction_retriever():
    retriever = FileInstructionRetrieverTool(
        doc_path="triton2cce/docs/vector_instructions.yaml")
    
    return retriever


@pytest.fixture
def file_host_retriever():
    retriever = FileHostRetrieverTool(
        doc_paths=[
            "triton2cce/kernels/tester_example_host.jsonl",
            "triton2triton/kernels/tester_example_host.jsonl",
        ],
        split=False,
        topk=1,
        retriever='bm25'
    )

    return retriever


@pytest.fixture
def store_example_retriever():
    retriever = StoreExampleRetrieverTool(
        dsl='cce',
        agent='translator',
        store=store
    )
    
    return retriever


@pytest.fixture
def store_instruction_retriever():
    retriever = StoreInstructionRetrieverTool(
        dsl='cce',
        agent='translator',
        store=store
    )
    
    return retriever


@pytest.fixture
def store_host_retriever():
    retriever = StoreHostRetrieverTool(
        dsl='cce',
        agent='tester',
        store=store
    )
    
    return retriever


def test_file_example_retriever1(file_example_retriever1):
    file_example_retriever1.retrieve('Example for add kernel')

def test_file_example_retriever2(file_example_retriever2):
    file_example_retriever2.retrieve('Example for add kernel')

def test_file_example_retriever3(file_example_retriever3):
    file_example_retriever3.retrieve('Example for add kernel')

def test_file_instruction_retriever1(file_instruction_retriever):
    file_instruction_retriever.retrieve("Guide for instruction 'exp'")

def test_file_host_retriever1(file_host_retriever):
    file_host_retriever.retrieve('Example host code for Ascend device')

def test_store_example_retriever1(store_example_retriever):
    store_example_retriever.invoke('get', query='Example for add kernel')

def test_store_instruction_retriever1(store_instruction_retriever):
    store_instruction_retriever.invoke('get', query="Guide for instruction 'exp'")

def test_store_host_retriever1(store_host_retriever):
    store_host_retriever.invoke('get', query='Example host code for Ascend device')