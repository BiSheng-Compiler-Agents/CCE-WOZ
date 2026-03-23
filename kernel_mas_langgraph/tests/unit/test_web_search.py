import pytest
from kernel_mas_langgraph.src.tools import TritonLanguageTool, HelionLanguageTool

@pytest.fixture
def triton_web_search():
    searcher = TritonLanguageTool()
    
    return searcher

@pytest.fixture
def helion_web_search():
    searcher = HelionLanguageTool()

    return searcher

def test_triton_web_search1(triton_web_search):
    triton_web_search.search(query="Guide for instruction 'tile'")

def test_helion_web_search1(helion_web_search):
    helion_web_search.search(query="Guide for instruction 'tile'")