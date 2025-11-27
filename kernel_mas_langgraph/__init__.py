import sys
sys.path.insert(0, '.')

from pathlib import Path
from enum import auto, Enum

CONFIG_PATH = Path(__file__).parent / 'configs'
PROMPT_PATH = Path(__file__).parent / 'prompts'
DATASET_PATH = Path(__file__).parent / 'datasets'
OUTPUT_PATH = Path(__file__).parent / 'outputs'
LOG_PATH = Path(__file__).parent / 'logs'
DOCUMENT_PATH = Path(__file__).parent / 'documents'
KERNEL_PATH = Path(__file__).parent / 'kernels'
DATABASE_PATH = Path(__file__).parent / 'database'
PARTITION = {
    "manager": 0,
    "translator": 0,
    "memory_translator": 0,
    "optimizer": 0,
    "optimizer_manager": 0,
}
STATE_TRACKER = {
    "manager": 0,
    "translator": 0,
    "memory_translator": 0,
    "optimizer_manager": 0,
    "optimizer": 0,
    "debugger": 0,
    "tester": 0
}
class AgentState(Enum):
    DEFAULT = auto()
    INIT = auto()
    PLAN = auto()
    COMPILED = auto()
    DEBUGGING = auto()
    DEBUGGED = auto()
    CORRECT = auto()
    TESTING_INIT = auto()
    TESTING_COMPILED = auto()

STATES = {
    "manager": AgentState.DEFAULT,
    "translator": AgentState.DEFAULT,
    "memory_translator": AgentState.DEFAULT,
    "optimizer_manager": AgentState.DEFAULT,
    "optimizer": AgentState.DEFAULT,
    "debugger": AgentState.DEFAULT,
    "tester": AgentState.DEFAULT
}