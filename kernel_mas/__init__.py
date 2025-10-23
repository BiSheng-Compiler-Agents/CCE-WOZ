import sys
sys.path.insert(0, '.')

from pathlib import Path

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
    "optimizer": 0,
    "optimizer_manager": 0,
    "memory_translator": 0,
}