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