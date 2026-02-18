import sys
sys.path.insert(0, '.')

from pathlib import Path

RECURSION_LIMIT = 1000
CONFIG_PATH = Path(__file__).parent / 'configs'
PROMPT_PATH = Path(__file__).parent / 'prompts'
DATASET_PATH = Path(__file__).parent / 'datasets'
OUTPUT_PATH = Path(__file__).parent / 'outputs'
LOG_PATH = Path(__file__).parent / 'logs'
DOCUMENT_PATH = Path(__file__).parent / 'documents'
LIB_PATH = Path(__file__).parent / 'libs'
DATABASE_PATH = Path(__file__).parent / 'database'
DB_URI = "postgresql://s00929845:temp4now%21@ptlaby07:5432/s00929845"
