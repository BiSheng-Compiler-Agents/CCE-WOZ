import sys
sys.path.insert(0, '.')

import logging
import os
from pathlib import Path
from kernel_mas import LOG_PATH

def set_logger(dirname: str, name:str, level=logging.INFO) -> None:
    """
    Configures the root logger to print out the log into a log file
    """
    os.makedirs(os.path.join(LOG_PATH, dirname), exist_ok=True)
    file_name = os.path.join(LOG_PATH, dirname, f'{name}.txt')
    logging.basicConfig(
        level=level,  
        format='%(asctime)s - %(levelname)s - %(filename)s - %(funcName)s - %(message)s',  
        handlers=[
            logging.FileHandler(file_name, mode='w'),  # mode w for overwriting the log file
        ]
    )

def get_logger(name: str, level=logging.INFO, enable_console: bool = True):
    """
    Enable console logging 
    """
    logger = logging.getLogger(name)
    if enable_console:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(level)
        stream_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(filename)s - %(funcName)s - %(message)s')
        stream_handler.setFormatter(stream_formatter)
        logger.addHandler(stream_handler)

    return logger
