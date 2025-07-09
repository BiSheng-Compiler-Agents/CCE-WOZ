import logging
import os
from pathlib import Path
from kernel_mas import LOG_PATH

def set_logger(experiment_name: str):
    """
    Configures the logger to print out the log into a log file

    """
    os.makedirs(LOG_PATH, exist_ok=True)
    file_name = os.path.join(LOG_PATH, f'{experiment_name}.txt')
    logging.basicConfig(
        level=logging.INFO,  
        format='%(asctime)s - %(levelname)s - %(filename)s - %(funcName)s - %(message)s',  
        handlers=[
            logging.FileHandler(file_name, mode='w'),  # mode w for overwriting the log file
        ]
    )
