import logging
import os
from pathlib import Path

def set_logger():
    """
    Configures the logger to print out the log into a log file

    """
    logdir = os.path.join(Path(__file__).parent.parent, 'logs')
    os.makedirs(logdir, exist_ok=True)
    file_name = os.path.join(logdir, 'log.txt')
    logging.basicConfig(
        level=logging.INFO,  
        format='%(asctime)s - %(levelname)s - %(message)s',  
        handlers=[
            logging.FileHandler(file_name, mode='w'),  # mode w for overwriting the log file
            logging.StreamHandler()
        ]
    )
