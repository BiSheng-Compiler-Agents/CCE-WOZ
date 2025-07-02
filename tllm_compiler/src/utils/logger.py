import os
from pprint import pformat
from enum import Enum
from datetime import datetime
import time
from pathlib import Path

LOGS_PATH = Path(__file__).parent.parent.parent / 'logs'


class LogLevel(Enum):
    INFO = 0
    WARNING = 1
    ERROR = 2


class BufferedLogger:
    def __init__(self) -> None:
        self.logs = []

    def log(self, message: str, level: str = LogLevel.INFO) -> None:
        self.logs.append((level, message))


class Logger:   
    def __init__(self, config: dict, config_name: str) -> None:
        self.config_name = config_name
        self.print_to_console_enabled = config.get('print_to_console', False)

        self.timestamp = datetime.now().strftime('%Y-%m-%d_%H:%M:%S')
        log_filepath = f'{str(LOGS_PATH)}/{self.config_name}_{self.timestamp}.log'
        os.makedirs(os.path.dirname(log_filepath), exist_ok=True)
        self.log_file = open(log_filepath, "a", encoding="utf-8")

        self.log(f'Log file initialized at {log_filepath}')
        print(f'Log file initialized at {log_filepath}')
        self.log(f'Configuration for {config_name}\n{pformat(config)}\n', print_to_console=True)

    def log(self, message, level: LogLevel = LogLevel.INFO, print_to_console=False) -> None:
        log_entry = f"{time.ctime()} - {level.name}: {message}\n"
        self.log_file.write(log_entry)
        self.log_file.flush()  # Ensure log is written to disk immediately [slight perf hit]
        if self.print_to_console_enabled and (print_to_console or level == LogLevel.WARNING or level == LogLevel.ERROR):
            print(log_entry, end='', flush=True)

    def close(self) -> None:
        if not self.log_file.closed:
            self.log("Closing the logger")
            self.log_file.close()
