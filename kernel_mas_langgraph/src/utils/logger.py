import sys
sys.path.insert(0, '.')

import logging
import os
from pathlib import Path
from kernel_mas import LOG_PATH
from enum import IntEnum

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.tree import Tree
import json
import re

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

class LogLevel(IntEnum):
    OFF = -1  # No output
    ERROR = 0  # Only errors
    INFO = 1  # Normal output (default)
    DEBUG = 2  # Detailed output

def escape_code_brackets(text: str) -> str:
    """Escapes square brackets in code segments while preserving Rich styling tags."""

    def replace_bracketed_content(match):
        content = match.group(1)
        cleaned = re.sub(
            r"bold|red|green|blue|yellow|magenta|cyan|white|black|italic|dim|\s|#[0-9a-fA-F]{6}", "", content
        )
        return f"\\[{content}\\]" if cleaned.strip() else f"[{content}]"

    return re.sub(r"\[([^\]]*)\]", replace_bracketed_content, text)


class AgentLogger:
    def __init__(self, level: LogLevel = LogLevel.INFO, console: Console | None = None):
        self.level = level
        if console is None:
            self.console = Console()
        else:
            self.console = console

    def log(self, *args, level: int | str | LogLevel = LogLevel.INFO, **kwargs) -> None:
        """Logs a message to the console.

        Args:
            level (LogLevel, optional): Defaults to LogLevel.INFO.
        """
        if isinstance(level, str):
            level = LogLevel[level.upper()]
        if level <= self.level:
            self.console.print(*args, **kwargs)

    def log_error(self, error_message: str) -> None:
        self.log(error_message, style="bold red", level=LogLevel.ERROR)

    def log_markdown(self, content: str, title: str | None = None, level=LogLevel.INFO, style="yellow") -> None:
        markdown_content = Syntax(
            content,
            lexer="markdown",
            theme="github-dark",
            word_wrap=True,
        )
        if title:
            self.log(
                Group(
                    Rule(
                        "[bold italic]" + title,
                        align="left",
                        style=style,
                    ),
                    markdown_content,
                ),
                level=level,
            )
        else:
            self.log(markdown_content, level=level)

    def log_code(self, title: str, content: str, level: int = LogLevel.INFO) -> None:
        self.log(
            Panel(
                Syntax(
                    content,
                    lexer="python",
                    theme="monokai",
                    word_wrap=True,
                ),
                title="[bold]" + title,
                title_align="left",
                box=box.HORIZONTALS,
            ),
            level=level,
        )

    def log_rule(self, title: str, level: int = LogLevel.INFO) -> None:
        self.log(
            Rule(
                "[bold]" + title,
                characters="━",
                style="yellow",
            ),
            level=LogLevel.INFO,
        )

    def log_task(self, content: str, title: str, level: LogLevel = LogLevel.INFO) -> None:
        self.log(
            Panel(
                f"\n[bold]{content}\n",
                title=f"[bold]New run - {title}",
                subtitle=None,
                border_style="yellow",
                subtitle_align="left",
            ),
            level=level,
        )

    def log_raw_messages(self, messages: list[dict], level: LogLevel = LogLevel.DEBUG) -> None:
        messages_as_string = "\n".join([json.dumps(dict(message), indent=4) for message in messages])
        self.log(
            Syntax(
                messages_as_string,
                lexer="markdown",
                theme="github-dark",
                word_wrap=True,
            ),
            level=level,
        )

    def log_ai_messages(self, content: str, usage_metadata: dict, level: LogLevel = LogLevel.INFO) -> None:
        match = re.search(r'=+\s+Ai\s+Message\s+=+', content)
        if match:
            _, end = match.span(0)
            content = content[end:]
        input_tokens = usage_metadata.get('input_tokens', None)
        output_tokens = usage_metadata.get('output_tokens', None)
        total_tokens = usage_metadata.get('total_tokens', None)
        subtitle = f'Input tokens: {input_tokens} - Output tokens: {output_tokens} - Total tokens: {total_tokens}'
        self.log(
            Panel(
                f"\n{content}\n",
                title="[bold]AI Message",
                subtitle=subtitle,
                border_style="green",
                subtitle_align="left",
            ),
            level=level,
        )

    def log_tool_messages(self, content: str, level: LogLevel = LogLevel.INFO) -> None:
        match = re.search(r'=+\s+Tool\s+Message\s+=+', content)
        if match:
            _, end = match.span(0)
            content = content[end:]
        self.log(
            Panel(
                f"\n{content}\n",
                title="[bold]Tool Message",
                border_style="cyan",
            ),
            level=level,
        )

    def log_final_answer(self, content: str, title: str, level: LogLevel = LogLevel.INFO) -> None:
        self.log(
            Panel(
                f"\n{content}\n",
                title=f"[bold]Final Answer - {title}",
                border_style="magenta",
            ),
            level=level,
        )
