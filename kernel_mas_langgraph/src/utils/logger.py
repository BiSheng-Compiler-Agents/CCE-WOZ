from graphviz import Digraph
import re
from rich.panel import Panel
from rich.console import Console
from enum import IntEnum
from kernel_mas import LOG_PATH
import os
import logging
import sys
sys.path.insert(0, '.')


def set_logger(dirname: str, name: str, level=logging.INFO) -> None:
    """
    Configures the root logger to print out the log into a log file
    """
    os.makedirs(os.path.join(LOG_PATH, dirname), exist_ok=True)
    file_name = os.path.join(LOG_PATH, dirname, f'{name}.txt')
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(filename)s - %(funcName)s - %(message)s',
        handlers=[
            # mode w for overwriting the log file
            logging.FileHandler(file_name, mode='w'),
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
        stream_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(filename)s - %(funcName)s - %(message)s')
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
            r"bold|red|green|blue|yellow|magenta|cyan|white|black|italic|dim|\s|#[0-9a-fA-F]{6}",
            "",
            content)
        return f"\\[{content}\\]" if cleaned.strip() else f"[{content}]"

    return re.sub(r"\[([^\]]*)\]", replace_bracketed_content, text)


class AgentLogger:
    def __init__(self, level: LogLevel = LogLevel.INFO,
                 console: Console | None = None):
        self.level = level
        if console is None:
            self.console = Console()
        else:
            self.console = console

    def log(self, *args, level: int | str |
            LogLevel = LogLevel.INFO, **kwargs) -> None:
        """Logs a message to the console.

        Args:
            level (LogLevel, optional): Defaults to LogLevel.INFO.
        """
        if isinstance(level, str):
            level = LogLevel[level.upper()]
        if level <= self.level:
            self.console.print(*args, **kwargs)

    def log_error(self, error_message: str) -> None:
        self.log(escape_code_brackets(error_message),
                 style="bold red", level=LogLevel.ERROR)

    def log_task(self, content: str, title: str,
                 level: LogLevel = LogLevel.INFO) -> None:
        self.log(
            Panel(
                f"\n[bold]{escape_code_brackets(content)}\n",
                title=f"[bold]New run - {title}",
                subtitle=None,
                border_style="yellow",
                subtitle_align="left",
            ),
            level=level,
        )

    def log_human_messages(self, content: str,
                           level: LogLevel = LogLevel.INFO) -> None:
        match = re.search(r'=+\s+Human\s+Message\s+=+', content)
        if match:
            _, end = match.span(0)
            content = content[end:]
        self.log(
            Panel(
                f"\n[bold]{escape_code_brackets(content)}\n",
                title="[bold]Human Message",
                subtitle=None,
                subtitle_align="left",
            ),
            level=level,
        )

    def log_ai_messages(self, content: str, usage_metadata: dict,
                        level: LogLevel = LogLevel.INFO) -> None:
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
                f"\n{escape_code_brackets(content)}\n",
                title="[bold]AI Message",
                subtitle=subtitle,
                border_style="green",
                subtitle_align="left",
            ),
            level=level,
        )

    def log_tool_messages(self, content: str,
                          level: LogLevel = LogLevel.INFO) -> None:
        match = re.search(r'=+\s+Tool\s+Message\s+=+', content)
        if match:
            _, end = match.span(0)
            content = content[end:]
        self.log(
            Panel(
                f"\n{escape_code_brackets(content)}\n",
                title="[bold]Tool Message",
                border_style="cyan",
            ),
            level=level,
        )

    def log_final_answer(self, content: str, title: str,
                         level: LogLevel = LogLevel.INFO) -> None:
        self.log(
            Panel(
                f"\n{escape_code_brackets(content)}\n",
                title=f"[bold]Final Answer - {title}",
                border_style="magenta",
            ),
            level=level,
        )

    def visualize_agent_system(self, root_agent_config: dict, dot=None):
        if dot is None:
            dot = Digraph(comment="Multi-Agent System")
            dot.attr(rankdir='LR')

        # Add the root agent node
        root_agent_name = root_agent_config["class"]
        root_agent_args = root_agent_config.get("params", {})
        agent_id = str(id(root_agent_config))  # unique per agent config dict
        dot.node(agent_id, f"Agent: {root_agent_name}",
                 shape="box", style="filled", color="lightblue")

        # Add tools
        tools = root_agent_args.get("tools", [])
        for tool in tools:
            tool_name = tool.get("class", "UnknownTool")
            tool_id = str(id(tool))
            dot.node(tool_id,
                     f"Tool: {tool_name}",
                     shape="ellipse",
                     style="filled",
                     color="darkorange",
                     fillcolor="orange"
                     )
            dot.edge(agent_id, tool_id, label="calls")

        # Add subagents
        managed_agents = root_agent_args.get("managed_agents", [])
        for managed in managed_agents:
            sub_agent_name = managed.get("class", "SubAgent")
            sub_agent_id = str(id(managed))

            # Create a subgraph for the subagent
            with dot.subgraph(name=f"cluster_{sub_agent_id}") as sa:
                # sa.attr(label=sub_agent_name, style='dashed', color='lightgreen')
                sa.attr(label=sub_agent_name,
                        style='filled',
                        fillcolor='#90EE9030',
                        color='darkgreen'
                        )
                self.visualize_agent_system(managed, dot=sa)

            # Connect parent agent to sub-agent cluster root node
            dot.edge(agent_id, sub_agent_id, label="calls")

        return dot
