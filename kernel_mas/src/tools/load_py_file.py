# ===- tools.py - Triton2CCE with Multi-step agent - Tools ---------------===//
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# ===----------------------------------------------------------------------------------------===//
from pathlib import Path
from smolagents import Tool
from rich.console import Console

console = Console(width=200)

class FileLoadTool(Tool):
    """
    A tool that load Triton kernel source code from a *.py file
    """
    name = "load_py_file"
    description = "A tool that opens a Python file and loads its content into a string. It takes a file path as input \
                    and returns the file as a string."
    inputs = {
        "file_path": {"type": "string", "description": "The path to the C file to be opened."}
    }
    output_type = "string"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, file_path: str):
        """
        Opens the python file at the given path and loads its content into a string

        Args:
            file_path (str): The path to the C file to be opened.

        Returns:
            str: The content of the C file as a string
        """
        # Convert the file path to a Path object
        file_path = Path(file_path)

        # Check if path exists
        if not file_path.exists():
            raise FileNotFoundError(
                f"The file at path '{file_path}' does not exist.")

        # Check if file exists
        if not file_path.is_file():
            raise ValueError(
                f"The path '{file_path}' does not point to a file.")

        with open(file_path, 'r', encoding='utf-8') as file:
            file_content = file.read()
        return (file_content, file_path)
