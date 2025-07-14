# ===- tools.py - Triton2CCE with Multi-step agent - Tools ---------------===//
#
# Copyright (C) 2025. Huawei Technologies Co., Ltd. All rights reserved.
#
# ===----------------------------------------------------------------------------------------===//
import os
import difflib
from pathlib import Path
from smolagents import Tool
from rich.panel import Panel
from rich.syntax import Syntax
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


class FileSaveTool(Tool):
    name = "save_cce_file"
    description = "Save the generated CCE file. The input is a string represents the generated program.\
    The output is the path to the local file."
    inputs = {
        "cce_program": {
            "type": "string",
            "description": "The CCE program."
        },
        "destination_path": {
            "type": "string",
            "description": "The path to the CCE program."
        },
    }
    output_type = "string"

    def __init__(self, compare=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.compare = compare

    def forward(self, cce_program: str, destination_path: str) -> str:
        # Check if the file already exists
        if os.path.exists(destination_path):
            # Read the existing content
            with open(destination_path, "r") as file:
                existing_content = file.read()
            if self.compare:
                # Compare the existing content with the new content
                if existing_content == cce_program:
                    console.print(Panel("Content is identical. No need to save.", title="Info", style="blue"))
                    return False  # No changes needed
                else:
                    # Show the diff between existing and new content
                    console.print(Panel("The file already exists and its content differs from the new content.", title="Warning", style="yellow"))
                    console.print(Panel("Differences:", title="Diff", style="green"))
                    
                    # Generate a unified diff
                    diff = difflib.unified_diff(
                        existing_content.splitlines(),
                        cce_program.splitlines(),
                        fromfile="Existing Content",
                        tofile="New Content",
                        lineterm="",
                    )
                    
                    # Print the diff with syntax highlighting
                    diff_text = "\n".join(diff)
                    console.print(Syntax(diff_text, "diff", theme="monokai", line_numbers=True))
                    
                    # Prompt the user before overwriting
                    user_input = input("Do you want to overwrite it? (yes/no): ").strip().lower()
                    if user_input != "yes":
                        console.print(Panel("Save operation canceled.", title="Info", style="blue"))
        try:
            with open(destination_path, 'w', encoding='utf-8') as file:
                file.write(cce_program)
        except FileNotFoundError:
            return f"Destination path: {destination_path} doesn't exist."
        return f"Program saved successfully at {destination_path}." 

__all__ = [
    "FileLoadTool",
    "FileSaveTool",
]
