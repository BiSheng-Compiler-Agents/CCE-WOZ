import sys
sys.path.insert(0, '.')

from pathlib import Path
from smolagents import Tool
import os
from kernel_mas import OUTPUT_PATH
import textwrap

class FileLoadTool(Tool):
    """
    A tool that loads files
    """
    name = "file_load_tool"
    description = "A tool that opens a file and loads its content into a string. It takes a file name as input \
                    and returns the file's content as a string."
    inputs = {
        "file_name": {"type": "string", "description": "The name of the file to be opened."}
    }
    output_type = "string"

    def __init__(self, kernel_path: str,
                  experiment: str, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.kernel_path = kernel_path
        self.experiment = experiment

    def forward(self, file_name: str) -> str:
        """
        Opens the python file at the given path and loads its content into a string

        Args:
            file_name (str): The name of the file to be opened.

        Returns:
            str: The content of the file as a string
        """
        # Convert the file path to a Path object
        kernel_dir = os.path.dirname(self.kernel_path)
        file_path = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir, file_name)
        file_path = Path(file_path)

        # Check if path exists
        if not file_path.exists():
            raise FileNotFoundError(
                f"File with name '{file_name}' does not exist.")

        # Check if file exists
        if not file_path.is_file():
            raise ValueError(
                f"The argument file_name with value '{file_name}' does not point to a file.")

        with open(file_path, 'r', encoding='utf-8') as file:
            file_content = file.read()
        return "\n==== Loaded file content: ====\n" + file_content
    
class FileSaveTool(Tool):
    name = "file_save_tool"
    description = "A tool that saves string into a file. The inputs are the content that should be saved and the file name.\
    The output is the path to the saved file."
    inputs = {
        "content": {
            "type": "string",
            "description": "The string content to be saved."
        },
        "file_name": {
            "type": "string",
            "description": "Name of the file that should save the content."
        },
    }
    output_type = "string"

    def __init__(self, agent: str, kernel_path: str,
                  experiment: str, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.agent = agent
        self.kernel_path = kernel_path
        self.experiment = experiment

    def forward(self, content: str, file_name: str) -> str:
        if self.agent == "debugger" and os.path.splitext(file_name)[-1] != '.cpp':
            raise Exception(textwrap.dedent('''
                                            You can only save host codes in a file with cpp extension!
                                            DO NOT attempt to save cce kernel codes.
                                            ''')) 
           
        kernel_dir = os.path.dirname(self.kernel_path)
        output_dir = os.path.join(OUTPUT_PATH, self.experiment, kernel_dir)
        os.makedirs(output_dir, exist_ok=True)  
        file_path = os.path.join(output_dir, file_name)
        file_path = Path(file_path)
        with open(file_path, 'w', encoding='utf-8') as file:
            file.write(content)

        return f"Content saved successfully in {file_name}." 