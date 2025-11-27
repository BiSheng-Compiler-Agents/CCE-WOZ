import sys
sys.path.insert(0, '.')

from pathlib import Path
import os
from kernel_mas_langgraph import OUTPUT_PATH
import textwrap
from langchain.tools import tool, BaseTool
from functools import partial
from kernel_mas_langgraph.src.tools import BaseTool

class FileLoadTool(BaseTool):
    def __init__(self, kernel_path: str, experiment: str, **kwargs):

        self.kernel_path = kernel_path
        self.experiment = experiment

    def _load(self, file_name: str) -> str:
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
    
    @property
    def tool_call(self):
        @tool(name_or_callable='file_load', parse_docstring=True)
        def wrapped_tool_call(file_name: str) -> str:
            """
            A tool that opens a file and loads its content into a string. It takes a file name as input and returns the file's content as a string.

            Args:
                file_name: The name of the file to be opened.
            """
            return self._load(file_name)

        return wrapped_tool_call
    
class FileSaveTool(BaseTool):
    def __init__(self, agent: str, kernel_path: str, experiment: str, **kwargs):

        self.agent = agent
        self.kernel_path = kernel_path
        self.experiment = experiment

    def _save(self, content: str, file_name: str) -> str:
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
    
    @property
    def tool_call(self):
        @tool(name_or_callable='file_save', parse_docstring=True)
        def wrapped_tool_call(content: str, file_name: str) -> str:
            """
            A tool that saves string into a file. The inputs are the content that should be saved and the file name. The output is the path to the saved file.
            
            Args:
                content: The string content to be saved.
                file_name: Name of the file that should save the content.
            """
            return self._save(content, file_name)

        return wrapped_tool_call
    

if __name__ == "__main__":
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
    openai_api_base="http://ptlaby32.rnd.huawei.com:3261/v1", 
    openai_api_key="EMPTY", 
    model="/home/s00929845/base_llm_models/Qwen3-Coder-30B-A3B-Instruct/", 
    temperature=0.7,
    max_tokens=10000,
    )
    file_tool = FileLoadTool(kernel_path='Triton_kernels/02-fused-softmax/02-fused-softmax.py', experiment='test_fsm')
    tools = [file_tool.tool_call]
    tools_by_name = {tool.name: tool for tool in tools}
    model_with_tools = model.bind_tools(tools=tools, tool_choice="syntax_verifier")
    print("hi")