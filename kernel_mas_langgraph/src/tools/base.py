from abc import ABC, abstractmethod


class BaseTool(ABC):
    def __init__(self):
        super().__init__()

    @property
    @abstractmethod
    def tool_call(self) -> str:
        """This method must be implemented in child classes that uses @tool decorator to create a langchain tool.   `"""
        pass
