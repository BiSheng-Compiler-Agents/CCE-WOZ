# A base class defining the API of an LLM client
from typing import List, Dict


class ModelClientBase:
    """
    A base class defining the API of an LLM client
    """
    def get_supported_models(self) -> List[str]:
        raise NotImplementedError

    def generate(self, prompt: str, options: Dict = None, history: List[Dict] = [], return_history: bool = False) -> str:
        raise NotImplementedError
    
    def shutdown(self):
        pass
