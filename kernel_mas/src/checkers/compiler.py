import sys
sys.path.insert(0, '.')

import textwrap
from kernel_mas.src.tools import SyntaxVerifier
import logging

logger = logging.getLogger(__name__)

def is_compilable(final_answer: str, agent_memory=None, flags=None) -> bool:
    compile_result = SyntaxVerifier.compile(final_answer, **flags)
    if compile_result['status']:
        return True
    else:
        # raise compiler error instead of returning False for additional info
        logger.error(compile_result['compiler_stderr'])
        raise Exception(compile_result['compiler_stderr']) # logging does not send error to the LLM. Must raise an error