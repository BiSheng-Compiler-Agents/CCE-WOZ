from langchain.agents.middleware import ModelRequest, ModelResponse
from langgraph.runtime import Runtime
from typing import Any, Callable
from kernel_mas_langgraph.src.utils import AgentLogger
from enum import auto, Enum
from langchain.agents.middleware.types import AgentState, PrivateStateAttr
from typing import Annotated
from langchain.agents.middleware.types import AgentMiddleware


class FSMState(AgentState):
    fsm_state: Annotated[int | None, PrivateStateAttr]
    fsm_state_transition: Annotated[int | None, PrivateStateAttr]
    fsm_state_steps: Annotated[int | None, PrivateStateAttr]


class FSMStateTypes(Enum):
    TRITON_INIT = auto()
    CCE_INIT = auto()
    INIT = auto()
    COMPILED = auto()
    TESTED = auto()
    TRANSLATED = auto()
    MEMORY_TRANSLATED = auto()
    OPTIMIZED = auto()
    PARTITIONED = auto()
    COMBINED = auto()


FSM_CONFIG_CCE = {
    "manager": {
        "transitions": {
            FSMStateTypes.CCE_INIT: {
                0: FSMStateTypes.CCE_INIT,
            },
            FSMStateTypes.TRITON_INIT: {
                0: FSMStateTypes.TRITON_INIT,
                1: FSMStateTypes.TRANSLATED,
            },
            FSMStateTypes.TRANSLATED: {
                0: FSMStateTypes.TRANSLATED,
                1: FSMStateTypes.MEMORY_TRANSLATED,
            },
            FSMStateTypes.MEMORY_TRANSLATED: {
                0: FSMStateTypes.MEMORY_TRANSLATED,
            },
        },
        "valid_tools": {
            FSMStateTypes.CCE_INIT: ['optimizer_manager', 'optimizer'],
            FSMStateTypes.TRITON_INIT: ['translator_manager', 'translator'],
            FSMStateTypes.TRANSLATED: ['memory_translator'],
            FSMStateTypes.MEMORY_TRANSLATED: ['optimizer_manager', 'optimizer']
        }
    },
    "translator_manager": {
        "transitions": {
            FSMStateTypes.INIT: {
                0: FSMStateTypes.INIT,
                1: FSMStateTypes.PARTITIONED
            },
            FSMStateTypes.PARTITIONED: {
                0: FSMStateTypes.PARTITIONED,
                1: FSMStateTypes.TRANSLATED
            },
            FSMStateTypes.TRANSLATED: {
                0: FSMStateTypes.TRANSLATED,
                1: FSMStateTypes.COMBINED
            },
            FSMStateTypes.COMBINED: {
                0: FSMStateTypes.COMBINED,
            }
        },
        "valid_tools": {
            FSMStateTypes.INIT: ['partitioner'],
            FSMStateTypes.PARTITIONED: ['translator'],
            FSMStateTypes.TRANSLATED: ['combiner'],
            FSMStateTypes.COMBINED: ['episode_retriever', 'final_answer']
        }
    },
    "translator": {
        "transitions": {
            FSMStateTypes.INIT: {
                0: FSMStateTypes.INIT,
                1: FSMStateTypes.COMPILED,
            },
            FSMStateTypes.COMPILED: {
                0: FSMStateTypes.COMPILED,
                1: FSMStateTypes.TESTED,
                -1: FSMStateTypes.INIT
            },
            FSMStateTypes.TESTED: {
                0: FSMStateTypes.TESTED,
            },
        },
        "valid_tools": {
            FSMStateTypes.INIT: ['syntax_verifier', 'episode_retriever', 'example_retriever',
                                 'triton_language_search', 'instruction_retriever', 'file_load'],
            FSMStateTypes.COMPILED: ['tester'],
            FSMStateTypes.TESTED: ['final_answer', 'episode_retriever', 'example_retriever',
                                   'triton_language_search', 'instruction_retriever', 'file_load']
        }
    },
    "optimizer_manager": {
        "transitions": {
            FSMStateTypes.INIT: {
                0: FSMStateTypes.INIT,
                1: FSMStateTypes.PARTITIONED
            },
            FSMStateTypes.PARTITIONED: {
                0: FSMStateTypes.PARTITIONED,
                1: FSMStateTypes.OPTIMIZED
            },
            FSMStateTypes.OPTIMIZED: {
                0: FSMStateTypes.OPTIMIZED,
                1: FSMStateTypes.COMBINED
            },
            FSMStateTypes.COMBINED: {
                0: FSMStateTypes.COMBINED,
            }
        },
        "valid_tools": {
            FSMStateTypes.INIT: ['partitioner'],
            FSMStateTypes.PARTITIONED: ['optimizer'],
            FSMStateTypes.OPTIMIZED: ['combiner'],
            FSMStateTypes.COMBINED: ['episode_retriever', 'final_answer']
        }
    },
    "optimizer": {
        "transitions": {
            FSMStateTypes.INIT: {
                0: FSMStateTypes.INIT,
                1: FSMStateTypes.COMPILED,
            },
            FSMStateTypes.COMPILED: {
                0: FSMStateTypes.COMPILED,
                1: FSMStateTypes.TESTED,
                -1: FSMStateTypes.INIT
            },
            FSMStateTypes.TESTED: {
                0: FSMStateTypes.TESTED,
                -2: FSMStateTypes.INIT
            },
        },
        "valid_tools": {
            FSMStateTypes.INIT: ['syntax_verifier', 'episode_retriever', 'example_retriever',
                                 'instruction_retriever', 'file_load'],
            FSMStateTypes.COMPILED: ['tester'],
            FSMStateTypes.TESTED: ['debugger']
        }
    }
}

FSM_CONFIG_TRITON = {
    "manager": {
        "transitions": {
            FSMStateTypes.INIT: {
                0: FSMStateTypes.INIT,
                1: FSMStateTypes.TRANSLATED,
            },
            FSMStateTypes.TRANSLATED: {
                0: FSMStateTypes.TRANSLATED,
            },
        },
        "valid_tools": {
            FSMStateTypes.INIT: ['translator_manager', 'translator'],
            FSMStateTypes.TRANSLATED: ['optimizer_manager', 'optimizer']
        }
    },
    "translator_manager": {
        "transitions": {
            FSMStateTypes.INIT: {
                0: FSMStateTypes.INIT,
                1: FSMStateTypes.PARTITIONED
            },
            FSMStateTypes.PARTITIONED: {
                0: FSMStateTypes.PARTITIONED,
                1: FSMStateTypes.TRANSLATED
            },
            FSMStateTypes.TRANSLATED: {
                0: FSMStateTypes.TRANSLATED,
                1: FSMStateTypes.COMBINED
            },
            FSMStateTypes.COMBINED: {
                0: FSMStateTypes.COMBINED,
            }
        },
        "valid_tools": {
            FSMStateTypes.INIT: ['partitioner'],
            FSMStateTypes.PARTITIONED: ['translator'],
            FSMStateTypes.TRANSLATED: ['combiner'],
            FSMStateTypes.COMBINED: ['episode_retriever', 'final_answer']
        }
    },
    "translator": {
        "transitions": {
            FSMStateTypes.INIT: {
                0: FSMStateTypes.INIT,
                1: FSMStateTypes.COMPILED,
            },
            FSMStateTypes.COMPILED: {
                0: FSMStateTypes.COMPILED,
                1: FSMStateTypes.TESTED,
                -1: FSMStateTypes.INIT
            },
            FSMStateTypes.TESTED: {
                0: FSMStateTypes.TESTED,
            },
        },
        "valid_tools": {
            FSMStateTypes.INIT: ['syntax_verifier', 'episode_retriever',
                                 'example_retriever', 'triton_language_search',
                                 'helion_language_search', 'file_load'],
            FSMStateTypes.COMPILED: ['tester'],
            FSMStateTypes.TESTED: ['final_answer', 'episode_retriever',
                                   'example_retriever', 'triton_language_search',
                                   'helion_language_search', 'file_load']
        }
    },
    "optimizer_manager": {
        "transitions": {
            FSMStateTypes.INIT: {
                0: FSMStateTypes.INIT,
                1: FSMStateTypes.PARTITIONED
            },
            FSMStateTypes.PARTITIONED: {
                0: FSMStateTypes.PARTITIONED,
                1: FSMStateTypes.OPTIMIZED
            },
            FSMStateTypes.OPTIMIZED: {
                0: FSMStateTypes.OPTIMIZED,
                1: FSMStateTypes.COMBINED
            },
            FSMStateTypes.COMBINED: {
                0: FSMStateTypes.COMBINED,
            }
        },
        "valid_tools": {
            FSMStateTypes.INIT: ['partitioner'],
            FSMStateTypes.PARTITIONED: ['optimizer'],
            FSMStateTypes.OPTIMIZED: ['combiner'],
            FSMStateTypes.COMBINED: ['episode_retriever', 'final_answer']
        }
    },
    "optimizer": {
        "transitions": {
            FSMStateTypes.INIT: {
                0: FSMStateTypes.INIT,
                1: FSMStateTypes.COMPILED,
            },
            FSMStateTypes.COMPILED: {
                0: FSMStateTypes.COMPILED,
                1: FSMStateTypes.TESTED,
                -1: FSMStateTypes.INIT
            },
            FSMStateTypes.TESTED: {
                0: FSMStateTypes.TESTED,
                -2: FSMStateTypes.INIT
            },
        },
        "valid_tools": {
            FSMStateTypes.INIT: ['syntax_verifier', 'episode_retriever',
                                 'example_retriever', 'triton_language_search', 'file_load'],
            FSMStateTypes.COMPILED: ['tester'],
            FSMStateTypes.TESTED: ['debugger']
        }
    }
}

# can use hook_config in before model and after model middlewares to add conditional edges
# Available: end, tools, model
# state_schema in these decorators DO NOT overwrite agent's state_schema
# returning none in these function with stream_mode="values" breaks the flow. Must return dict.
# Any state schema defined in middlewares, is added to the global schema and can be accessed anywhere.
# Any return (key, value) key must be defined somewhere in schemas otherwise it won't persist.
# Can only jump between nodes in middlewares (not tools) by specifying
# can_jump_to


class FSM(AgentMiddleware):

    state_schema = FSMState

    def __init__(self, dsl: str, **kwargs):

        self.logger = AgentLogger()
        self.dsl = dsl
        if dsl == "triton":
            self.fsm_config = FSM_CONFIG_TRITON
        elif dsl == "cce":
            self.fsm_config = FSM_CONFIG_CCE
        else:
            raise ValueError(f"Unknown dsl: {dsl}")

    def before_model(self, state: AgentState,
                     runtime: Runtime) -> dict[str, Any]:
        """Update states of agents before sending model requests"""

        agent = runtime.context["agent"]
        default_val = FSMStateTypes.INIT
        if agent == "manager" and self.dsl == 'cce':
            input_type = runtime.context["input_type"]
            if input_type == '.py':
                default_val = FSMStateTypes.TRITON_INIT
            elif input_type == '.cce':
                default_val = FSMStateTypes.CCE_INIT
            else:
                raise ValueError(
                    f"Unknown value for input kernel file extenstion: {input_type}!")
        fsm_state = state.get("fsm_state", default_val)
        fsm_state_transition = state.get("fsm_state_transition", 0)
        fsm_state_steps = state.get("fsm_state_steps", -1)

        agent_fsm_config = self.fsm_config.get(agent, None)
        if agent_fsm_config:
            agent_fsm_config_transitions = agent_fsm_config["transitions"][fsm_state]
            if not agent_fsm_config_transitions.get(
                    fsm_state_transition, None):
                raise ValueError(
                    f"Unknown transition in state {fsm_state}: {fsm_state_transition}")
            new_fsm_state = agent_fsm_config_transitions[fsm_state_transition]
            if new_fsm_state != fsm_state:
                fsm_state = new_fsm_state
                fsm_state_transition = 0
                fsm_state_steps = 0

        fsm_state_steps += 1
        self.logger.log(
            f"Number of steps spent in state {fsm_state.name}: {fsm_state_steps}")

        # Must return values in order to update them, overwriting them inside
        # function does not change values in schema
        return {
            "fsm_state": fsm_state,
            "fsm_state_transition": fsm_state_transition,
            "fsm_state_steps": fsm_state_steps}

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Middleware to select relevant tools based on state/context."""
        # Select a small, relevant subset of tools based on state/context

        agent = request.runtime.context["agent"]
        fsm_state = request.state['fsm_state']
        relevant_tools = request.tools
        agent_fsm_config = self.fsm_config.get(agent, None)
        if agent_fsm_config:
            valid_tools = agent_fsm_config["valid_tools"][fsm_state]
            relevant_tools = list(
                filter(lambda x: x.name in valid_tools, request.tools))

        return handler(request.override(tools=relevant_tools))
