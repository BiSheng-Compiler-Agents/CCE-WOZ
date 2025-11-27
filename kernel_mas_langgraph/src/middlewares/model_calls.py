from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from typing import Callable

@wrap_model_call
def select_tools(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Middleware to select relevant tools based on state/context."""
    # Select a small, relevant subset of tools based on state/context
    # relevant_tools = select_relevant_tools(request.state, request.runtime)
    # return handler(request.override(tools=relevant_tools))
    pass

@wrap_model_call
def dynamic_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    # Use different model based on conversation length
#    if len(request.messages) > 10:
#        model = complex_model
#     else:
#        model = simple_model
#     return handler(request.override(model=model))
    pass

@wrap_model_call
def add_context(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    # Always work with content blocks
    # new_content = list(request.system_message.content_blocks) + [
    #     {"type": "text", "text": "Additional context."}
    # ]
    # new_system_message = SystemMessage(content=new_content)
    # return handler(request.override(system_message=new_system_message))
    pass