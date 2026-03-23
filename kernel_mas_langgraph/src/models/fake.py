from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
import typing
from collections.abc import Callable, Sequence
from typing import Any
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.language_models.base import LanguageModelInput
from langchain_core.messages import AIMessage


class CustomGenericFakeChatModel(GenericFakeChatModel):
    def bind_tools(
        self,
        tools: Sequence[
            typing.Dict[str, Any] | type | Callable | BaseTool  # noqa: UP006
        ],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return super().bind(tools=[], **kwargs)
