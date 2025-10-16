from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelCallResult,
    ModelRequest,
    ModelResponse,
)
from typing import Any
import yaml
from kernel_mas_langgraph import PROMPT_PATH
import os
from jinja2 import StrictUndefined, Template
from langchain_core.messages import SystemMessage, HumanMessage
from typing import Callable


class Planning(AgentMiddleware):
    """Middleware that enables planning in agents

    """

    def __init__(
        self,
        *,
        planning_interval: int = None,
        prompt_file: str = None,
        **kwargs
    ) -> None:
        super().__init__()

        assert prompt_file, ValueError("prompt_file cannot be None!")

        with open(os.path.join(PROMPT_PATH, f'{prompt_file}.yaml'), 'r') as f:
            self.prompt_templates = yaml.safe_load(f)

        self.planning_interval = planning_interval

    def _populate_template(self, template: str,
                           variables: dict[str, Any]) -> str:
        compiled_template = Template(template, undefined=StrictUndefined)
        try:
            return compiled_template.render(**variables)
        except Exception as e:
            raise Exception(
                f"Error during jinja template rendering: {type(e).__name__}: {e}")

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        # Can possibly set parallel_tool_calls to False by overriding
        # model_settings in ModelRequest
        tools_for_template = []
        for tool in request.tools:
            schema = tool.get_input_schema()
            fields = getattr(schema, "model_fields", {})
            tools_for_template.append({
                "name": tool.name,
                "description": tool.description,
                "args": fields
            })
        if self.planning_interval:
            step = request.state.get("step", 0)
            if step == 0:
                task = request.messages[0].content
                initial_plan_message = self._populate_template(
                    self.prompt_templates["planning"]["initial_plan"], {
                        "task": task, "tools": tools_for_template})
                planning_message = [HumanMessage(
                    content=initial_plan_message
                )]

                return handler(
                    request.override(
                        system_message=None,
                        messages=planning_message,
                        tools=None))

            elif step % self.planning_interval == 0:
                task = request.messages[0].content
                update_plan_pre_messages = self._populate_template(
                    self.prompt_templates["planning"]["update_plan_pre_messages"], {"task": task})
                update_plan_post_messages = self._populate_template(
                    self.prompt_templates["planning"]["update_plan_post_messages"], {
                        "task": task, "tools": tools_for_template})
                system_message = SystemMessage(
                    content=update_plan_pre_messages
                )
                messages = request.messages[1:]
                messages += [HumanMessage(
                    content=update_plan_post_messages
                )]

                return handler(
                    request.override(
                        system_message=system_message,
                        messages=messages,
                        tools=None))

        return handler(request)


if __name__ == "__main__":

    from kernel_mas_langgraph.src.tools import CCECombinerTool, CCECTool
    planner = Planning(
        planning_interval=10,
        prompt_file="triton2cce/optimize_fsm_partition/optimizer_manager")
    combiner = CCECombinerTool(experiment="test", kernel_path="test")
    compiler = CCECTool({})
    tools = [combiner.tool_call, compiler.tool_call]
    tools_for_template = []
    for tool in tools:
        schema = tool.get_input_schema()
        fields = getattr(schema, "model_fields", {})
        tools_for_template.append({
            "name": tool.name,
            "description": tool.description,
            "args": fields
        })
    update_plan_post_messages = planner._populate_template(
        planner.prompt_templates["planning"]["update_plan_post_messages"], {
            "task": "Hello", "tools": tools_for_template})

    print(update_plan_post_messages)
