# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Model-specific structural tag builders adapted from XGrammar's
# builtin structural tag implementations:
# https://github.com/mlc-ai/xgrammar/blob/main/python/xgrammar/builtin_structural_tag.py

import json
from collections.abc import Callable
from typing import Any, Literal

from openai.types.responses import FunctionTool, ToolChoiceFunction
from xgrammar import StructuralTag
from xgrammar.structural_tag import (
    AnyTextFormat,
    ConstStringFormat,
    Format,
    JSONSchemaFormat,
    OptionalFormat,
    OrFormat,
    SequenceFormat,
    StarFormat,
    TagFormat,
    TagsWithSeparatorFormat,
    TriggeredTagsFormat,
)

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.tool_parsers.utils import (
    EMPTY_TOOL_PARAMETERS,
    _extract_tool_info,
    resolve_refs,
)

SimplifiedToolChoice = Literal["auto", "required", "forced"]
ToolChoice = (
    Literal["none", "auto", "required"] | ChatCompletionNamedToolChoiceParam | None
)
StructuralTagBuilder = Callable[
    [list[ChatCompletionToolsParam], SimplifiedToolChoice, bool],
    StructuralTag,
]

_structural_tag_registry: dict[str, StructuralTagBuilder] = {}


def register_model_structural_tag(name: str):
    """Register a vLLM-owned model-specific structural tag builder."""

    def decorator(func: StructuralTagBuilder) -> StructuralTagBuilder:
        _structural_tag_registry[name] = func
        return func

    return decorator


def get_model_structural_tag(
    model: str,
    tools: list[ChatCompletionToolsParam] | None,
    tool_choice: ToolChoice,
    reasoning: bool,
) -> StructuralTag | None:
    """Build a structural tag from vLLM-owned model-specific builders."""

    builder = _structural_tag_registry.get(model)
    if builder is None:
        supported = list(_structural_tag_registry.keys())
        raise ValueError(f"Unknown format type: {model}, supported types: {supported}")

    normalized_tools, simplified_tool_choice = _normalize_tool_choice(
        tools=tools,
        tool_choice=tool_choice,
    )
    if not normalized_tools:
        return None

    return builder(normalized_tools, simplified_tool_choice, reasoning)


def _normalize_tool_choice(
    tools: list[ChatCompletionToolsParam] | None,
    tool_choice: ToolChoice,
) -> tuple[list[ChatCompletionToolsParam], SimplifiedToolChoice]:
    """Normalize vLLM ChatCompletion tool_choice for structural tag builders."""

    if not tools:
        return [], "auto"

    if tool_choice is None or tool_choice == "none":
        return [], "auto"

    if tool_choice == "auto":
        return tools, "auto"

    if tool_choice == "required":
        return tools, "required"

    if isinstance(tool_choice, ChatCompletionNamedToolChoiceParam):
        tool_name = tool_choice.function.name
        filtered_tools = [tool for tool in tools if tool.function.name == tool_name]
        if not filtered_tools:
            raise ValueError(
                f"The tool with name '{tool_name}' is not found in the tools list."
            )
        return filtered_tools, "forced"

    raise ValueError(f"Unsupported tool_choice for structural tag: {tool_choice}")


def _get_function_parameters(function: Any) -> dict[str, Any] | bool:
    """Return the JSON schema used for constrained tool arguments."""

    if getattr(function, "strict", None) is False:
        return True
    if function.parameters is None:
        return True
    return function.parameters


_enable_structured_outputs_in_reasoning: bool = False


def set_enable_structured_outputs_in_reasoning(enabled: bool) -> None:
    """Publish the engine's ``enable_in_reasoning`` flag to tool parsers.

    Called once during APIServer startup so request-time parsers can read
    it without going through the EngineCore-only contextvar.
    """

    global _enable_structured_outputs_in_reasoning
    _enable_structured_outputs_in_reasoning = bool(enabled)


def get_enable_structured_outputs_in_reasoning() -> bool:
    """Whether structured outputs are active during the reasoning phase.

    When ``True``, the structural tag will cover the reasoning part:
    ``<think>...</think>`` prefix (if available); when ``False`` (default), the tag only
    constrains the post-reasoning suffix.
    """

    return _enable_structured_outputs_in_reasoning


def is_forced_tool_choice(tool_choice: Any) -> bool:
    """Whether the response has to call a tool."""
    return tool_choice == "required" or isinstance(
        tool_choice, (ChatCompletionNamedToolChoiceParam, ToolChoiceFunction)
    )


def get_forced_tools(
    request: ChatCompletionRequest | ResponsesRequest,
) -> list[tuple[str, dict[str, Any]]]:
    """Return the name and parameters of each tool a forced choice allows."""
    tools = [
        (name, EMPTY_TOOL_PARAMETERS if parameters is None else parameters)
        for name, parameters in (
            _extract_tool_info(tool)
            for tool in request.tools or []
            if isinstance(tool, (ChatCompletionToolsParam, FunctionTool))
        )
    ]
    choice = request.tool_choice
    if choice == "required":
        return tools
    if isinstance(choice, ChatCompletionNamedToolChoiceParam):
        name = choice.function.name
    else:
        assert isinstance(choice, ToolChoiceFunction)
        name = choice.name
    tools = [tool for tool in tools if tool[0] == name]
    if not tools:
        raise ValueError(f"Tool '{name}' has not been passed in `tools`.")
    return tools


def build_forced_calls(
    request: ChatCompletionRequest | ResponsesRequest,
    calls: list[TagFormat],
    separator: str = "",
) -> TagsWithSeparatorFormat:
    """Require one of ``calls``, or several if the request allows that."""
    return TagsWithSeparatorFormat(
        tags=calls,
        separator=separator,
        at_least_one=True,
        stop_after_first=request.tool_choice != "required"
        or request.parallel_tool_calls is False,
    )


def skip_reasoning(
    format: Format, think_end: str, call_begin: str, suffix: str = ""
) -> Format:
    """Let ``format`` follow the reasoning if the grammar covers that too.

    The reasoning is optional, because the prompt closes it when thinking is
    off, and it cannot contain a call, which would then be read as the answer.
    """
    if not get_enable_structured_outputs_in_reasoning():
        return format
    reasoning = TagFormat(
        begin="", content=AnyTextFormat(excludes=[call_begin]), end=think_end
    )
    closed = SequenceFormat(elements=[reasoning, ConstStringFormat(value=suffix)])
    return SequenceFormat(elements=[OptionalFormat(content=closed), format])


_JSON_SCALAR_TYPES = frozenset({"integer", "number", "boolean", "null"})


def _markup_value(schema: Any, excludes: list[str]) -> Format:
    schema = schema if isinstance(schema, dict) else {}
    if schema.get("enum"):
        return OrFormat(
            elements=[
                ConstStringFormat(value=v if isinstance(v, str) else json.dumps(v))
                for v in schema["enum"]
            ]
        )
    types = schema.get("type")
    types = types if isinstance(types, list) else [types]
    if types and _JSON_SCALAR_TYPES.issuperset(types):
        return OrFormat(
            elements=[JSONSchemaFormat(json_schema={"type": t}) for t in types]
        )
    # Arrays and objects stay raw text as well: a JSON grammar would force
    # escapes on models that write bare backslashes, e.g. in a Windows path.
    return AnyTextFormat(excludes=excludes)


def build_markup_arguments(
    parameters: dict[str, Any], begin: str, end: str, excludes: list[str]
) -> Format:
    """Constrain arguments that are written as one marked-up value per key.

    Follows the shallow GLM-4.7 tag of upstream vLLM: it pins the keys, their
    declared order, the required ones and scalar values. ``begin`` contains
    ``{}`` for the key. ``excludes`` lists the markers of the call format: the
    tool parser could not read a key or value that contains one.
    """
    properties = parameters.get("properties")
    required = parameters.get("required") or []
    key_begin, key_end = begin.split("{}")
    any_argument = SequenceFormat(
        elements=[
            TagFormat(
                begin=key_begin,
                content=AnyTextFormat(excludes=[*excludes, end]),
                end=key_end,
            ),
            TagFormat(begin="", content=AnyTextFormat(excludes=excludes), end=end),
        ]
    )
    if (
        not isinstance(properties, dict)
        or not properties.keys() >= set(required)
        or any(
            key in parameters
            for key in ("$ref", "allOf", "anyOf", "oneOf", "patternProperties")
        )
    ):
        # The keys are not listed in one place, so allow any.
        return StarFormat(content=any_argument)
    elements: list[Format] = [ConstStringFormat(value="")]
    for key, schema in properties.items():
        argument = TagFormat(
            begin=begin.format(key),
            content=_markup_value(resolve_refs(schema, parameters), excludes),
            end=end,
        )
        elements.append(
            argument if key in required else OptionalFormat(content=argument)
        )
    if parameters.get("additionalProperties") not in (None, False):
        elements.append(StarFormat(content=any_argument))
    return SequenceFormat(elements=elements)


@register_model_structural_tag("deepseek_v4")
def get_deepseek_v4_structural_tag(
    tools: list[ChatCompletionToolsParam],
    tool_choice: SimplifiedToolChoice,
    reasoning: bool,
) -> StructuralTag:
    """Build DeepSeek V4 structural tags."""

    invoke_begin_prefix = '<｜DSML｜invoke name="'
    invoke_begin_suffix = '">\n'
    invoke_end = "</｜DSML｜invoke>\n"
    tool_calls_prefix = "\n\n"
    function_calls_begin = "<｜DSML｜tool_calls>\n"
    function_calls_end = "</｜DSML｜tool_calls>"
    function_calls_trigger = "<｜DSML｜tool_calls>"
    think_tag_end = "</think>"
    think_exclude_tokens = ["<think>", "</think>"]
    xml_style = "deepseek_xml"

    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            tags.append(
                TagFormat(
                    begin=invoke_begin_prefix + function.name + invoke_begin_suffix,
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style=xml_style,
                    ),
                    end=invoke_end,
                )
            )

        if tags:
            function_calling_tags = TagsWithSeparatorFormat(
                tags=tags,
                separator="\n",
                at_least_one=True,
            )
            suffix_tag = TriggeredTagsFormat(
                triggers=[function_calls_trigger],
                tags=[
                    TagFormat(
                        begin=function_calls_begin,
                        content=function_calling_tags,
                        end=function_calls_end,
                    )
                ],
                excludes=think_exclude_tokens,
            )
        else:
            suffix_tag = AnyTextFormat(excludes=think_exclude_tokens)

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value=tool_calls_prefix + function_calls_begin),
                TagFormat(
                    begin=invoke_begin_prefix + function.name + invoke_begin_suffix,
                    content=JSONSchemaFormat(
                        json_schema=_get_function_parameters(function),
                        style=xml_style,
                    ),
                    end=invoke_end,
                ),
                ConstStringFormat(value=function_calls_end),
            ]
        )

    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            tags.append(
                TagFormat(
                    begin=invoke_begin_prefix + function.name + invoke_begin_suffix,
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style=xml_style,
                    ),
                    end=invoke_end,
                )
            )
        assert len(tags) > 0
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value=tool_calls_prefix + function_calls_begin),
                TagsWithSeparatorFormat(
                    tags=tags,
                    separator="\n",
                    at_least_one=True,
                ),
                ConstStringFormat(value=function_calls_end),
            ]
        )

    if not reasoning:
        return StructuralTag(format=suffix_tag)

    prefix_tag = TagFormat(begin="", content=AnyTextFormat(), end=think_tag_end)
    return StructuralTag(format=SequenceFormat(elements=[prefix_tag, suffix_tag]))


@register_model_structural_tag("qwen_3_5")
def get_qwen_3_5_structural_tag(
    tools: list[ChatCompletionToolsParam],
    tool_choice: SimplifiedToolChoice,
    reasoning: bool,
) -> StructuralTag:
    """Build Qwen XML structural tags.

    This format is used for Qwen3-Coder/Qwen3.5/Qwen3.6 and is compatible with
    Qwen variants that use the same XML tool-call format.
    """
    tool_call_begin_prefix = "<tool_call>\n<function="
    tool_call_begin_suffix = ">\n"
    tool_call_end = "\n</function>\n</tool_call>"
    tool_call_trigger = "<tool_call>\n<function="
    think_tag_end = "</think>"
    think_suffix = "\n\n"
    think_exclude_tokens = ["<think>", "</think>"]

    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            tags.append(
                TagFormat(
                    begin=f"{tool_call_begin_prefix}{function.name}{tool_call_begin_suffix}",
                    content=JSONSchemaFormat(json_schema=parameters, style="qwen_xml"),
                    end=tool_call_end,
                )
            )

        if tags:
            suffix_tag = TriggeredTagsFormat(
                triggers=[tool_call_trigger],
                tags=tags,
                excludes=think_exclude_tokens,
            )
        else:
            suffix_tag = AnyTextFormat(excludes=think_exclude_tokens)

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = TagFormat(
            begin=f"{tool_call_begin_prefix}{function.name}{tool_call_begin_suffix}",
            content=JSONSchemaFormat(
                json_schema=_get_function_parameters(function),
                style="qwen_xml",
            ),
            end=tool_call_end,
        )

    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            tags.append(
                TagFormat(
                    begin=f"{tool_call_begin_prefix}{function.name}{tool_call_begin_suffix}",
                    content=JSONSchemaFormat(json_schema=parameters, style="qwen_xml"),
                    end=tool_call_end,
                )
            )
        assert len(tags) > 0
        suffix_tag = TagsWithSeparatorFormat(
            tags=tags,
            separator="",
            at_least_one=True,
        )

    if not reasoning:
        result = StructuralTag(format=suffix_tag)
    else:
        prefix_tag = SequenceFormat(
            elements=[
                TagFormat(begin="", content=AnyTextFormat(), end=think_tag_end),
                ConstStringFormat(value=think_suffix),
            ]
        )
        result = StructuralTag(format=SequenceFormat(elements=[prefix_tag, suffix_tag]))

    return result
