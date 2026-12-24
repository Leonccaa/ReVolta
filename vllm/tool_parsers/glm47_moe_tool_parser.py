# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
GLM-4.7 Tool Call Parser.

GLM-4.7 uses a slightly different tool call format compared to GLM-4.5:
  - The function name may appear on the same line as ``<tool_call>`` without
    a newline separator before the first ``<arg_key>``.
  - Tool calls may have zero arguments
    (e.g. ``<tool_call>func</tool_call>``).

This parser overrides the parent regex patterns to handle both formats.
"""

from typing import Any

import regex as re
from xgrammar.structural_tag import StructuralTag, TagFormat

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import Tool
from vllm.tool_parsers.glm4_moe_tool_parser import Glm4MoeModelToolParser
from vllm.tool_parsers.structural_tag_registry import (
    build_forced_calls,
    build_markup_arguments,
    skip_reasoning,
)

logger = init_logger(__name__)


class Glm47MoeModelToolParser(Glm4MoeModelToolParser):
    supports_required_and_named = False

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        # GLM-4.7 format: <tool_call>func_name[<arg_key>...]*</tool_call>
        # The function name can be followed by a newline, whitespace, or
        # directly by <arg_key> tags (no separator).  The arg section is
        # optional so that zero-argument calls are supported.
        self.func_detail_regex = re.compile(
            r"<tool_call>\s*(\S+?)\s*(<arg_key>.*)?</tool_call>", re.DOTALL
        )
        self.func_arg_regex = re.compile(
            r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>",
            re.DOTALL,
        )

    def get_forced_calls_tag(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        tools: list[tuple[str, dict[str, Any]]],
    ) -> StructuralTag:
        calls = [
            TagFormat(
                begin=f"<tool_call>{name}",
                content=build_markup_arguments(
                    parameters,
                    begin="<arg_key>{}</arg_key><arg_value>",
                    end="</arg_value>",
                    excludes=[
                        "<tool_call>",
                        "</tool_call>",
                        "<arg_key>",
                        "</arg_key>",
                        "<arg_value>",
                    ],
                ),
                end="</tool_call>",
            )
            for name, parameters in tools
        ]
        return StructuralTag(
            format=skip_reasoning(
                build_forced_calls(request, calls), "</think>", "<tool_call>"
            )
        )
