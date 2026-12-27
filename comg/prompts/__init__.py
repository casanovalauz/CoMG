"""Prompt templates and structured action parser for the unified controller pi_theta."""

from comg.prompts.controller_prompts import (
    SYSTEM_INSTRUCTION,
    ParsedAction,
    build_controller_prompt,
    parse_controller_output,
)

__all__ = [
    "SYSTEM_INSTRUCTION",
    "ParsedAction",
    "build_controller_prompt",
    "parse_controller_output",
]
