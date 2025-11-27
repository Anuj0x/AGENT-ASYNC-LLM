"""
MicroChain: Function calling-based LLM agents with modern async support.

A lightweight, efficient framework for building LLM agents with function calling capabilities.
Uses modern Python features, comprehensive type hints, and robust error handling.
"""

# Modern model interfaces (recommended)
from microchain.models.generators import (
    OpenAIChatGenerator,
    OpenAITextGenerator,
    ReplicateLlamaGenerator,
    GeneratorConfig,
    TokenUsage,
    TokenTracker
)
from microchain.models.llm import LLM, AsyncLLM
from microchain.models.templates import (
    HFChatTemplate,
    VicunaTemplate,
    SimpleChatTemplate,
    Template
)

# Core engine components
from microchain.engine.function import Function, FunctionResult, ParameterInfo
from microchain.engine.engine import Engine, ParsedCommand
from microchain.engine.agent import Agent, StepOutput

# Built-in functions
from microchain.functions import Reasoning, Stop

# Legacy imports for backward compatibility
from microchain.models.generators import OpenAIChatGenerator as _OpenAIChatGenerator
from microchain.models.generators import OpenAITextGenerator as _OpenAITextGenerator
from microchain.models.generators import ReplicateLlamaGenerator as _ReplicateLlamaGenerator

# Expose modern interface
__version__ = "0.5.0"
__all__ = [
    # Modern generators
    "OpenAIChatGenerator",
    "OpenAITextGenerator",
    "ReplicateLlamaGenerator",
    "GeneratorConfig",
    "TokenUsage",
    "TokenTracker",

    # LLM interfaces
    "LLM",
    "AsyncLLM",

    # Templates
    "HFChatTemplate",
    "VicunaTemplate",
    "SimpleChatTemplate",
    "Template",

    # Engine components
    "Function",
    "FunctionResult",
    "ParameterInfo",
    "Engine",
    "ParsedCommand",
    "Agent",
    "StepOutput",

    # Built-in functions
    "Reasoning",
    "Stop",
]
