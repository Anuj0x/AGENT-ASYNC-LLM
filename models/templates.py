"""
Modern template system for LLM message formatting.
"""

from abc import ABC, abstractmethod
from typing import Union, List, Dict, Optional
from pydantic import BaseModel

class Template(ABC):
    """Base template interface."""

    @abstractmethod
    def apply(self, messages: Union[str, List[Dict[str, str]]]) -> Union[str, List[Dict[str, str]]]:
        """Apply template transformation to messages."""
        pass

class HFChatTemplate(Template):
    """HuggingFace chat template using transformers."""

    def __init__(self, template: str):
        try:
            import transformers
        except ImportError:
            raise ImportError("Install transformers: pip install transformers")

        try:
            import jinja2  # Required by transformers
        except ImportError:
            raise ImportError("Install jinja2: pip install jinja2")

        self.tokenizer = transformers.AutoTokenizer.from_pretrained(template)

    def apply(self, messages: Union[str, List[Dict[str, str]]]) -> Union[str, List[Dict[str, str]]]:
        """Apply HuggingFace chat template."""
        if isinstance(messages, str):
            return messages

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

class VicunaTemplate(Template):
    """Vicuna-style chat template."""

    def __init__(
        self,
        user: str = "User",
        assistant: str = "Assistant",
        system_prompt: Optional[str] = None
    ):
        self.user = user
        self.assistant = assistant
        self.system_prompt = system_prompt

    def apply(self, messages: Union[str, List[Dict[str, str]]]) -> Union[str, List[Dict[str, str]]]:
        """Apply Vicuna-style formatting."""
        if isinstance(messages, str):
            return messages

        result = f"{self.system_prompt}\n\n" if self.system_prompt else ""

        for message in messages:
            role = message.get("role", "")
            content = message.get("content", "")

            if role == "user":
                result += f"{self.user}: {content}\n"
            elif role == "assistant":
                result += f"{self.assistant}: {content}\n"
            elif role == "system":
                result += f"{content}\n"
            else:
                raise ValueError(f"Unknown role: {role}")

        # Add assistant prefix if last message is from user
        if messages and messages[-1].get("role") == "user":
            result += f"{self.assistant}:"

        return result

class SimpleChatTemplate(Template):
    """Simple chat template for basic formatting."""

    def __init__(self, separator: str = "\n"):
        self.separator = separator

    def apply(self, messages: Union[str, List[Dict[str, str]]]) -> Union[str, List[Dict[str, str]]]:
        """Convert messages to simple text format."""
        if isinstance(messages, str):
            return messages

        formatted_parts = []
        for message in messages:
            role = message.get("role", "unknown")
            content = message.get("content", "")
            formatted_parts.append(f"{role}: {content}")

        return self.separator.join(formatted_parts)
