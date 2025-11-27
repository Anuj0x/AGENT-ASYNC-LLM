"""
Unified LLM generators with async support and modern Python features.
"""

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Union, Protocol
from rich.console import Console
from pydantic import BaseModel, Field, ConfigDict
import time

console = Console()

class TokenUsage(BaseModel):
    """Token usage tracking with cost calculation."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def update_from_usage(self, usage: Any) -> None:
        """Update from various API usage objects."""
        if hasattr(usage, 'prompt_tokens'):
            self.prompt_tokens = usage.prompt_tokens
        if hasattr(usage, 'completion_tokens'):
            self.completion_tokens = usage.completion_tokens
        if hasattr(usage, 'total_tokens'):
            self.total_tokens = usage.total_tokens
        else:
            self.total_tokens = self.prompt_tokens + self.completion_tokens

    def get_total_cost(self, model: str) -> float:
        """Calculate cost based on model pricing."""
        # Simplified pricing - can be extended
        pricing = {
            "gpt-4": (0.03, 0.06),  # input, output per 1k tokens
            "gpt-3.5-turbo": (0.0015, 0.002),
        }
        input_cost, output_cost = pricing.get(model, (0.001, 0.002))
        return (self.prompt_tokens * input_cost + self.completion_tokens * output_cost) / 1000

class TokenTracker:
    """Tracks token usage across multiple calls."""
    def __init__(self):
        self.total_usage = TokenUsage()
        self.call_count = 0

    def update_from_usage(self, usage: Any) -> None:
        """Update total usage from API response."""
        call_usage = TokenUsage()
        call_usage.update_from_usage(usage)
        self.total_usage.prompt_tokens += call_usage.prompt_tokens
        self.total_usage.completion_tokens += call_usage.completion_tokens
        self.total_usage.total_tokens += call_usage.total_tokens
        self.call_count += 1

    def print_usage(self, model: Optional[str] = None) -> None:
        """Print current usage statistics."""
        usage = self.total_usage
        console.print(f"[bold blue]Token Usage:[/bold blue]")
        console.print(f"  Calls: {self.call_count}")
        console.print(f"  Prompt: {usage.prompt_tokens:,}")
        console.print(f"  Completion: {usage.completion_tokens:,}")
        console.print(f"  Total: {usage.total_tokens:,}")
        if model:
            cost = usage.get_total_cost(model)
            console.print(f"  Estimated cost: ${cost:.4f}")

class GeneratorConfig(BaseModel):
    """Configuration for LLM generators."""
    model_config = ConfigDict(frozen=True)

    model: str
    api_key: str
    api_base: str
    temperature: float = Field(default=0.9, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    max_tokens: int = Field(default=512, gt=0)
    timeout: int = Field(default=30, gt=0)
    enable_langfuse: bool = False

class GeneratorProtocol(Protocol):
    """Protocol for LLM generators."""
    async def generate(self, messages: Union[str, List[Dict[str, str]]], stop: Optional[List[str]] = None) -> str: ...
    def print_usage(self) -> None: ...

class BaseGenerator(ABC):
    """Base class for all LLM generators with async support."""

    def __init__(self, config: GeneratorConfig):
        self.config = config
        self.token_tracker = TokenTracker()
        self._client = None
        self._langfuse_decorator = None

        if config.enable_langfuse:
            self._init_langfuse()

    def _init_langfuse(self) -> None:
        """Initialize Langfuse monitoring."""
        try:
            from langfuse.decorators import observe
            self._langfuse_decorator = observe(name=self.__class__.__name__)
        except ImportError:
            raise ImportError("Install langfuse: pip install langfuse")

    async def _call_with_langfuse(self, func, *args, **kwargs):
        """Call function with Langfuse monitoring if enabled."""
        if self._langfuse_decorator:
            decorated_func = self._langfuse_decorator(func)
            return await decorated_func(*args, **kwargs)
        return await func(*args, **kwargs)

    @abstractmethod
    async def generate(self, messages: Union[str, List[Dict[str, str]]], stop: Optional[List[str]] = None) -> str:
        """Generate text from messages."""
        pass

    def print_usage(self) -> None:
        """Print token usage statistics."""
        self.token_tracker.print_usage(self.config.model)

    def __call__(self, messages: Union[str, List[Dict[str, str]]], stop: Optional[List[str]] = None) -> str:
        """Synchronous wrapper for generate."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # If event loop is already running, we need to handle this differently
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, self.generate(messages, stop))
                    return future.result()
            else:
                return loop.run_until_complete(self.generate(messages, stop))
        except RuntimeError:
            # No event loop, create new one
            return asyncio.run(self.generate(messages, stop))

class OpenAIChatGenerator(BaseGenerator):
    """Modern OpenAI Chat API generator with async support."""

    def __init__(self, config: GeneratorConfig):
        super().__init__(config)
        self._init_client()

    def _init_client(self) -> None:
        """Initialize OpenAI client."""
        if self.config.enable_langfuse:
            try:
                from langfuse.openai import openai
            except ImportError:
                raise ImportError("Install langfuse and openai: pip install langfuse openai")
        else:
            try:
                import openai
            except ImportError:
                raise ImportError("Install openai: pip install openai")

        self._client = openai.AsyncOpenAI(
            api_key=self.config.api_key,
            base_url=self.config.api_base
        )

    async def generate(self, messages: Union[str, List[Dict[str, str]]], stop: Optional[List[str]] = None) -> str:
        """Generate chat completion."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        try:
            response = await self._client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                top_p=self.config.top_p,
                stop=stop,
                timeout=self.config.timeout
            )

            content = response.choices[0].message.content
            if content:
                output = content.strip()
            else:
                output = ""

            if hasattr(response, 'usage'):
                self.token_tracker.update_from_usage(response.usage)

            return output

        except Exception as e:
            console.print(f"[red]OpenAI API Error: {e}[/red]")
            return f"Error: {str(e)}"

class OpenAITextGenerator(BaseGenerator):
    """Modern OpenAI Completions API generator with async support."""

    def __init__(self, config: GeneratorConfig):
        super().__init__(config)
        self._init_client()

    def _init_client(self) -> None:
        """Initialize OpenAI client."""
        if self.config.enable_langfuse:
            try:
                from langfuse.openai import openai
            except ImportError:
                raise ImportError("Install langfuse and openai: pip install langfuse openai")
        else:
            try:
                import openai
            except ImportError:
                raise ImportError("Install openai: pip install openai")

        self._client = openai.AsyncOpenAI(
            api_key=self.config.api_key,
            base_url=self.config.api_base
        )

    async def generate(self, messages: Union[str, List[Dict[str, str]]], stop: Optional[List[str]] = None) -> str:
        """Generate text completion."""
        if isinstance(messages, list):
            # Convert chat messages to prompt
            prompt = "\n".join([msg.get("content", "") for msg in messages if msg.get("content")])
        else:
            prompt = messages

        try:
            response = await self._client.completions.create(
                model=self.config.model,
                prompt=prompt,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                top_p=self.config.top_p,
                stop=stop,
                timeout=self.config.timeout
            )

            if response.choices:
                output = response.choices[0].text.strip()
            else:
                output = ""

            if hasattr(response, 'usage'):
                self.token_tracker.update_from_usage(response.usage)

            return output

        except Exception as e:
            console.print(f"[red]OpenAI API Error: {e}[/red]")
            return f"Error: {str(e)}"

class ReplicateLlamaGenerator(BaseGenerator):
    """Replicate Llama API generator with async support."""

    def __init__(self, config: GeneratorConfig):
        super().__init__(config)
        self._init_client()

    def _init_client(self) -> None:
        """Initialize Replicate client."""
        try:
            import replicate
            self._client = replicate.Client(api_token=self.config.api_key)
        except ImportError:
            raise ImportError("Install replicate: pip install replicate")

    async def generate(self, messages: Union[str, List[Dict[str, str]]], stop: Optional[List[str]] = None) -> str:
        """Generate from Replicate Llama model."""
        if isinstance(messages, list):
            prompt = "\n".join([msg.get("content", "") for msg in messages if msg.get("content")])
        else:
            prompt = messages

        try:
            output = self._client.run(
                self.config.model,
                input={
                    "prompt": prompt,
                    "temperature": self.config.temperature,
                    "top_p": self.config.top_p,
                    "max_tokens": self.config.max_tokens,
                    "stop_sequences": stop or []
                }
            )

            # Replicate returns a generator, collect the output
            result = ""
            if hasattr(output, '__iter__'):
                for item in output:
                    result += str(item)

            return result.strip()

        except Exception as e:
            console.print(f"[red]Replicate API Error: {e}[/red]")
            return f"Error: {str(e)}"
