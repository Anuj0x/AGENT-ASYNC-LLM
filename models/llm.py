"""
Modern LLM interface with async support and better template handling.
"""

import asyncio
from typing import Optional, List, Union, Dict, Any, Protocol
from .generators import BaseGenerator
from .templates import Template

class LLM:
    """
    Synchronous LLM interface with template support.
    """

    def __init__(self, *, generator: BaseGenerator, templates: Optional[List[Template]] = None):
        self.generator = generator
        self.templates = templates or []

    def __call__(self, messages: Union[str, List[Dict[str, str]]], stop: Optional[List[str]] = None) -> str:
        """Generate text synchronously."""
        # Apply templates
        processed_messages = messages
        for template in self.templates:
            processed_messages = template.apply(processed_messages)

        return self.generator(processed_messages, stop=stop)

class AsyncLLM:
    """
    Asynchronous LLM interface with template support.
    """

    def __init__(self, *, generator: BaseGenerator, templates: Optional[List[Template]] = None):
        self.generator = generator
        self.templates = templates or []

    async def generate(self, messages: Union[str, List[Dict[str, str]]], stop: Optional[List[str]] = None) -> str:
        """Generate text asynchronously."""
        # Apply templates
        processed_messages = messages
        for template in self.templates:
            processed_messages = template.apply(processed_messages)

        return await self.generator.generate(processed_messages, stop=stop)

    def __call__(self, messages: Union[str, List[Dict[str, str]]], stop: Optional[List[str]] = None) -> str:
        """Synchronous wrapper for backward compatibility."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Handle running event loop
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, self.generate(messages, stop))
                    return future.result()
            else:
                return loop.run_until_complete(self.generate(messages, stop))
        except RuntimeError:
            return asyncio.run(self.generate(messages, stop))
