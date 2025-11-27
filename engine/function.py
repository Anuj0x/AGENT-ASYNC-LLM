"""
Modern function calling system with better type safety and error handling.
"""

import enum
import inspect
import traceback
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass
from rich.console import Console

console = Console()

class FunctionResult(enum.Enum):
    """Result status of function execution."""
    SUCCESS = 0
    ERROR = 1

@dataclass
class ParameterInfo:
    """Information about a function parameter."""
    name: str
    annotation: Any
    default: Any = inspect.Parameter.empty

    @property
    def type_name(self) -> str:
        """Get readable type name."""
        if hasattr(self.annotation, '__name__'):
            return self.annotation.__name__
        return str(self.annotation).replace('typing.', '')

class Function:
    """
    Base class for LLM-callable functions with modern type checking.
    """

    def __init__(self) -> None:
        # Analyze the __call__ method signature
        call_signature = inspect.signature(self.__call__)
        self.call_parameters: List[ParameterInfo] = []

        for name, parameter in call_signature.parameters.items():
            if parameter.annotation == inspect.Parameter.empty:
                raise ValueError(f"Parameter '{name}' must have a type annotation")

            self.call_parameters.append(ParameterInfo(
                name=name,
                annotation=parameter.annotation,
                default=parameter.default
            ))

        self.state: Optional[Dict[str, Any]] = None
        self.engine: Optional['Engine'] = None

    def bind(self, *, state: Dict[str, Any], engine: 'Engine') -> None:
        """Bind function to engine state."""
        self.state = state
        self.engine = engine

        # Initialize Langfuse if enabled
        if (self.engine.agent is not None and
            getattr(self.engine.agent, "enable_langfuse", False)):
            self.init_langfuse()

    def init_langfuse(self) -> None:
        """Initialize Langfuse monitoring."""
        try:
            from langfuse.decorators import observe
        except ImportError:
            raise ImportError("Install langfuse: pip install langfuse")

        self.__call__ = observe(name=self.name)(self.__call__)

    @property
    def name(self) -> str:
        """Function name."""
        return type(self).__name__

    @property
    def example(self) -> str:
        """Generate example function call."""
        if not isinstance(self.example_args, list):
            raise ValueError("example_args must be a list")

        if len(self.example_args) != len(self.call_parameters):
            raise ValueError(
                f"example_args must have {len(self.call_parameters)} arguments, "
                f"got {len(self.example_args)}"
            )

        bound = self.call_signature.bind(*self.example_args)
        args_str = ", ".join([f"{name}={repr(value)}" for name, value in bound.arguments.items()])
        return f"{self.name}({args_str})"

    @property
    def call_signature(self) -> inspect.Signature:
        """Get the call signature."""
        return inspect.signature(self.__call__)

    @property
    def signature(self) -> str:
        """Get function signature string."""
        arguments = [f"{param.name}: {param.type_name}" for param in self.call_parameters]
        return f"{self.name}({', '.join(arguments)})"

    @property
    def help(self) -> str:
        """Get help text for the function."""
        return f"{self.signature}\n{self.description}\nExample: {self.example}"

    @property
    def error(self) -> str:
        """Get error message for invalid calls."""
        return f"Error: Invalid format. Use {self.signature}. Example: {self.example}"

    def check_bind(self) -> None:
        """Ensure function is properly bound to an engine."""
        if self.state is None:
            raise ValueError("Function must be registered with an Engine before use")

    def safe_call(self, args: List[Any], kwargs: Dict[str, Any]) -> tuple[FunctionResult, str]:
        """
        Safely call the function with error handling.
        """
        self.check_bind()
        try:
            result = self.__call__(*args, **kwargs)
            return FunctionResult.SUCCESS, str(result)
        except Exception as e:
            stacktrace = ''.join(traceback.TracebackException.from_exception(e).format())

            console.print(f"[red]Exception in {self.name} call: {e}[/red]")
            console.print(f"[red]{stacktrace}[/red]")

            if isinstance(e, (TypeError, SyntaxError)):
                return FunctionResult.ERROR, self.error
            else:
                return FunctionResult.ERROR, f"Error in function call: {stacktrace}"

    def __call__(self, *args, **kwargs) -> Any:
        """Function implementation - must be overridden."""
        raise NotImplementedError("Subclasses must implement __call__")

    @property
    def description(self) -> str:
        """Function description - must be overridden."""
        raise NotImplementedError("Subclasses must provide a description property")

    @property
    def example_args(self) -> List[Any]:
        """Example arguments - must be overridden."""
        raise NotImplementedError("Subclasses must provide example_args property")
