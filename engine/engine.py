"""
Modern engine for function calling with improved parsing and validation.
"""

import ast
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, field

from microchain.engine.function import Function, FunctionResult
from rich.console import Console

console = Console()

@dataclass
class ParsedCommand:
    """Parsed function call command."""
    function_name: str
    args: List[Any] = field(default_factory=list)
    kwargs: Dict[str, Any] = field(default_factory=dict)

class Engine:
    """
    Function execution engine with modern AST parsing and validation.
    """

    def __init__(self, state: Optional[Dict[str, Any]] = None) -> None:
        self.state = state or {}
        self.functions: Dict[str, Function] = {}
        self.help_called = False
        self.agent: Optional['Agent'] = None

    def register(self, function: Function) -> None:
        """Register a function with the engine."""
        if not isinstance(function, Function):
            raise TypeError(f"Expected Function instance, got {type(function)}")

        self.functions[function.name] = function
        function.bind(state=self.state, engine=self)

    def bind(self, agent: 'Agent') -> None:
        """Bind engine to an agent."""
        self.agent = agent

    def stop(self) -> None:
        """Stop the associated agent."""
        if self.agent is None:
            raise ValueError("Engine must be bound to an agent before stopping")
        self.agent.stop()

    def parse_command(self, command: str) -> ParsedCommand:
        """
        Parse a function call command using AST.

        Args:
            command: The command string to parse

        Returns:
            ParsedCommand object

        Raises:
            ValueError: If command is malformed
        """
        try:
            tree = ast.parse(command, mode='eval')
        except SyntaxError as e:
            raise ValueError(f"Syntax error in command '{command}': {e}")

        # Validate AST structure
        if not isinstance(tree.body, ast.Call):
            raise ValueError(f"Command must be a function call: {command}")

        call_node = tree.body

        # Extract function name
        if not isinstance(call_node.func, ast.Name):
            raise ValueError(f"Function name must be a simple identifier: {command}")

        function_name = call_node.func.id

        # Extract arguments
        args = []
        for arg in call_node.args:
            if not isinstance(arg, ast.Constant):
                raise ValueError(f"Arguments must be constants, no variables allowed: {command}")
            args.append(arg.value)

        # Extract keyword arguments
        kwargs = {}
        for kwarg in call_node.keywords:
            if not isinstance(kwarg, ast.keyword):
                raise ValueError(f"Invalid keyword argument: {command}")
            if not isinstance(kwarg.value, ast.Constant):
                raise ValueError(f"Keyword values must be constants: {command}")
            kwargs[kwarg.arg] = kwarg.value.value

        return ParsedCommand(function_name=function_name, args=args, kwargs=kwargs)

    def validate_command(self, parsed: ParsedCommand) -> Function:
        """
        Validate a parsed command against registered functions.

        Args:
            parsed: The parsed command

        Returns:
            The function to call

        Raises:
            ValueError: If validation fails
        """
        if parsed.function_name not in self.functions:
            available = list(self.functions.keys())
            raise ValueError(
                f"Unknown function '{parsed.function_name}'. "
                f"Available functions: {available}"
            )

        function = self.functions[parsed.function_name]
        expected_params = len(function.call_parameters)
        provided_params = len(parsed.args) + len(parsed.kwargs)

        if provided_params != expected_params:
            raise ValueError(
                f"Function '{parsed.function_name}' expects {expected_params} parameters, "
                f"got {provided_params}. {function.error}"
            )

        return function

    def execute(self, command: str) -> tuple[FunctionResult, str]:
        """
        Execute a function call command.

        Args:
            command: The command string to execute

        Returns:
            Tuple of (result_status, output_message)
        """
        if self.agent is None:
            raise ValueError("Engine must be bound to an agent before executing commands")

        if not self.help_called:
            raise ValueError(
                "Help property must be accessed before execution. "
                "Include engine.help in your prompt."
            )

        try:
            parsed = self.parse_command(command)
            function = self.validate_command(parsed)
            return function.safe_call(args=parsed.args, kwargs=parsed.kwargs)

        except ValueError as e:
            return FunctionResult.ERROR, f"Error: {e}"
        except Exception as e:
            console.print(f"[red]Unexpected error in command execution: {e}[/red]")
            return FunctionResult.ERROR, f"Error: Unexpected error - {e}"

    @property
    def help(self) -> str:
        """Get help text for all registered functions."""
        self.help_called = True
        if not self.functions:
            return "No functions registered."

        help_texts = [f.help for f in self.functions.values()]
        return "\n".join(help_texts)
