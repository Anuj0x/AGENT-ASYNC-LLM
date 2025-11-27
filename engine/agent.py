"""
Modern agent implementation with async support and better error handling.
"""

import asyncio
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable, Union
from rich.console import Console

from microchain.engine.function import FunctionResult

console = Console()

@dataclass
class StepOutput:
    """Output from a single agent step."""
    abort: bool
    reply: str
    output: str
    result: FunctionResult

class Agent:
    """
    LLM agent with function calling capabilities and modern async support.
    """

    def __init__(
        self,
        llm: Any,  # Can be LLM or AsyncLLM
        engine: 'Engine',
        on_iteration_start: Optional[Callable[['Agent'], None]] = None,
        on_iteration_step: Optional[Callable[['Agent', StepOutput], None]] = None,
        on_iteration_end: Optional[Callable[['Agent'], None]] = None,
        stop_list: Optional[List[str]] = None,
        enable_langfuse: bool = False,
        max_tries: int = 10
    ) -> None:
        self.llm = llm
        self.engine = engine
        self.max_tries = max_tries
        self.prompt: Optional[str] = None
        self.system_prompt: Optional[str] = None
        self.bootstrap: List[str] = []
        self.do_stop = False

        # Callbacks
        self.on_iteration_start = on_iteration_start
        self.on_iteration_step = on_iteration_step
        self.on_iteration_end = on_iteration_end

        # Generation parameters
        self.stop_list = stop_list or ["\n"]
        self.enable_langfuse = enable_langfuse

        # State
        self.history: List[Dict[str, str]] = []

        self.engine.bind(self)
        self.reset()

        if self.enable_langfuse:
            self.init_langfuse()

    def init_langfuse(self) -> None:
        """Initialize Langfuse monitoring."""
        try:
            from langfuse.decorators import observe
        except ImportError:
            raise ImportError("Install langfuse: pip install langfuse")

        # Apply monitoring to key methods
        self.reset = observe()(self.reset)
        self.execute_command = observe()(self.execute_command)
        self.build_initial_messages = observe()(self.build_initial_messages)
        self.clean_reply = observe()(self.clean_reply)
        self.stop = observe()(self.stop)
        self.step = observe()(self.step)
        self.run = observe()(self.run)

    def reset(self) -> None:
        """Reset agent state."""
        self.history = []
        self.do_stop = False

    def execute_command(self, command: str) -> None:
        """
        Execute a function call command and update history.

        Args:
            command: The command to execute

        Raises:
            Exception: If command execution fails
        """
        result, output = self.engine.execute(command)
        if result == FunctionResult.ERROR:
            raise Exception(f"Command error: {command} -> {output}")

        console.print(f"[bold blue]>> {command}[/bold blue]")
        console.print(f"[bold green]{output}[/bold green]")

        self.history.extend([
            {"role": "assistant", "content": command},
            {"role": "user", "content": output}
        ])

    def build_initial_messages(self) -> None:
        """Build initial conversation history."""
        self.history = []

        if self.system_prompt:
            self.history.append({
                "role": "system",
                "content": self.system_prompt
            })

        if self.prompt:
            self.history.append({
                "role": "user",
                "content": self.prompt
            })

        # Execute bootstrap commands
        for command in self.bootstrap:
            self.execute_command(command)

    def clean_reply(self, reply: str) -> str:
        """
        Clean and validate LLM reply.

        Args:
            reply: Raw reply from LLM

        Returns:
            Cleaned reply
        """
        reply = reply.replace("\\_", "_")
        reply = reply.strip()

        # Extract function call up to closing parenthesis
        if ")" in reply:
            reply = reply[:reply.rfind(")") + 1]

        return reply

    def stop(self) -> None:
        """Stop agent execution."""
        self.do_stop = True

    def step(self, transient_history: Optional[List[Dict[str, str]]] = None) -> StepOutput:
        """
        Execute a single agent step.

        Args:
            transient_history: Additional temporary history

        Returns:
            StepOutput with results
        """
        transient_history = transient_history or []
        temp_messages: List[Dict[str, str]] = []
        tries = 0
        abort = False
        output = ""
        reply = ""

        while True:
            tries += 1

            if self.do_stop:
                abort = True
                break

            if tries > self.max_tries:
                console.print(f"[red]Aborting after {self.max_tries} failed attempts[/red]")
                abort = True
                break

            # Generate response
            combined_history = self.history + transient_history + temp_messages
            reply = self.llm(combined_history, stop=self.stop_list)
            reply = self.clean_reply(reply)

            if len(reply) < 2:
                console.print("[red]Empty reply, retrying...[/red]")
                temp_messages.extend([
                    {"role": "assistant", "content": "..."},
                    {"role": "user", "content": "Error: Please provide a valid function call"}
                ])
                continue

            console.print(f"[bold yellow]>> {reply}[/bold yellow]")

            # Execute command
            result, output = self.engine.execute(reply)

            if result == FunctionResult.ERROR:
                console.print(f"[red]{output}[/red]")
                temp_messages.extend([
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": output}
                ])
            else:
                console.print(f"[bold green]{output}[/bold green]")
                break

        return StepOutput(
            abort=abort,
            reply=reply,
            output=output,
            result=result,
        )

    def run(
        self,
        iterations: int = 10,
        resume: bool = False,
        transient_history: Optional[List[Dict[str, str]]] = None
    ) -> None:
        """
        Run the agent for specified iterations.

        Args:
            iterations: Number of iterations (-1 for infinite)
            resume: Whether to resume from current state
            transient_history: Additional temporary history
        """
        if self.prompt is None and self.system_prompt is None:
            raise ValueError("Agent must have either prompt or system_prompt set")

        transient_history = transient_history or []

        if not resume:
            if self.prompt:
                console.print(f"[bold blue]Prompt:[/bold blue]\n{self.prompt}")
            if self.system_prompt:
                console.print(f"[bold blue]System Prompt:[/bold blue]\n{self.system_prompt}")

            self.reset()
            self.build_initial_messages()

        iter_desc = "infinite" if iterations < 0 else str(iterations)
        console.print(f"[bold green]Running {iter_desc} iterations[/bold green]")

        it = 0
        while iterations < 0 or it < iterations:
            if self.on_iteration_start:
                self.on_iteration_start(self)

            if self.do_stop:
                break

            step_output = self.step(transient_history)
            if self.on_iteration_step:
                self.on_iteration_step(self, step_output)

            if step_output.abort:
                break

            self.history.extend([
                {"role": "assistant", "content": step_output.reply},
                {"role": "user", "content": step_output.output}
            ])

            if self.on_iteration_end:
                self.on_iteration_end(self)

            it += 1

        console.print(f"[bold green]Finished {it} iterations[/bold green]")
