

**Created by [Anuj0x](https://github.com/Anuj0x)** - Expert in Programming & Scripting Languages, Deep Learning & State-of-the-Art AI Models, Generative Models & Autoencoders, Advanced Attention Mechanisms & Model Optimization, Multimodal Fusion & Cross-Attention Architectures, Reinforcement Learning & Neural Architecture Search, AI Hardware Acceleration & MLOps, Computer Vision & Image Processing, Data Management & Vector Databases, Agentic LLMs & Prompt Engineering, Forecasting & Time Series Models, Optimization & Algorithmic Techniques, Blockchain & Decentralized Applications, DevOps, Cloud & Cybersecurity, Quantum AI & Circuit Design, Web Development Frameworks.

Modern async LLM agent framework for creating intelligent, function-calling AI agents. Forge powerful agentic systems with comprehensive type safety, async operations, and enterprise-grade monitoring.

## ✨ Features

- 🚀 **Native Async Support**: Built-in async/await for high-performance LLM operations
- 🎯 **Type-Safe Architecture**: Comprehensive type hints and Pydantic validation throughout
- 🏗️ **Modern Python Stack**: Dataclasses, protocols, advanced typing, and contemporary patterns
- 📊 **Rich Monitoring**: Beautiful console output with usage tracking and cost analysis
- 🧩 **Modular Agent Design**: Clean separation of LLM providers, engines, and orchestration
- 🔄 **Multi-Provider Support**: OpenAI, Replicate, HuggingFace, and extensible custom providers
- 📈 **Advanced Token Management**: Real-time cost calculation and usage optimization
- 🎨 **Flexible Template System**: Extensible message formatting with built-in templates
- 🛡️ **Enterprise Error Handling**: Comprehensive validation, retry logic, and graceful degradation
- ⚡ **High Performance**: Optimized async operations and efficient resource management

## 📦 Installation

```bash
pip install agentforge

# Provider-specific installations
pip install agentforge[openai]      # OpenAI GPT models
pip install agentforge[huggingface] # HuggingFace transformers
pip install agentforge[replicate]   # Replicate API
pip install agentforge[langfuse]    # Langfuse observability

# Development environment
pip install agentforge[dev]         # Testing, linting, type checking
```

## 🚀 Quick Start

### Modern Agent Configuration

```python
from agentforge import (
    OpenAIChatGenerator, GeneratorConfig, AsyncLLM,
    Agent, Engine, Function
)

# Modern configuration with validation
config = GeneratorConfig(
    model="gpt-4-turbo",
    api_key="your-api-key",
    temperature=0.7,
    max_tokens=2048
)

# Async-first LLM interface
llm = AsyncLLM(generator=OpenAIChatGenerator(config))

# Define agentic functions
class DataAnalyzer(Function):
    @property
    def description(self):
        return "Analyze data patterns and extract insights"

    @property
    def example_args(self):
        return [["revenue", "costs", "profit"]]

    def __call__(self, metrics: list[str]) -> dict:
        # Your analysis logic here
        return {"insights": f"Analyzed {len(metrics)} metrics"}

# Forge your agent
engine = Engine()
engine.register(DataAnalyzer())

agent = Agent(llm=llm, engine=engine)
agent.prompt = f"""
You are an expert data analyst. Use available functions to process and analyze data.

Available tools:
{engine.help}

Always respond with valid function calls.
"""

await agent.run_async(iterations=10)
```

### Synchronous Compatibility

```python
# Traditional sync API still supported
from agentforge import OpenAIChatGenerator, LLM, Agent, Engine

generator = OpenAIChatGenerator(
    model="gpt-4",
    api_key="your-key"
)
llm = LLM(generator=generator)

agent = Agent(llm=llm, engine=Engine())
agent.run(iterations=5)
```

## 🎯 Advanced Features

### Async Agent Orchestration

```python
import asyncio
from agentforge import AsyncLLM, OpenAIChatGenerator, GeneratorConfig

async def orchestrate_agents():
    config = GeneratorConfig(model="gpt-4", api_key="key")

    # Multiple agents running concurrently
    agents = [
        Agent(AsyncLLM(OpenAIChatGenerator(config)), Engine())
        for _ in range(3)
    ]

    # Parallel execution
    tasks = [agent.run_async() for agent in agents]
    await asyncio.gather(*tasks)

asyncio.run(orchestrate_agents())
```

### Custom Function Templates

```python
from agentforge import HFChatTemplate, VicunaTemplate

# Advanced chat formatting
hf_template = HFChatTemplate("meta-llama/Llama-2-7b-chat-hf")
vicuna_template = VicunaTemplate()

llm = AsyncLLM(
    generator=OpenAIChatGenerator(config),
    templates=[hf_template]
)
```

### Enterprise Monitoring

```python
from agentforge import GeneratorConfig, OpenAIChatGenerator

config = GeneratorConfig(model="gpt-4-turbo", api_key="key")
generator = OpenAIChatGenerator(config)

# After operations
generator.print_usage()
# Output:
# Token Usage: 2,847 prompt, 156 completion, 3,003 total
# Estimated cost: $0.047
```

### Built-in Agent Functions

```python
from agentforge.functions import Reasoning, Stop, Memory

engine = Engine()
engine.register(Reasoning())  # Chain-of-thought reasoning
engine.register(Memory())     # Persistent memory across calls
engine.register(Stop())       # Controlled termination
```

## 📁 Architecture

```
agentforge/
├── models/           # LLM provider abstractions
│   ├── generators.py # Unified async generator implementations
│   ├── llm.py       # Async/sync LLM interfaces
│   └── templates.py # Message formatting templates
├── engine/          # Agent execution engine
│   ├── function.py  # Type-safe function calling system
│   ├── engine.py    # Command parsing and validation
│   └── agent.py     # Agent orchestration and lifecycle
└── functions/       # Built-in agent capabilities
```

## 🔧 Development

```bash
# Setup development environment
pip install -e .[dev]

# Quality assurance
pytest tests/           # Run test suite
mypy agentforge/        # Type checking
ruff agentforge/        # Linting
black agentforge/       # Code formatting

# Performance profiling
pytest --profile-svg    # Performance analysis
```

## 🤝 Contributing

We welcome contributions! AgentForge is built by the community for the community.

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure type hints and documentation
5. Submit a pull request
