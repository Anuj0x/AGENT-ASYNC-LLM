import setuptools
import os

with open(os.path.join(os.path.dirname(os.path.realpath(__file__)), "README.md"), "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="agentforge",
    version="0.5.0",
    author="Anuj0x",
    author_email="anuj0x@github.com",
    description="Modern async LLM agent framework for creating intelligent, function-calling AI agents",
    url="https://github.com/Anuj0x/agentforge",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=["agentforge", "agentforge.models", "agentforge.engine"],
    install_requires=[
        "rich>=13.0.0",
        "pydantic>=2.5.0,<3",
        "typing-extensions>=4.8.0",
    ],
    extras_require={
        "openai": ["openai>=1.0.0"],
        "huggingface": ["transformers", "jinja2"],
        "replicate": ["replicate"],
        "langfuse": ["langfuse"],
        "dev": [
            "pytest>=7.0.0",
            "pytest-asyncio",
            "pytest-cov",
            "black",
            "isort",
            "mypy",
            "ruff",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
)
