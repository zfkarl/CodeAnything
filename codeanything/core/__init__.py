"""Core data types and prompts for Code Anything (lightweight to avoid circular imports)."""

from codeanything.core.types import (
    ExecResult,
    ProbePolicy,
    ProjectionBundle,
    SolveResult,
    Task,
)

__all__ = [
    "Task",
    "ExecResult",
    "ProbePolicy",
    "ProjectionBundle",
    "SolveResult",
]
