"""
app/ai/types.py

Neutral, provider-agnostic types that flow between memory, the planner,
and every AI provider implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Neutral tool schema (provider format_messages() converts this to wire format)
# ---------------------------------------------------------------------------

@dataclass
class ToolSchema:
    """
    Provider-agnostic tool definition, built from the tools table row.
    Each provider converts this to its own function-calling format.
    """
    name: str
    description: str
    parameters_schema: dict[str, Any]    # JSON Schema — already stored in this format
