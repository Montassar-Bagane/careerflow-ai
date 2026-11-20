"""
Checkpointer configuration for LangGraph persistence.

Provides different checkpointers:
  • MemorySaver   — in-memory (dev / testing)
  • SqliteSaver   — file-based SQLite (local persistence)
  • PostgresSaver — PostgreSQL (production)
"""

from __future__ import annotations

from enum import Enum


class CheckpointerType(str, Enum):
    MEMORY = "memory"
    SQLITE = "sqlite"


def get_checkpointer(
    checkpointer_type: CheckpointerType = CheckpointerType.MEMORY,
    db_path: str = "careerflow_checkpoints.db",
):
    """Create a LangGraph checkpointer.

    Args:
        checkpointer_type: Which backend to use.
        db_path: Path for SQLite database (only used with SQLITE type).

    Returns:
        A LangGraph-compatible checkpointer instance.
    """
    if checkpointer_type == CheckpointerType.MEMORY:
        from langgraph.checkpoint.memory import MemorySaver
        return MemorySaver()

    elif checkpointer_type == CheckpointerType.SQLITE:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        return AsyncSqliteSaver.from_conn_string(db_path)

    raise ValueError(f"Unknown checkpointer type: {checkpointer_type}")
