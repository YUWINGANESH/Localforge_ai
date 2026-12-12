"""Swarm multi-agent package: persistent message board, isolated workspaces, and coordinator."""
from app.database.sqlite_store import get_sqlite_store
from app.swarm.board import BoardMessage, SwarmBoard
from app.swarm.orchestrator import SwarmCoordinator
from app.swarm.workspace_manager import LandResult, SwarmWorkspaceManager, WorkspaceHandle

_global_swarm_board: SwarmBoard | None = None


def get_swarm_board() -> SwarmBoard:
    """Singleton getter for SwarmBoard backed by SQLiteStore."""
    global _global_swarm_board
    if _global_swarm_board is None:
        _global_swarm_board = SwarmBoard(get_sqlite_store())
    return _global_swarm_board


__all__ = [
    "BoardMessage",
    "LandResult",
    "SwarmBoard",
    "SwarmCoordinator",
    "SwarmWorkspaceManager",
    "WorkspaceHandle",
    "get_swarm_board",
]
