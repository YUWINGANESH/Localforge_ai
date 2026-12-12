"""Antigravity-style three-tier approval policy engine (Manual / Auto / Turbo)."""
from __future__ import annotations

import re
from typing import Literal

from app.schemas.approval import OperationType

ApprovalMode = Literal["manual", "auto", "turbo"]
VALID_APPROVAL_MODES: tuple[str, ...] = ("manual", "auto", "turbo")

_SENSITIVE_PATH_RE = re.compile(
    r"(^|[\\/])(\.env(\..+)?|\.git([\\/]|$)|.*\.(pem|key|pfx|p12)|.*(secret|credential|token).*)$",
    re.IGNORECASE,
)

_RISKY_COMMAND_RE = re.compile(
    r"\b(rm|rmdir|del|erase|format|git\s+push|git\s+reset|git\s+clean|pip\s+install|npm\s+install|pnpm\s+(add|install)|curl|wget|invoke-webrequest)\b",
    re.IGNORECASE,
)

_SAFE_DEV_TOOLS = frozenset({"run_tests", "run_checks"})


def resolve_approval_mode(
    requested: str | None = None,
    *,
    auto_approve: bool = False,
    fallback_mode: str = "manual",
) -> ApprovalMode:
    """Resolve effective approval mode from explicit request, legacy bool, or default."""
    if requested:
        norm = requested.strip().lower()
        if norm in VALID_APPROVAL_MODES:
            return norm  # type: ignore[return-value]
    if auto_approve:
        return "turbo"
    fb = (fallback_mode or "manual").strip().lower()
    if fb in VALID_APPROVAL_MODES:
        return fb  # type: ignore[return-value]
    return "manual"


def should_require_approval(
    mode: ApprovalMode,
    operation: OperationType,
    *,
    tool_name: str = "",
    relative_path: str | None = None,
    command: str | None = None,
    isolated_workspace: bool = False,
    is_conflict: bool = False,
) -> bool:
    """
    Decide whether an operation must pause for interactive user review:
    - 'manual' (Request Review): approve all file edits/deletes, commands, installs, and lands.
    - 'auto'   (Agent Decides): safe workspace edits & checks auto-run; deletions, conflicts,
               sensitive files (.env/keys), dependency installs, and risky shell commands ask.
    - 'turbo'  (Always Proceed): proceed automatically inside workspace (forbidden OS commands still blocked).
    """
    if mode == "manual":
        return True

    if mode == "turbo":
        return False

    # mode == "auto" (Agent Decides)
    if is_conflict:
        return True

    if operation in {OperationType.DELETE_FILE, OperationType.INSTALL_DEPENDENCY}:
        return True

    if relative_path and _SENSITIVE_PATH_RE.search(relative_path.strip()):
        return True

    if operation == OperationType.EXECUTE_COMMAND:
        if command and _RISKY_COMMAND_RE.search(command):
            return True
        if tool_name in _SAFE_DEV_TOOLS or tool_name == "run_python_file":
            return False
        # Arbitrary shell commands outside structured check runners prompt in Auto mode
        return True

    if operation in {OperationType.CREATE_FILE, OperationType.EDIT_FILE}:
        # Isolated swarm branches or normal non-sensitive workspace writes proceed cleanly
        if isolated_workspace or not relative_path or not _SENSITIVE_PATH_RE.search(relative_path):
            return False
        return True

    return True
