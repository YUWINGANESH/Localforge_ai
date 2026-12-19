"""Antigravity-style three-tier approval policy engine (Manual / Auto / Turbo)."""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath, PureWindowsPath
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
_TEMP_PROBE_PREFIXES = ("_tmp_", "_probe_")
_TEMP_PROBE_SUFFIXES = frozenset({".py", ".tmp"})


def is_temp_probe_path(relative_path: str | None) -> bool:
    """Return True if relative_path is a safe, non-sensitive temp probe file (_tmp_*/_probe_*.{py,tmp})."""
    if not relative_path or not isinstance(relative_path, str):
        return False
    raw = relative_path.strip()
    if not raw or "\x00" in raw:
        return False

    # Reject absolute paths across POSIX and Windows forms
    if raw.startswith(("/", "\\")) or PureWindowsPath(raw).drive or Path(raw).is_absolute():
        return False

    norm = raw.replace("\\", "/")
    if norm.endswith("/") or PurePosixPath(norm).is_absolute():
        return False

    parts = [part for part in norm.split("/") if part and part != "."]
    if not parts or any(part == ".." for part in parts):
        return False

    # Sensitive path check always takes precedence over temp-probe auto-approval
    if _SENSITIVE_PATH_RE.search(raw) or _SENSITIVE_PATH_RE.search(norm):
        return False
    if any(_SENSITIVE_PATH_RE.search(part) for part in parts):
        return False

    name = PurePosixPath(norm).name
    suffix = PurePosixPath(norm).suffix.lower()
    return name.startswith(_TEMP_PROBE_PREFIXES) and suffix in _TEMP_PROBE_SUFFIXES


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

    if relative_path and _SENSITIVE_PATH_RE.search(relative_path.strip()):
        return True

    if operation == OperationType.DELETE_FILE:
        if is_temp_probe_path(relative_path):
            return False
        return True

    if operation == OperationType.INSTALL_DEPENDENCY:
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
