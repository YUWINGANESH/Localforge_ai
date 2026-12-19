"""Deterministic high-signal log filtering for LocalForge-AI swarm log exports."""
from __future__ import annotations

import copy
from typing import Any, Literal

LogFilterMode = Literal["raw", "important"]

KEEP_EVENT_TYPES: frozenset[str] = frozenset({
    "loop_abort",
    "budget_extension",
    "approval_required",
    "context_warning",
    "error",
    "phase_transition",
    "recovery_brief",
    "finalizer",
    "swarm_board",
    "swarm_land",
})

EXCLUDE_EVENT_TYPES: frozenset[str] = frozenset({
    "thinking",
    "thought",
})

MUTATING_TOOLS: frozenset[str] = frozenset({
    "create_file",
    "write_file",
    "append_file",
    "edit_file",
    "delete_file",
})

CHECK_EXEC_TOOLS: frozenset[str] = frozenset({
    "run_checks",
    "run_tests",
    "run_python_file",
    "install_dependencies",
    "inspect_error",
})

COORDINATION_TOOLS: frozenset[str] = frozenset({
    "swarm_add",
    "swarm_land",
    "swarm_kill",
    "swarm_limits",
    "swarm_model",
    "update_steps",
    "swarm_title",
    "post_message",
})

HIGH_SIGNAL_TOOLS: frozenset[str] = MUTATING_TOOLS | CHECK_EXEC_TOOLS | COORDINATION_TOOLS

ROUTINE_READ_TOOLS: frozenset[str] = frozenset({
    "read_file",
    "read_files",
    "read_file_outline",
    "read_symbol",
    "list_files",
    "search_files",
    "search_code",
    "inspect_project",
    "detect_dependencies",
    "get_terminal_output",
    "git_status",
    "git_diff",
    "git_log",
    "read_board",
    "swarm_status",
    "swarm_wait",
})

SPECIAL_OUTPUT_KEYWORDS: tuple[str, ...] = (
    "LOOP DETECTED",
    "BUDGET WARNING",
    "LANDING RESERVE",
    "Already read",
)

WRITE_SUMMARY_TOOLS: frozenset[str] = frozenset({
    "create_file",
    "write_file",
    "append_file",
    "edit_file",
})

WRITE_SUMMARY_ARG_KEYS: tuple[str, ...] = ("content", "target", "replacement")
WRITE_SUMMARY_THRESHOLD = 400
WRITE_PREVIEW_CHARS = 160


def _has_special_keyword(output: Any) -> bool:
    text = str(output or "")
    if not text:
        return False
    return any(kw in text for kw in SPECIAL_OUTPUT_KEYWORDS)


def _event_pairing_key(entry: dict[str, Any], payload: dict[str, Any]) -> tuple[str, Any, str]:
    member_name = str(entry.get("member_name") or payload.get("member") or "")
    step = payload.get("step", payload.get("iteration"))
    tool = str(payload.get("tool") or "")
    return (member_name, step, tool)


def _summarize_write_arguments(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of tool arguments with oversized write payloads replaced by a preview stub."""
    if tool_name not in WRITE_SUMMARY_TOOLS or not isinstance(args, dict):
        return args

    updated: dict[str, Any] | None = None
    for key in WRITE_SUMMARY_ARG_KEYS:
        val = args.get(key)
        if isinstance(val, str) and len(val) > WRITE_SUMMARY_THRESHOLD:
            if updated is None:
                updated = dict(args)
            line_count = len(val.splitlines()) or (1 if val else 0)
            preview = val[:WRITE_PREVIEW_CHARS]
            updated[key] = f"[omitted {len(val)} chars, {line_count} lines] {preview}"
    return updated if updated is not None else args


def _clone_and_summarize_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Copy a log row and summarize oversized write tool arguments if applicable."""
    cloned = copy.deepcopy(entry)
    if str(cloned.get("event_type") or "") != "tool_call":
        return cloned
    payload = cloned.get("payload")
    if not isinstance(payload, dict):
        return cloned
    tool_name = str(payload.get("tool") or "")
    args = payload.get("arguments")
    if isinstance(args, dict):
        payload["arguments"] = _summarize_write_arguments(tool_name, args)
    return cloned


def filter_swarm_logs(
    logs: list[dict[str, Any]],
    mode: LogFilterMode = "raw",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter chronological swarm_logs rows according to `mode`.

    Returns `(filtered_logs, stats)` where `stats` contains `total_logs`, `kept_logs`,
    and `excluded_logs`. When `mode == "raw"`, all logs are returned unmodified.
    """
    total_logs = len(logs)
    if mode == "raw":
        return list(logs), {
            "total_logs": total_logs,
            "kept_logs": total_logs,
            "excluded_logs": 0,
        }

    # Pass 1: Identify intrinsic keep/exclude decisions and record pairing keys
    # (member_name, step, tool) for failed or high-signal tool_result rows.
    important_call_keys: set[tuple[str, Any, str]] = set()
    intrinsic_keep: list[bool] = [False] * total_logs

    for idx, entry in enumerate(logs):
        event_type = str(entry.get("event_type") or "")
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}

        if event_type in EXCLUDE_EVENT_TYPES:
            intrinsic_keep[idx] = False
            continue

        if event_type in KEEP_EVENT_TYPES:
            intrinsic_keep[idx] = True
            continue

        if event_type == "tool_result":
            tool_name = str(payload.get("tool") or "")
            is_failure = payload.get("success") is False
            has_keyword = _has_special_keyword(payload.get("output"))
            if is_failure or has_keyword:
                important_call_keys.add(_event_pairing_key(entry, payload))
                intrinsic_keep[idx] = True
            elif tool_name in HIGH_SIGNAL_TOOLS:
                intrinsic_keep[idx] = True
            elif tool_name in ROUTINE_READ_TOOLS:
                intrinsic_keep[idx] = False
            else:
                intrinsic_keep[idx] = True
            continue

        if event_type == "tool_call":
            tool_name = str(payload.get("tool") or "")
            if tool_name in HIGH_SIGNAL_TOOLS:
                intrinsic_keep[idx] = True
            elif tool_name in ROUTINE_READ_TOOLS:
                intrinsic_keep[idx] = False
            else:
                intrinsic_keep[idx] = True
            continue

        intrinsic_keep[idx] = True

    # Pass 2: Emit kept events in chronological order, retaining routine tool_calls
    # whose (member_name, step, tool) matches a failed/special tool_result from Pass 1,
    # and summarizing oversized write payloads.
    kept_logs: list[dict[str, Any]] = []
    for idx, entry in enumerate(logs):
        keep = intrinsic_keep[idx]
        if not keep and str(entry.get("event_type") or "") == "tool_call":
            payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
            if _event_pairing_key(entry, payload) in important_call_keys:
                keep = True
        if keep:
            kept_logs.append(_clone_and_summarize_entry(entry))

    kept_count = len(kept_logs)
    return kept_logs, {
        "total_logs": total_logs,
        "kept_logs": kept_count,
        "excluded_logs": total_logs - kept_count,
    }
