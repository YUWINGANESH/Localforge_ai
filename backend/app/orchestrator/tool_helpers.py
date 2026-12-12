"""Shared tool-call argument parsing and message-history sanitization helpers."""
from __future__ import annotations

import json
from typing import Any


def parse_tool_call_args(raw_args: Any, tool_name: str) -> tuple[dict[str, Any], str]:
    """Parse tool-call arguments and return (args_dict, parse_error_message)."""
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args) if raw_args.strip() else {}
            if not isinstance(parsed, dict):
                return {}, f"Tool '{tool_name}' arguments must be a JSON object."
            raw_args = parsed
        except json.JSONDecodeError as exc:
            return {}, str(exc)
    if not isinstance(raw_args, dict):
        return {}, ""
    if "_json_parse_error" in raw_args:
        return {}, str(raw_args.get("_json_parse_error") or "invalid JSON arguments")
    return raw_args, ""


def append_tool_turn_to_history(
    messages: list[dict[str, Any]],
    *,
    text: str,
    thinking_parts: list[str],
    valid_calls: list[dict[str, Any]],
    tool_observations: list[tuple[str, str, str]],
    deferred_errors: list[str],
    finish_reason: str | None = None,
) -> None:
    """Append assistant turn and tool/user results without poisoning history with broken JSON calls."""
    if valid_calls:
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": text, "tool_calls": valid_calls}
        if thinking_parts:
            assistant_msg["reasoning_content"] = "".join(thinking_parts)
        messages.append(assistant_msg)
        for call_id, t_name, obs in tool_observations:
            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": t_name,
                "tool_name": t_name,
                "content": obs,
            })
    else:
        messages.append({
            "role": "assistant",
            "content": text or "[Attempted tool call with invalid or truncated JSON arguments]",
        })

    if deferred_errors:
        length_note = (
            "\nNote: Response stopped at the output token limit (finish_reason='length'). "
            "Keep tool calls under ~2 KB and use `create_file` + `append_file` for large files."
            if finish_reason == "length"
            else ""
        )
        messages.append({"role": "user", "content": "\n".join(deferred_errors) + length_note})
