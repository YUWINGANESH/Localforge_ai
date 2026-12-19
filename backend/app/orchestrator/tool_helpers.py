"""Shared tool-call argument parsing and message-history sanitization helpers."""
from __future__ import annotations

import json
import re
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


_FILE_PATH_RE = re.compile(
    r"[\w./\\-]+\.(?:py|ts|tsx|js|jsx|html|css|scss|sql|json|md|yml|yaml|sh|ps1)\b",
    re.IGNORECASE,
)
_LIST_ITEM_RE = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*])\s+")


def estimate_worker_steps(
    brief: str,
    *,
    role: str = "",
    workspace_mode: str = "branch",
    base_steps: int = 36,
) -> int:
    """Auto-size a worker's step budget from its brief complexity and role."""
    text = brief or ""
    unique_files = {m.lower() for m in _FILE_PATH_RE.findall(text)}
    list_items = _LIST_ITEM_RE.findall(text)
    complexity = max(len(unique_files), len(list_items))

    is_verifier = workspace_mode == "inherit" or any(
        kw in (role or "").lower() for kw in ("verif", "review", "audit", "inspect")
    )
    if is_verifier and complexity <= 2:
        target = min(base_steps, 24)
    elif complexity >= 7:
        target = max(base_steps, 64)
    elif complexity >= 5:
        target = max(base_steps, 52)
    elif complexity >= 3:
        target = max(base_steps, 40)
    else:
        target = base_steps

    return max(8, min(80, target))


_COMPACTION_CHECKPOINT_HEADER = (
    "[COMPACTED WORKER PROGRESS CHECKPOINT — DO NOT RECREATE OR RE-READ COMPLETED FILES]"
)
_FILE_WRITE_TOOLS = frozenset({"create_file", "write_file", "append_file", "edit_file"})
_CHECK_EXEC_TOOLS = frozenset({"run_checks", "run_python_file", "run_tests"})
_SWARM_ACTION_TOOLS = frozenset({"swarm_add", "swarm_land", "swarm_kill"})

_FILE_FAIL_RE = re.compile(
    r"\b(?:already exists|does not exist|not found|cannot be empty|not a regular file|"
    r"are identical|loop blocked|blocked|permission denied|outside workspace|"
    r"escapes workspace|invalid|failed|error|exception|traceback)\b",
    re.IGNORECASE,
)
_FILE_OK_RE = re.compile(
    r"^(?:successfully\b|no changes detected\b|ok(?:$|\s|:))|\b(?:created|wrote|appended|edited|updated)\b",
    re.IGNORECASE,
)
_READ_MISSING_RE = re.compile(
    r"\b(?:file not found|does not exist|not a regular file|fileaccesserror|no such file)\b",
    re.IGNORECASE,
)
_EXIT_CODE_RE = re.compile(r"\bexit code\s+(-?\d+)\b", re.IGNORECASE)
_CHECK_FAIL_RE = re.compile(
    r"\b(?:failed|fail|error|errors|traceback|exception|assertionerror|"
    r"modulenotfounderror|importerror|syntaxerror|permission denied|timed out|not found|blocked)\b",
    re.IGNORECASE,
)
_CHECK_PASS_RE = re.compile(
    r"\b(?:passed|all checks passed|success|no issues|0 errors)\b|^ok$",
    re.IGNORECASE,
)
_CHECK_SNIPPET_PRIORITY_RE = re.compile(
    r"(?:\b\d+\s+(?:passed|failed|error|errors|skipped|warning|warnings)\b|"
    r"\bfound\s+\d+\s+error|\b(?:failed|error|exception|assertionerror|"
    r"modulenotfounderror|importerror|syntaxerror|permission denied|all checks passed)\b)",
    re.IGNORECASE,
)


def _normalize_compaction_path(raw_path: Any) -> str:
    cleaned = str(raw_path or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _decode_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def _classify_file_tool_result(obs: str | None) -> str:
    if obs is None or not obs.strip():
        return ""
    if _FILE_FAIL_RE.search(obs):
        return "failed"
    if _FILE_OK_RE.search(obs.strip()):
        return "succeeded"
    return ""


def _summarize_check_outcome(obs: str | None) -> str:
    if obs is None or not obs.strip():
        return "ran"

    exit_match = _EXIT_CODE_RE.search(obs)
    if exit_match:
        rc = int(exit_match.group(1))
        if rc == 0:
            status = "PASS"
        elif rc == 5 and "no automated tests collected" in obs.lower():
            status = "PASS (no tests collected)"
        else:
            status = f"FAIL (exit code {rc})"
    elif _CHECK_FAIL_RE.search(obs):
        status = "FAIL"
    elif _CHECK_PASS_RE.search(obs.strip()):
        status = "PASS"
    else:
        status = "ran"

    candidates = [
        ln.strip()
        for ln in obs.splitlines()
        if ln.strip()
        and not ln.strip().startswith("Command completed (exit code")
        and ln.strip() != "... [truncated] ..."
        and ln.strip() != "Traceback (most recent call last):"
    ]
    snippet = ""
    for line in reversed(candidates):
        if _CHECK_SNIPPET_PRIORITY_RE.search(line):
            snippet = line
            break
    if not snippet and candidates:
        snippet = candidates[-1] if status.startswith("FAIL") else candidates[0]

    snippet = re.sub(r"\s+", " ", snippet).replace(" | ", " / ").strip()
    if len(snippet) > 90:
        snippet = snippet[:87] + "..."
    return f"{status}: {snippet}" if snippet else status


def _find_safe_compaction_cut(
    messages: list[dict[str, Any]],
    *,
    min_cut: int,
    keep_tail: int,
) -> int | None:
    """Return a cut index near len(messages)-keep_tail that never splits tool_calls from tool results."""
    n = len(messages)
    safe_tail = max(1, keep_tail)
    target_cut = min(n - 1, max(min_cut, n - safe_tail))
    if target_cut <= min_cut + 1:
        return None

    open_ids: set[str] = set()
    unkeyed_open = 0
    assistant_cuts: list[int] = []
    user_cuts: list[int] = []

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        next_is_tool = idx + 1 < n and messages[idx + 1].get("role") == "tool"
        if min_cut + 1 < idx <= target_cut:
            if role == "assistant":
                if msg.get("tool_calls") or not next_is_tool:
                    assistant_cuts.append(idx)
            elif role == "user":
                if not open_ids and unkeyed_open == 0 and not next_is_tool:
                    user_cuts.append(idx)

        if role == "assistant":
            open_ids.clear()
            unkeyed_open = 0
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict):
                    tc_id = tc.get("id")
                    if tc_id:
                        open_ids.add(str(tc_id))
                    else:
                        unkeyed_open += 1
        elif role == "tool":
            tc_id = msg.get("tool_call_id")
            if tc_id and str(tc_id) in open_ids:
                open_ids.remove(str(tc_id))
            elif unkeyed_open > 0:
                unkeyed_open -= 1
            elif open_ids:
                open_ids.pop()

    if assistant_cuts:
        return assistant_cuts[-1]
    if user_cuts:
        return user_cuts[-1]
    return None


def _record_file_write(
    file_records: dict[str, dict[str, Any]],
    path: str,
    tool_name: str,
    outcome: str,
) -> None:
    rec = file_records.pop(path, None)
    if rec is None:
        rec = {"ops": [], "ever_succeeded": False, "latest_outcome": "", "latest_tool": tool_name}
    if tool_name and tool_name not in rec["ops"]:
        rec["ops"].append(tool_name)
    rec["latest_tool"] = tool_name or rec["latest_tool"]
    if outcome == "succeeded":
        rec["ever_succeeded"] = True
        rec["latest_outcome"] = "succeeded"
    elif outcome == "failed":
        rec["latest_outcome"] = "failed"
    elif not rec["latest_outcome"]:
        rec["latest_outcome"] = ""
    file_records[path] = rec


def _format_file_record(path: str, rec: dict[str, Any]) -> str:
    ops_str = "+".join(rec["ops"]) if rec["ops"] else "edited"
    latest_outcome = rec["latest_outcome"]
    if latest_outcome == "succeeded":
        return f"{path} ({ops_str}: succeeded)"
    if latest_outcome == "failed":
        if rec["ever_succeeded"]:
            return f"{path} ({ops_str}: earlier succeeded; latest {rec['latest_tool']} failed)"
        return f"{path} ({ops_str}: failed)"
    return f"{path} ({ops_str})"


def _seed_from_prior_checkpoint(
    content: str,
    *,
    files_read: dict[str, str],
    file_records: dict[str, dict[str, Any]],
    checks_latest: dict[str, str],
    swarm_actions: list[str],
    wakeups: list[str],
) -> None:
    """Carry forward deduplicated state from an earlier compacted checkpoint message."""
    lines = content.splitlines()
    in_wakeups = False
    wakeup_lines: list[str] = []

    for line in lines[1:]:
        if line.startswith("Anti-repeat rule:"):
            in_wakeups = False
            continue
        if line == "Earlier board instructions:":
            in_wakeups = True
            continue
        if in_wakeups:
            wakeup_lines.append(line)
            continue

        if line.startswith("Files already read: "):
            for item in line[len("Files already read: "):].split(", "):
                item = item.strip()
                if not item or (item.startswith("(+") and item.endswith("earlier)")):
                    continue
                if item.endswith(" (not found)"):
                    p = item[: -len(" (not found)")].strip()
                    files_read.setdefault(p, "not found")
                else:
                    files_read[item] = "read"
        elif line.startswith("Files created/edited: "):
            for item in line[len("Files created/edited: "):].split(" | "):
                item = item.strip()
                if not item or (item.startswith("(+") and item.endswith("earlier)")):
                    continue
                m = re.match(r"^(.+?)\s+\(([^)]+)\)$", item)
                if not m:
                    file_records.setdefault(item, {"ops": [], "ever_succeeded": False, "latest_outcome": "", "latest_tool": ""})
                    continue
                p, detail = m.group(1).strip(), m.group(2).strip()
                ops_part, _, status_part = detail.partition(":")
                ops = [op.strip() for op in ops_part.split("+") if op.strip()]
                status_low = status_part.strip().lower()
                if status_low == "succeeded":
                    rec = {"ops": ops, "ever_succeeded": True, "latest_outcome": "succeeded", "latest_tool": ops[-1] if ops else ""}
                elif "earlier succeeded" in status_low and "failed" in status_low:
                    rec = {"ops": ops, "ever_succeeded": True, "latest_outcome": "failed", "latest_tool": ops[-1] if ops else ""}
                elif status_low == "failed":
                    rec = {"ops": ops, "ever_succeeded": False, "latest_outcome": "failed", "latest_tool": ops[-1] if ops else ""}
                else:
                    rec = {"ops": ops, "ever_succeeded": False, "latest_outcome": "", "latest_tool": ops[-1] if ops else ""}
                file_records[p] = rec
        elif line.startswith("Checks run (latest): "):
            for item in line[len("Checks run (latest): "):].split(" | "):
                item = item.strip()
                if not item or (item.startswith("(+") and item.endswith("earlier)")):
                    continue
                label, sep, outcome = item.partition(" -> ")
                if sep:
                    checks_latest[label.strip()] = outcome.strip()
        elif line.startswith("Swarm actions: "):
            for item in line[len("Swarm actions: "):].split(", "):
                item = item.strip()
                if item and not (item.startswith("(+") and item.endswith("earlier)")) and item not in swarm_actions:
                    swarm_actions.append(item)

    if wakeup_lines:
        for block in "\n".join(wakeup_lines).split("\n---\n"):
            cleaned = block.strip()[:240]
            if cleaned and cleaned not in wakeups:
                wakeups.append(cleaned)


def _format_bounded_items(items: list[str], *, sep: str, max_items: int, max_chars: int) -> str:
    kept = list(items[-max_items:])
    dropped = len(items) - len(kept)
    while len(sep.join(kept)) > max_chars and len(kept) > 1:
        kept.pop(0)
        dropped += 1
    if dropped > 0:
        return f"(+{dropped} earlier){sep}" + sep.join(kept)
    return sep.join(kept)


def compact_worker_messages(
    messages: list[dict[str, Any]],
    *,
    max_messages: int = 26,
    keep_tail: int = 12,
) -> list[dict[str, Any]]:
    """Compact older worker tool turns into a progress checkpoint without breaking tool_call/tool pairs."""
    if len(messages) <= max_messages:
        return messages

    min_cut = 2
    cut = _find_safe_compaction_cut(messages, min_cut=min_cut, keep_tail=keep_tail)
    if cut is None or cut <= min_cut + 1:
        return messages

    files_read: dict[str, str] = {}
    file_records: dict[str, dict[str, Any]] = {}
    checks_latest: dict[str, str] = {}
    swarm_actions: list[str] = []
    wakeups: list[str] = []

    dropped = messages[min_cut:cut]
    for idx, msg in enumerate(dropped):
        role = msg.get("role")
        if role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                continue
            tool_msgs: list[dict[str, Any]] = []
            j = idx + 1
            while j < len(dropped) and dropped[j].get("role") == "tool":
                tool_msgs.append(dropped[j])
                j += 1
            by_call_id = {
                str(tm.get("tool_call_id")): tm
                for tm in tool_msgs
                if tm.get("tool_call_id")
            }

            for tc_idx, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or "")
                args = _decode_tool_args(fn.get("arguments"))
                tc_id = str(tc.get("id") or "")
                matched_tool_msg = by_call_id.get(tc_id) if tc_id else None
                if matched_tool_msg is None and tc_idx < len(tool_msgs):
                    candidate = tool_msgs[tc_idx]
                    if not tc_id or not candidate.get("tool_call_id"):
                        matched_tool_msg = candidate
                obs = str(matched_tool_msg.get("content") or "") if matched_tool_msg is not None else None

                if t_name == "read_file":
                    path = _normalize_compaction_path(args.get("path") or args.get("file_path") or "")
                    if path:
                        if obs and _READ_MISSING_RE.search(obs):
                            files_read.setdefault(path, "not found")
                        else:
                            files_read.pop(path, None)
                            files_read[path] = "read"
                elif t_name in _FILE_WRITE_TOOLS:
                    path = _normalize_compaction_path(args.get("path") or args.get("file_path") or "")
                    if path:
                        _record_file_write(file_records, path, t_name, _classify_file_tool_result(obs))
                elif t_name in _SWARM_ACTION_TOOLS:
                    w_name = str(args.get("name") or "").strip()
                    if w_name:
                        entry = f"{t_name}({w_name})"
                        if entry not in swarm_actions:
                            swarm_actions.append(entry)
                elif t_name in _CHECK_EXEC_TOOLS:
                    if t_name == "run_checks":
                        tool_kind = str(args.get("tool") or "ruff").strip().lower()
                        target = _normalize_compaction_path(args.get("target") or ".") or "."
                        label = f"run_checks({tool_kind}, {target})"
                    elif t_name == "run_python_file":
                        target = _normalize_compaction_path(args.get("path") or args.get("file_path") or ".") or "."
                        label = f"run_python_file({target})"
                    else:
                        framework = str(args.get("framework") or "pytest").strip().lower()
                        target = _normalize_compaction_path(args.get("test_path") or ".") or "."
                        label = f"run_tests({framework}, {target})"
                    checks_latest.pop(label, None)
                    checks_latest[label] = _summarize_check_outcome(obs)
        elif role == "user":
            content = str(msg.get("content") or "")
            if content.startswith("[COMPACTED WORKER PROGRESS CHECKPOINT"):
                _seed_from_prior_checkpoint(
                    content,
                    files_read=files_read,
                    file_records=file_records,
                    checks_latest=checks_latest,
                    swarm_actions=swarm_actions,
                    wakeups=wakeups,
                )
            elif "BOARD MESSAGE #" in content:
                cleaned = content.strip()[:240]
                if cleaned and cleaned not in wakeups:
                    wakeups.append(cleaned)

    summary_lines = [_COMPACTION_CHECKPOINT_HEADER]
    if files_read:
        read_entries = [
            f"{p} (not found)" if status == "not found" else p
            for p, status in files_read.items()
        ]
        summary_lines.append(
            "Files already read: "
            + _format_bounded_items(read_entries, sep=", ", max_items=30, max_chars=1200)
        )
    if file_records:
        write_entries = [_format_file_record(p, rec) for p, rec in file_records.items()]
        summary_lines.append(
            "Files created/edited: "
            + _format_bounded_items(write_entries, sep=" | ", max_items=30, max_chars=1500)
        )
    if checks_latest:
        check_entries = [f"{label} -> {outcome}" for label, outcome in checks_latest.items()]
        summary_lines.append(
            "Checks run (latest): "
            + _format_bounded_items(check_entries, sep=" | ", max_items=10, max_chars=1000)
        )
    if swarm_actions:
        summary_lines.append(
            "Swarm actions: "
            + _format_bounded_items(swarm_actions, sep=", ", max_items=20, max_chars=800)
        )
    if wakeups:
        summary_lines.append("Earlier board instructions:\n" + "\n---\n".join(wakeups[-3:]))
    summary_lines.append(
        "Anti-repeat rule: Do NOT re-read, recreate, or duplicate files listed above unless fixing a specific error "
        "or making a targeted edit. Continue strictly with the remaining unfinished work."
    )
    checkpoint = "\n".join(summary_lines)

    tail = messages[cut:]
    bridge: list[dict[str, Any]] = [{"role": "assistant", "content": "Reviewing progress checkpoint."}]
    bridge.append({"role": "user", "content": checkpoint})
    if tail and tail[0].get("role") == "user":
        bridge.append({"role": "assistant", "content": "Understood, continuing with the remaining steps."})

    compacted = list(messages[:min_cut]) + bridge + tail
    if len(compacted) >= len(messages):
        return messages
    return compacted


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate token count for message history using a chars // 4 heuristic."""
    total_chars = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            total_chars += len(content)
        elif content is not None:
            total_chars += len(json.dumps(content, default=str))
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str):
            total_chars += len(reasoning)
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            total_chars += len(json.dumps(tool_calls, default=str))
    return total_chars // 4


def build_context_warning(
    input_tokens: int,
    context_window: int,
    *,
    model: str = "",
    source: str = "chat",
) -> dict[str, Any] | None:
    """Return a context_warning payload when input usage reaches >= 75% of context_window."""
    if context_window <= 0 or input_tokens <= 0:
        return None
    usage_ratio = input_tokens / context_window
    if usage_ratio < 0.75:
        return None
    level = "critical" if usage_ratio >= 0.90 else "warning"
    usage_pct = round(usage_ratio * 100, 1)
    model_label = f" ({model})" if model else ""
    if level == "critical":
        message = (
            f"Context window{model_label} is {usage_pct}% full ({input_tokens:,} / {context_window:,} tokens). "
            "Start a new conversation now to avoid truncation, degraded quality, or tool loops."
        )
    else:
        message = (
            f"Context window{model_label} is {usage_pct}% full ({input_tokens:,} / {context_window:,} tokens). "
            "Consider starting a new conversation soon to keep responses fast and accurate."
        )
    return {
        "level": level,
        "input_tokens": input_tokens,
        "context_window": context_window,
        "usage_pct": usage_pct,
        "model": model,
        "source": source,
        "message": message,
    }


_WARNING_LEVEL_RANK = {"warning": 1, "critical": 2}


def check_context_warning(
    input_tokens: int,
    context_window: int,
    *,
    last_level: str | None = None,
    model: str = "",
    source: str = "chat",
) -> dict[str, Any] | None:
    """Return a context_warning payload only when crossing into a higher warning level."""
    warn = build_context_warning(input_tokens, context_window, model=model, source=source)
    if warn is None:
        return None
    if _WARNING_LEVEL_RANK.get(warn["level"], 0) <= _WARNING_LEVEL_RANK.get(last_level or "", 0):
        return None
    return warn
