"""Swarm multi-agent coordinator, parallel worker runner, and verifier/monitor lifecycle."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import posixpath
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.context.context_builder import CompactContextBuilder
from app.context.scanner import DEFAULT_IGNORE_DIRS, is_ignored_rel_path, is_link_or_junction
from app.database.sqlite_store import SQLiteStore
from app.llm.base import TokenUsage
from app.llm.providers import get_model_context_window
from app.llm.router import LLMRouter
from app.memory.project_memory import MemoryService
from app.memory.session_manager import SessionManager
from app.orchestrator.concurrency import swarm_concurrency
from app.orchestrator.tool_helpers import (
    append_tool_turn_to_history,
    build_context_warning,
    compact_worker_messages,
    estimate_messages_tokens,
    estimate_worker_steps,
    parse_tool_call_args,
)
from app.schemas.approval import ApprovalRequest
from app.security.approval_manager import ApprovalManager
from app.security.approval_policy import ApprovalMode, resolve_approval_mode, should_require_approval
from app.security.path_guard import PathSecurityError, resolve_safe_workspace_path
from app.swarm.board import SwarmBoard
from app.swarm.phase_machine import TurnOutcome, WorkerPhaseTracker
from app.swarm.preflight import build_preflight_context_pack, build_surgical_recovery_brief
from app.swarm.workspace_manager import SwarmWorkspaceManager
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

WORKER_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,23}$")

COORDINATOR_SYSTEM_PROMPT = (
    "You are the Coordinator of a LocalForge-AI 3.0 multi-agent coding swarm.\n"
    "Your job is to break the user's goal into independent, scoped sub-tasks, spawn parallel workers "
    "in isolated workspaces, wait for their completion, integrate (land) their diffs, run a verifier, "
    "clean up finished workers, and deliver a concise verified final report.\n\n"
    "WORKFLOW RULES:\n"
    "1. Call `swarm_title` and `update_steps` early so the user sees the goal and live checklist. Keep your own inspection brief (<=5 high-level reads/searches using targeted `read_file(path, start_line, end_line)` ranges on large files): do NOT read every file yourself — delegate deep reading, debugging, and edits to workers via `swarm_add`.\n"
    "2. Use `swarm_add` to spawn parallel workers (e.g., `backend`, `frontend`, `tests`, `docs`). "
    "Worker step budgets are auto-sized from brief complexity, or you can pass `max_steps` (8-80) on `swarm_add` or adjust budgets mid-run via `swarm_limits`. "
    "Use `workspace='branch'` (default) for workers that edit files so they never overwrite each other; "
    "use `workspace='inherit'` for read-only reviewers or verifiers.\n"
    "3. Always specify exact repository-relative paths in worker briefs (e.g., `backend/main.py`, `frontend/index.html`) "
    "so workers never write files at the wrong folder depth. Keep worker scopes bounded and modular "
    "(instruct them to use `create_file` + `append_file` only for brand-new files >2 KB, and `edit_file`/`write_file` — never `create_file` — to modify existing files). "
    "When a provider and consumer worker share modules (e.g., React/TS), keep export/import styles explicit (`export default` vs named `export function`/`export const`) in both briefs. "
    "If worker B depends on worker A's files, `swarm_land` worker A before spawning worker B so B's branch includes A's files.\n"
    "4. Call `swarm_wait(require_done=true, timeout=300)` to sleep efficiently (supports up to 600s) until workers post `[done]` (or `[incomplete]`/`[error]`) on the board "
    "(do NOT busy-poll `swarm_status` or `read_board`). If `swarm_wait` reports no active workers, revive/land instead of waiting again.\n"
    "5. Workers that go `waiting` can be revived cleanly with `post_message(\"@worker <follow-up instructions>\")` (optionally bump their budget first with `swarm_limits`). "
    "Delegate fixes and test/lint failures back to workers rather than micro-debugging files yourself. "
    "Treat `[incomplete]` and `[error]` as unfinished — never `swarm_land` an `[incomplete]` worker over a newer `[done]` fix (revive it to rebase, or leave it unlanded), and never blindly `swarm_kill` an `[incomplete]` worker without inspecting its diff.\n"
    "6. Once workers finish, call `swarm_land(name=...)` for each `[done]` editing worker to integrate their changes into the main workspace BEFORE calling `swarm_kill`.\n"
    "7. After landing edits, spawn a `verifier` worker (`workspace='inherit'`) or call `run_checks` to verify tests/lint (use `ruff` ONLY on Python files/directories, `tsc` on TypeScript/frontend, and `pytest` on tests). Budget your final steps to finish `swarm_land`, `update_steps`, and final `run_checks` before hitting your step limit.\n"
    "8. Call `swarm_kill` on finished workers only after checking/landing their `[done]` work (`swarm_kill` rejects unlanded `[done]` workspaces unless `force=true`), and call `update_steps` with accurate statuses (`pending|in_progress|done|skipped|failed`).\n"
    "9. Your final response MUST include two clear sections: '## What Was Built' (files created/modified & verified test/check results) "
    "and '## How to Run This Project' (exact setup/install steps, server launch command, URL, and test command)."
)

WORKER_SYSTEM_PROMPT = (
    "You are '{name}' (role: {role}) in a LocalForge-AI 3.0 coding swarm.\n"
    "You are working inside workspace mode '{workspace_mode}'.\n"
    "CRITICAL PATH RULE: Your workspace root IS the repository root. Always write to exact repository-relative paths "
    "(for example, if you own 'backend/', create 'backend/main.py', NOT 'main.py').\n"
    "Read existing files before editing them (using targeted `read_file(path, start_line, end_line)` line ranges for large files), "
    "implement your scoped assignment completely, use `run_checks` when available instead of writing ad-hoc runner scripts "
    "(use `ruff` ONLY on Python targets, `tsc` on TypeScript, `pytest` on tests), and keep calling tools until everything is finished and verified.\n"
    "Use `create_file` ONLY for brand-new files (for new files >2 KB, create a small skeleton with `create_file` and append remaining sections in <2 KB chunks using `append_file`). "
    "To modify an existing file, ALWAYS use `edit_file` or `write_file` (never `create_file`).\n"
    "Do NOT repeat the exact same failing tool call; if an edit or write fails, read the relevant line range or switch to `append_file` / `write_file`.\n"
    "Do NOT stop on prose-only narration; ONLY call `post_message` with `@coordinator [done] <concise summary>` "
    "after all required files are created/updated and checked.\n"
    "If you need coordination with another member, post on the board with `@name` and use `swarm_wait`."
)


@dataclass
class _MemberRuntime:
    name: str
    role: str
    model: str
    provider: str
    status: str  # working | waiting | stopped | killed
    workspace_mode: str
    workspace_path: str
    branch_name: str | None
    brief: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    task: asyncio.Task | None = None
    last_seq_seen: int = 0
    error: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending_wakeups: list[tuple[int, str]] = field(default_factory=list)
    recent_call_signatures: list[str] = field(default_factory=list)
    sigs_since_last_edit: list[str] = field(default_factory=list)
    last_done: bool = False
    last_incomplete: bool = False
    parse_error_counts: dict[str, int] = field(default_factory=dict)
    read_cache: dict[str, str] = field(default_factory=dict)
    last_context_warn_level: str | None = None
    max_steps: int = 36
    steps_completed: int = 0
    last_tool: str = ""
    phase_tracker: WorkerPhaseTracker = field(default_factory=WorkerPhaseTracker)
    seen_read_ranges: dict[str, list[tuple[int, int, int]]] = field(default_factory=dict)
    known_file_total_lines: dict[str, int] = field(default_factory=dict)
    stubbed_read_sigs: set[str] = field(default_factory=set)
    seen_search_sigs: set[str] = field(default_factory=set)
    recovery_context: str = ""
    files_edited: list[str] = field(default_factory=list)
    last_command_output: str = ""
    read_file_window_lines: int = 400


READ_ONLY_WORKER_TOOLS = frozenset({
    "list_files",
    "read_file",
    "read_file_outline",
    "read_symbol",
    "read_files",
    "search_files",
    "search_code",
    "inspect_project",
    "detect_dependencies",
    "inspect_error",
    "get_terminal_output",
    "git_status",
    "git_diff",
    "git_log",
})
FILE_MUTATING_TOOLS = frozenset({"create_file", "write_file", "append_file", "edit_file", "delete_file"})
CHECK_EXEC_TOOLS = frozenset({"run_tests", "run_checks", "run_python_file"})


HIGH_CAP_OBSERVATION_TOOLS = frozenset({"read_file", "read_files", "run_checks", "run_tests", "get_terminal_output"})
VALID_STEP_STATUSES = frozenset({"pending", "in_progress", "done", "skipped", "failed"})


def _normalize_step_status(raw_status: Any) -> str:
    """Normalize step status values to the supported enum."""
    val = str(raw_status or "pending").strip().lower()
    if val in VALID_STEP_STATUSES:
        return val
    if val in {"completed", "complete", "finished", "passed", "success"}:
        return "done"
    if val in {"running", "active", "working", "started"}:
        return "in_progress"
    if val in {"error", "errored", "fail"}:
        return "failed"
    if val in {"skip", "cancelled", "canceled", "omitted"}:
        return "skipped"
    return "pending"


def _truncate_observation(
    obs: str,
    tool_name: str,
    args: dict[str, Any],
    cap: int,
    *,
    context_label: str = "",
) -> str:
    """Truncate oversized tool output while preserving head/tail and actionable span hints."""
    if len(obs) <= cap:
        return obs
    head_len = max(200, min(2000, cap // 3))
    tail_len = max(100, cap - head_len)
    head = obs[:head_len]
    tail = obs[-tail_len:]
    omitted_chars = len(obs) - head_len - tail_len
    total_lines = obs.count("\n") + 1
    head_lines = head.count("\n") + 1
    tail_lines = tail.count("\n") + 1

    if tool_name == "read_file":
        path_arg = str(args.get("path") or args.get("file_path") or "").strip()
        path_hint = f"path='{path_arg}', " if path_arg else ""
        m = re.search(r"Lines (\d+)-(\d+) of (\d+)", obs)
        if m:
            s_line, e_line, tot_lines = int(m.group(1)), int(m.group(2)), int(m.group(3))
            header_offset = 2 if obs.startswith("[cached]\n") else 1
            kept_head_content = max(0, head.count("\n") - header_offset)
            kept_tail_content = tail.count("\n")
            omit_start = min(e_line, s_line + kept_head_content)
            omit_end = max(omit_start, e_line - kept_tail_content)
            span_hint = (
                f" (omitted ~lines {omit_start}-{omit_end} of {tot_lines}; "
                f"call read_file({path_hint}start_line={omit_start}, end_line={min(omit_end, omit_start + 150)}) for targeted span)"
            )
        else:
            omit_start = head_lines
            omit_end = max(omit_start, total_lines - tail_lines)
            span_hint = (
                f" (omitted ~lines {omit_start}-{omit_end} of {total_lines}; "
                f"call read_file({path_hint}start_line={omit_start}, end_line={min(omit_end, omit_start + 150)}) for targeted span)"
            )
    else:
        omit_start = head_lines
        omit_end = max(omit_start, total_lines - tail_lines)
        span_hint = (
            f" (omitted ~lines {omit_start}-{omit_end} of {total_lines} total lines; "
            f"kept first ~{head_lines} and last ~{tail_lines} lines)"
        )

    marker = f"\n... [truncated {omitted_chars} chars{context_label}{span_hint}] ...\n"
    return head + marker + tail


def _sse(event_type: str, data: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


def _make_schema(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        params["required"] = required
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params,
        },
    }


def _invalidate_read_cache_dict(cache: dict[str, str], paths: list[str]) -> None:
    """Invalidate cached file reads for `paths` plus directory/search cache entries."""
    if not cache or not paths:
        return
    norm_paths = [p.replace("\\", "/").lstrip("./") for p in paths if p]
    for key in list(cache.keys()):
        if "|read_file|" in key:
            if any(f"|read_file|{np}|" in key or key.endswith(f"|{np}") for np in norm_paths):
                cache.pop(key, None)
        elif any(np in key for np in norm_paths) or "|" in key:
            cache.pop(key, None)


def _normalize_check_target(raw: Any, *, default: str = ".") -> str:
    """Normalize a relative file or directory target for hierarchical check reconciliation."""
    target = str(raw if raw is not None else default).strip().replace("\\", "/")
    target = re.sub(r"/+", "/", target)
    if not target or target == ".":
        return "."
    target = posixpath.normpath(target).rstrip("/")
    return target or "."


def _check_result_key(tool_name: str, args: dict[str, Any]) -> tuple[str, str]:
    """Normalize `(tool, target)` key so re-runs overwrite earlier check results."""
    if tool_name == "run_checks":
        tool = str(args.get("tool") or "ruff").strip().lower() or "ruff"
        target = _normalize_check_target(args.get("target"), default=".")
        return (tool, target)
    tool = str(args.get("framework") or "pytest").strip().lower() or "pytest"
    target = _normalize_check_target(args.get("test_path"), default=".")
    return (tool, target)


def _is_target_covered_by(child: str, parent: str) -> bool:
    """Return True when `child` matches `parent` or lies strictly under `parent/`."""
    return child == parent or parent == "." or child.startswith(parent + "/")


def _reconcile_check_result(
    latest_checks: dict[tuple[str, str], bool],
    key: tuple[str, str],
    passed: bool,
) -> None:
    """Update `latest_checks` with hierarchical parent/child reconciliation per check tool."""
    tool, target = key
    latest_checks[key] = passed
    if passed:
        for existing_key, existing_passed in list(latest_checks.items()):
            ex_tool, ex_target = existing_key
            if ex_tool == tool and ex_target != target and not existing_passed:
                if _is_target_covered_by(ex_target, target):
                    latest_checks.pop(existing_key, None)
    else:
        for existing_key, existing_passed in list(latest_checks.items()):
            ex_tool, ex_target = existing_key
            if ex_tool == tool and ex_target != target and existing_passed:
                if _is_target_covered_by(target, ex_target):
                    latest_checks.pop(existing_key, None)


def _sanitize_worker_name(raw: str, fallback: str = "worker") -> str:
    cleaned = re.sub(r"[^a-z0-9_-]", "-", (raw or "").strip().lower()).strip("-")
    if not cleaned or cleaned in {"all", "coordinator"} or cleaned.startswith("coordinator-"):
        cleaned = fallback
    return cleaned[:24]


def _canonical_worker_rel_path(ws_path: Path, raw_path: str) -> str:
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        return ""
    try:
        resolved = resolve_safe_workspace_path(ws_path, cleaned)
        return resolved.relative_to(ws_path.resolve()).as_posix()
    except (PathSecurityError, Exception):
        return cleaned.replace("\\", "/").lstrip("./")


def _find_covering_read_range(
    seen_ranges: dict[str, list[tuple[int, int, int]]],
    rel: str,
    start_line: int | None,
    end_line: int | None,
    *,
    known_total: int | None = None,
    default_window: int = 400,
) -> tuple[int, int, int] | None:
    """Return covering `(cov_s, cov_e, prior_step)` if `(start_line, end_line)` was already read."""
    ranges = seen_ranges.get(rel)
    if not ranges:
        return None
    if start_line is None and end_line is None:
        req_s = 1
        req_e = min(known_total, default_window) if known_total is not None else default_window
    elif start_line is not None and end_line is None:
        if known_total is None:
            return None
        req_s = max(1, start_line)
        req_e = max(req_s, known_total)
    else:
        req_s = max(1, start_line or 1)
        req_e = max(req_s, end_line or req_s)
        if known_total is not None:
            req_e = min(req_e, known_total)

    for cov_s, cov_e, prior_step in ranges:
        if cov_s <= req_s and req_e <= cov_e:
            return (cov_s, cov_e, prior_step)
    return None


_READ_SPAN_RE = re.compile(r"^File:\s+(.+?)\s+\(Lines\s+(\d+)-(\d+)\s+of\s+(\d+)\)")
_READ_SYM_SPAN_RE = re.compile(r"^File:\s+(.+?)\s+\(Symbol\s+'[^']*',\s+Lines\s+(\d+)-(\d+)\s+of\s+(\d+)\)")
_READ_BATCH_SPAN_RE = re.compile(r"^=== File:\s+(.+?)\s+\(Lines\s+(\d+)-(\d+)\s+of\s+(\d+)\)\s+===$", re.MULTILINE)


def _record_read_spans_from_output(
    member: _MemberRuntime,
    tool_name: str,
    args: dict[str, Any],
    output: str,
    step: int,
    *,
    hotspots: dict[str, int] | None = None,
) -> int:
    """Record clamped `(start_line, end_line, step)` from read tool outputs (never read_file_outline)."""
    # A header describes the full request. Never stub a range omitted by either output cap.
    if "\n... [truncated " in output or "\n... [Truncated to fit " in output:
        signature = f"{tool_name}:{json.dumps(args, sort_keys=True)}"
        if signature in member.seen_search_sigs:
            return 0
        member.seen_search_sigs.add(signature)
        return 1
    novel = 0
    output = output.removeprefix("[cached]\n")

    spans: list[tuple[str, int, int, int]] = []
    if tool_name == "read_file":
        m = _READ_SPAN_RE.match(output)
        if m:
            spans.append((m.group(1).strip(), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    elif tool_name == "read_symbol":
        m = _READ_SYM_SPAN_RE.match(output)
        if m:
            spans.append((m.group(1).strip(), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    elif tool_name == "read_files":
        for m in _READ_BATCH_SPAN_RE.finditer(output):
            spans.append((m.group(1).strip(), int(m.group(2)), int(m.group(3)), int(m.group(4))))

    ws_path = Path(member.workspace_path)
    for raw_rel, s_line, e_line, tot_lines in spans:
        rel = _canonical_worker_rel_path(ws_path, raw_rel)
        if not rel:
            continue
        member.known_file_total_lines[rel] = tot_lines
        existing = member.seen_read_ranges.setdefault(rel, [])
        if not any(cs <= s_line and e_line <= ce for cs, ce, _ in existing):
            existing.append((s_line, e_line, step))
            novel += 1
        if hotspots is not None and tot_lines > 400:
            hotspots[rel] = max(hotspots.get(rel, 0), tot_lines)
    return novel


def _invalidate_member_read_ranges(member: _MemberRuntime, paths: list[str] | None = None) -> None:
    """Invalidate per-worker read range tracking on edits or swarm_land."""
    ws_path = Path(member.workspace_path)
    member.stubbed_read_sigs.clear()
    member.seen_search_sigs.clear()
    if not paths:
        member.seen_read_ranges.clear()
        member.known_file_total_lines.clear()
        return
    for raw_p in paths:
        rel = _canonical_worker_rel_path(ws_path, raw_p)
        if rel:
            member.seen_read_ranges.pop(rel, None)
            member.known_file_total_lines.pop(rel, None)


def _detect_workspace_check_targets(workspace_root: Path, landed_files: list[str]) -> dict[str, Any]:
    """Inspect non-ignored workspace files to select safe, relevant post-land verification targets."""
    has_py = False
    has_tests = False
    py_targets: list[str] = []
    test_targets: list[str] = []
    ts_landed = any(Path(lf).suffix.lower() in {".ts", ".tsx"} for lf in landed_files)
    py_landed = [lf for lf in landed_files if Path(lf).suffix.lower() in {".py", ".pyi"}]

    for root, dirs, files in os.walk(workspace_root):
        root_p = Path(root)
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in DEFAULT_IGNORE_DIRS
            and not d.startswith(".git")
            and not is_link_or_junction(root_p / d)
        )
        if root_p != workspace_root:
            rel_dir = root_p.relative_to(workspace_root).as_posix()
            if is_ignored_rel_path(rel_dir, DEFAULT_IGNORE_DIRS):
                dirs[:] = []
                continue
        for fname in sorted(files):
            fp = root_p / fname
            if is_link_or_junction(fp):
                continue
            rel = fp.relative_to(workspace_root).as_posix()
            if is_ignored_rel_path(rel, DEFAULT_IGNORE_DIRS):
                continue
            ext = fp.suffix.lower()
            if ext == ".py":
                has_py = True
                if len(py_targets) < 10:
                    py_targets.append(rel)
                if fname.startswith("test_") or fname.endswith("_test.py"):
                    has_tests = True
                    parent_rel = fp.parent.relative_to(workspace_root).as_posix() if fp.parent != workspace_root else ""
                    cand = parent_rel if parent_rel else rel
                    if cand not in test_targets:
                        test_targets.append(cand)

    # Select the nearest project for each changed file, including monorepo packages.
    tsc_targets: set[str] = set()
    if ts_landed:
        for lf in landed_files:
            if Path(lf).suffix.lower() not in {".ts", ".tsx"}:
                continue
            for parent in Path(lf).parents:
                if (workspace_root / parent / "tsconfig.json").is_file():
                    tsc_targets.add(parent.as_posix())
                    break

    return {
        "has_py": has_py,
        "has_tests": has_tests,
        "py_landed": py_landed,
        "py_targets": py_targets,
        "test_targets": test_targets[:3],
        "tsc_targets": sorted(tsc_targets),
    }


class SwarmCoordinator:
    """Orchestrates a multi-agent swarm: coordinator -> parallel workers -> land -> verifier."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        llm_router: LLMRouter,
        settings: Settings,
        store: SQLiteStore,
        board: SwarmBoard,
        approval_manager: ApprovalManager,
        session_manager: SessionManager,
        memory_service: MemoryService | None = None,
        auto_approve: bool = False,
        approval_mode: ApprovalMode | None = None,
        max_coordinator_steps: int | None = None,
        max_worker_steps: int | None = None,
    ):
        self.workspace_root = workspace_root.resolve()
        self.llm = llm_router
        self.settings = settings
        self.store = store
        self.board = board
        self.approval_manager = approval_manager
        self.session_manager = session_manager
        self.memory_service = memory_service if memory_service is not None else MemoryService(store=store)
        self.approval_mode = resolve_approval_mode(
            approval_mode, auto_approve=auto_approve, fallback_mode=settings.approval_mode
        )
        self.auto_approve = self.approval_mode == "turbo"
        self._explicit_worker_steps = max_worker_steps is not None
        self.max_coordinator_steps = max(4, max_coordinator_steps or settings.swarm_max_coordinator_steps)
        self.max_worker_steps = max(4, max_worker_steps or settings.swarm_max_steps_per_worker)

    async def run_stream(
        self,
        goal: str,
        *,
        session_id: str = "default",
        swarm_id: str | None = None,
        model: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[str]:
        """Run a full `/swarm` orchestration turn and stream structured SSE events."""
        sid = swarm_id or f"swarm_{uuid.uuid4().hex[:10]}"
        coord_model_input = model or self.settings.coordinator_model or None
        coord_provider, coord_model = self.llm.resolve_target(model=coord_model_input)

        swarm_concurrency.configure(self.settings.swarm_max_concurrent_workers)
        swarm_concurrency.register_swarm(sid)

        ws_mgr: SwarmWorkspaceManager | None = None
        members: dict[str, _MemberRuntime] = {}
        preserved_workspaces: set[str] = set()
        try:
            title = goal.strip().splitlines()[0][:60] or "Swarm Task"
            self.store.create_swarm(
                swarm_id=sid,
                session_id=session_id,
                title=title,
                goal=goal,
                workspace_root=str(self.workspace_root),
                coordinator_model=f"{coord_provider}:{coord_model}",
                status="running",
            )

            ws_mgr = SwarmWorkspaceManager(self.workspace_root, sid)
            shared_read_cache: dict[str, str] = {}
            event_queue: asyncio.Queue[str] = asyncio.Queue()
            swarm_usage = TokenUsage()
            steps_state: list[dict[str, str]] = []
            board_seq_cursor = {"seq": 0}
            landed_workers: set[str] = set()
            landed_files_all: list[str] = []
            landed_by_done_worker: dict[str, str] = {}
            checks_run_all: list[str] = []
            latest_checks: dict[tuple[str, str], bool] = {}
            initially_failed_checks: dict[tuple[str, str], str] = {}
            file_hotspots: dict[str, int] = {}
            unlanded_preserved: list[dict[str, Any]] = []
            checks_since_land: set[tuple[str, str]] = set()
            coord_budget = self.max_coordinator_steps
            default_worker_steps = self.max_worker_steps
            effective_num_predict = self.settings.num_predict_agent

            async def emit(event_type: str, data: dict[str, Any], *, log_member: str | None = None) -> None:
                if log_member:
                    self.store.append_swarm_log(sid, log_member, str(data.get("event_type") or event_type), data)
                await event_queue.put(_sse(event_type, data))

            async def on_board_message(msg) -> None:
                board_seq_cursor["seq"] = max(board_seq_cursor["seq"], msg.seq)
                await emit("swarm_board", msg.to_dict(), log_member=msg.sender)

                if (cancel_event and cancel_event.is_set()) or not msg.mentions:
                    return
                mention_all = "all" in msg.mentions
                wakeup_text = (
                    f"BOARD MESSAGE #{msg.seq} from @{msg.sender} (you were mentioned):\n"
                    f"{msg.content}\n\n"
                    "Continue with your tools, address the request, and post `@coordinator [done] <summary>` when finished."
                )
                for m in list(members.values()):
                    if m.name == "coordinator" or m.name == msg.sender or m.status == "killed":
                        continue
                    if not mention_all and m.name not in msg.mentions:
                        continue
                    m.pending_wakeups.append((msg.seq, wakeup_text))
                    if m.task is None or m.task.done():
                        m.status = "working"
                        await _emit_member_state(m)
                        m.task = asyncio.create_task(_run_worker(m, ""))

            self.board.add_listener(sid, on_board_message)

            async def notify_approval(req: ApprovalRequest) -> None:
                await emit("approval_required", req.model_dump(mode="json"), log_member="coordinator")
                await emit(
                    "activity",
                    {
                        "phase": "SWARM",
                        "message": f"Approval required: {req.operation.value} on {req.relative_path or req.command}",
                    },
                )

            def _sync_member_db(m: _MemberRuntime) -> None:
                self.store.upsert_swarm_member(
                    sid,
                    m.name,
                    role=m.role,
                    model=m.model,
                    provider=m.provider,
                    status=m.status,
                    workspace_mode=m.workspace_mode,
                    workspace_path=m.workspace_path,
                    branch_name=m.branch_name,
                    brief=m.brief,
                    error=m.error,
                    tokens_in=m.usage.input_tokens,
                    tokens_out=m.usage.output_tokens,
                    cost_usd=m.usage.cost_usd,
                )

            async def _emit_member_state(m: _MemberRuntime) -> None:
                _sync_member_db(m)
                await emit(
                    "swarm_member",
                    {
                        "swarm_id": sid,
                        "name": m.name,
                        "role": m.role,
                        "model": m.model,
                        "provider": m.provider,
                        "status": m.status,
                        "workspace_mode": m.workspace_mode,
                        "branch_name": m.branch_name,
                        "usage": m.usage.to_dict(),
                        "error": m.error,
                    },
                )

            coord_member = _MemberRuntime(
                name="coordinator",
                role="Coordinator",
                model=coord_model,
                provider=coord_provider,
                status="working",
                workspace_mode="inherit",
                workspace_path=str(self.workspace_root),
                branch_name=None,
                brief=goal,
            )
            members["coordinator"] = coord_member
            await _emit_member_state(coord_member)

            await emit(
                "swarm_init",
                {
                    "swarm_id": sid,
                    "title": title,
                    "goal": goal,
                    "coordinator_model": f"{coord_provider}:{coord_model}",
                    "status": "running",
                },
            )
            await emit("route", {"mode": "swarm", "source": "slash_command", "swarm_id": sid, "model": coord_model})
            await emit("start", {"session_id": session_id, "provider": coord_provider, "model": coord_model, "swarm_id": sid})

            async def _run_worker(member: _MemberRuntime, initial_prompt: str) -> None:
                async with swarm_concurrency.semaphore:
                    if cancel_event and cancel_event.is_set():
                        member.status = "stopped"
                        await _emit_member_state(member)
                        return

                    member.status = "working"
                    await _emit_member_state(member)

                    ws_path = Path(member.workspace_path)
                    is_isolated = member.workspace_mode in {"branch", "share"}
                    worker_read_cache = member.read_cache if is_isolated else shared_read_cache
                    registry_kwargs: dict[str, Any] = {
                        "workspace_root": ws_path,
                        "approval_manager": self.approval_manager,
                        "approval_mode": "turbo" if (is_isolated and self.approval_mode != "manual") else self.approval_mode,
                        "isolated_workspace": is_isolated,
                        "read_cache": worker_read_cache,
                    }
                    if "main_workspace_root" in inspect.signature(ToolRegistry.__init__).parameters:
                        registry_kwargs["main_workspace_root"] = self.workspace_root
                    if "read_file_window_lines" in inspect.signature(ToolRegistry.__init__).parameters:
                        registry_kwargs["read_file_window_lines"] = self.settings.swarm_read_file_lines
                    registry = ToolRegistry(**registry_kwargs)
                    member.read_file_window_lines = getattr(
                        registry, "read_file_window_lines", self.settings.swarm_read_file_lines
                    )

                    worker_tools = registry.get_ollama_tools() + [
                        _make_schema(
                            "post_message",
                            "Post a message to the shared swarm board. Include @name to mention a member and [done] when finished.",
                            {"content": {"type": "string", "description": "Message text"}},
                            ["content"],
                        ),
                        _make_schema(
                            "read_board",
                            "Read messages from the shared swarm board.",
                            {"since_seq": {"type": "integer", "description": "Only return messages with seq > since_seq"}},
                        ),
                        _make_schema(
                            "swarm_wait",
                            "Sleep until a new board message arrives mentioning you.",
                            {"timeout": {"type": "integer", "description": "Max seconds to wait (default 30)"}},
                        ),
                    ]

                    if not member.messages:
                        sys_prompt = WORKER_SYSTEM_PROMPT.format(
                            name=member.name,
                            role=member.role,
                            workspace_mode=member.workspace_mode,
                        )
                        member.messages = [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": initial_prompt},
                        ]
                    # Drain any @mention wakeups queued while waiting/stopped (or unread by board reads)
                    unread_pairs = [(seq, txt) for seq, txt in member.pending_wakeups if seq > member.last_seq_seen]
                    member.pending_wakeups.clear()
                    if unread_pairs:
                        max_consumed_seq = max(seq for seq, _ in unread_pairs)
                        combined = "\n\n".join(txt for _, txt in unread_pairs)
                        if member.recovery_context:
                            combined = f"{combined}\n\n{member.recovery_context}"
                            member.recovery_context = ""
                        if member.messages and member.messages[-1].get("role") == "user":
                            member.messages[-1]["content"] = f"{member.messages[-1].get('content', '')}\n\n{combined}"
                        else:
                            member.messages.append({"role": "user", "content": combined})
                        member.last_seq_seen = max(member.last_seq_seen, max_consumed_seq)
                        # Fresh coordinator wakeup resets phase/stall/failure counters for the new turn
                        member.phase_tracker.reset_on_wakeup()
                        member.last_done = False
                        member.last_incomplete = False
                        member.sigs_since_last_edit.clear()
                        member.stubbed_read_sigs.clear()
                        member.parse_error_counts.clear()

                    w_messages = member.messages

                    posted_done = False
                    posted_incomplete = False
                    last_summary = ""
                    prose_turns = 0
                    actions_taken = 0
                    worker_budget = member.max_steps
                    extended_budget = False
                    step = 0

                    try:
                        while step < worker_budget:
                            step += 1
                            worker_budget = max(worker_budget, member.max_steps)
                            if cancel_event and cancel_event.is_set() or member.status == "killed":
                                break

                            member.messages[:] = compact_worker_messages(member.messages)
                            tool_calls: list[dict[str, Any]] = []
                            parts: list[str] = []
                            thinking_parts: list[str] = []
                            step_usage = TokenUsage()
                            step_finish_reason: str | None = None

                            # Resolve current model dynamically in case coordinator switched it via swarm_model
                            async for delta in self.llm.stream_events(
                                w_messages,
                                tools=worker_tools,
                                model=member.model,
                                provider=member.provider,
                                cancel_event=cancel_event,
                                max_tokens=effective_num_predict,
                                usage_scope=f"swarm:{sid}:{member.name}",
                            ):
                                if delta.thinking:
                                    thinking_parts.append(delta.thinking)
                                if delta.text:
                                    parts.append(delta.text)
                                if delta.tool_calls:
                                    tool_calls.extend(delta.tool_calls)
                                if delta.finish_reason:
                                    step_finish_reason = delta.finish_reason
                                if delta.usage:
                                    step_usage.add(delta.usage)
                                    member.usage.add(delta.usage)
                                    swarm_usage.add(delta.usage)

                            if step_usage.input_tokens or step_usage.output_tokens:
                                await _emit_member_state(member)
                                await emit("usage", swarm_usage.to_dict())

                            effective_input_tokens = step_usage.input_tokens or estimate_messages_tokens(w_messages)
                            ctx_window = get_model_context_window(
                                member.provider, member.model, self.settings.context_window
                            )
                            warn_payload = build_context_warning(
                                effective_input_tokens,
                                ctx_window,
                                model=member.model,
                                source=f"swarm:{member.name}",
                            )
                            if warn_payload:
                                if warn_payload["level"] != member.last_context_warn_level:
                                    member.last_context_warn_level = warn_payload["level"]
                                    await emit("context_warning", warn_payload, log_member=member.name)
                            else:
                                member.last_context_warn_level = None

                            if thinking_parts:
                                await emit(
                                    "swarm_worker_log",
                                    {
                                        "swarm_id": sid,
                                        "member": member.name,
                                        "event_type": "thinking",
                                        "step": step,
                                        "text": "".join(thinking_parts)[:600],
                                    },
                                    log_member=member.name,
                                )

                            text = "".join(parts)
                            if text:
                                last_summary = text

                            if not tool_calls:
                                prose_turns += 1
                                # Do not abort mid-task if the model narrated before acting; nudge it back to tools.
                                if not posted_done and prose_turns < 3 and step < worker_budget:
                                    w_messages.append({"role": "assistant", "content": text})
                                    length_hint = (
                                        " Your previous response hit the output token limit (`finish_reason='length'`); keep output concise."
                                        if step_finish_reason == "length"
                                        else ""
                                    )
                                    w_messages.append({
                                        "role": "user",
                                        "content": (
                                            "Continue using tools to finish creating/checking your files."
                                            f"{length_hint} "
                                            "Only call `post_message` with `@coordinator [done] <summary>` once your work is complete."
                                        ),
                                    })
                                    continue
                                if not posted_done:
                                    if actions_taken == 0:
                                        msg_text = (
                                            f"@coordinator [incomplete] Worker stopped after {prose_turns} prose-only turn(s) "
                                            f"without calling tools. {last_summary[:400]}"
                                        )
                                        await self.board.post_message(sid, member.name, msg_text)
                                        posted_incomplete = True
                                        member.last_incomplete = True
                                        member.last_done = False
                                    else:
                                        msg_text = f"@coordinator [done] {last_summary[:800] or 'Completed assigned work.'}"
                                        await self.board.post_message(sid, member.name, msg_text)
                                        posted_done = True
                                        member.last_done = True
                                        member.last_incomplete = False
                                break

                            prose_turns = 0
                            actions_taken += 1
                            member.steps_completed += 1

                            valid_calls: list[dict[str, Any]] = []
                            tool_observations: list[tuple[str, str, str]] = []
                            deferred_errors: list[str] = []
                            abort_reason = ""
                            has_mutation = False
                            has_check = False
                            check_failed = False
                            has_board_post = False
                            novel_read_units = 0
                            has_wait_only = True
                            turn_failed_sigs: list[str] = []
                            all_turn_calls_failed = True

                            for call in tool_calls:
                                call_id = str(call.get("id") or "") or f"call_{step}_{len(valid_calls)}"
                                fn = call.get("function") or {}
                                t_name = str(fn.get("name") or "")
                                member.last_tool = t_name
                                t_args, parse_error = parse_tool_call_args(fn.get("arguments") or {}, t_name)

                                await emit(
                                    "swarm_worker_log",
                                    {
                                        "swarm_id": sid,
                                        "member": member.name,
                                        "event_type": "tool_call",
                                        "step": step,
                                        "tool": t_name,
                                        "arguments": t_args,
                                    },
                                    log_member=member.name,
                                )

                                if parse_error:
                                    ok = False
                                    has_wait_only = False
                                    target_m = re.search(r"target='([^']+)'", parse_error)
                                    err_key = f"{t_name}:{target_m.group(1) if target_m else ''}"
                                    err_count = member.parse_error_counts.get(err_key, 0) + 1
                                    member.parse_error_counts[err_key] = err_count
                                    turn_failed_sigs.append(f"parse_error:{err_key}")
                                    extra = (
                                        " STOP repeating the same large payload: write a small <1.5 KB initial file with `create_file` "
                                        "and add remaining sections in small chunks using `append_file`."
                                        if err_count >= 2
                                        else ""
                                    )
                                    obs = f"Invalid JSON tool arguments for {t_name}: {parse_error}{extra}"
                                    deferred_errors.append(obs)
                                else:
                                    call_sig = f"{t_name}:{json.dumps(t_args, sort_keys=True)}"
                                    loop_blocked_msg = ""
                                    if t_name == "read_file":
                                        if call_sig in member.stubbed_read_sigs:
                                            loop_blocked_msg = (
                                                f"LOOP DETECTED: You already called '{t_name}' with identical arguments after receiving a cached range hint. "
                                                "Use `start_line=N` to read further, `read_symbol`, or edit target files."
                                            )
                                    elif t_name in READ_ONLY_WORKER_TOOLS:
                                        # Block on the 2nd identical read-only/search call since the last edit
                                        if call_sig in member.sigs_since_last_edit[-8:]:
                                            loop_blocked_msg = (
                                                f"LOOP DETECTED: You already called '{t_name}' with identical arguments since your last edit. "
                                                "Use the earlier output, edit/create a file, or post status."
                                            )
                                    elif t_name in CHECK_EXEC_TOOLS:
                                        if call_sig in member.sigs_since_last_edit[-6:]:
                                            loop_blocked_msg = (
                                                f"LOOP DETECTED: You already ran '{t_name}' with these exact arguments and have not edited any files since. "
                                                "Edit the code before re-running checks/tests."
                                            )
                                    elif t_name != "swarm_wait":
                                        if call_sig in member.recent_call_signatures[-6:]:
                                            if t_name == "edit_file":
                                                loop_blocked_msg = (
                                                    "LOOP DETECTED: You already called `edit_file` with those exact arguments. "
                                                    "Call `read_file` on the target lines and supply a DIFFERENT edit, or rewrite with `write_file`/`create_file`+`append_file`."
                                                )
                                            elif t_name in {"create_file", "write_file", "append_file"}:
                                                loop_blocked_msg = (
                                                    f"LOOP DETECTED: You already called `{t_name}` with those exact arguments. "
                                                    "Do NOT repeat identical file writes. Move to the next chunk/file or fix errors."
                                                )
                                            else:
                                                loop_blocked_msg = (
                                                    f"LOOP DETECTED: You already called `{t_name}` with those exact arguments. "
                                                    "Choose a different tool or different arguments."
                                                )

                                    if loop_blocked_msg:
                                        ok = False
                                        obs = loop_blocked_msg
                                        has_wait_only = False
                                        turn_failed_sigs.append(call_sig)
                                    else:
                                        stub_hit: tuple[int, int, int] | None = None
                                        stub_rel = ""
                                        if t_name == "read_file":
                                            raw_p = str(t_args.get("path") or t_args.get("file_path") or "")
                                            stub_rel = _canonical_worker_rel_path(ws_path, raw_p)
                                            try:
                                                req_s = int(t_args["start_line"]) if t_args.get("start_line") else None
                                                req_e = int(t_args["end_line"]) if t_args.get("end_line") else None
                                            except (TypeError, ValueError):
                                                req_s, req_e = None, None
                                            if stub_rel:
                                                stub_hit = _find_covering_read_range(
                                                    member.seen_read_ranges,
                                                    stub_rel,
                                                    req_s,
                                                    req_e,
                                                    known_total=member.known_file_total_lines.get(stub_rel),
                                                    default_window=member.read_file_window_lines,
                                                )

                                        if stub_hit is not None:
                                            cov_s, cov_e, prior_step = stub_hit
                                            ok = True
                                            obs = (
                                                f"[cached] Already read {stub_rel} lines {cov_s}-{cov_e} in step {prior_step} "
                                                f"— use start_line={cov_e + 1} to read further."
                                            )
                                            member.stubbed_read_sigs.add(call_sig)
                                            has_wait_only = False
                                            all_turn_calls_failed = False
                                            member.parse_error_counts.clear()
                                        else:
                                            member.recent_call_signatures = (member.recent_call_signatures + [call_sig])[-20:]
                                            member.sigs_since_last_edit = (member.sigs_since_last_edit + [call_sig])[-20:]

                                            if t_name == "post_message":
                                                has_board_post = True
                                                has_wait_only = False
                                                content = str(t_args.get("content") or "")
                                                msg = await self.board.post_message(sid, member.name, content)
                                                if msg.is_done:
                                                    posted_done = True
                                                    member.last_done = True
                                                    member.last_incomplete = False
                                                elif "[incomplete" in content.lower() or "[error]" in content.lower():
                                                    member.last_incomplete = True
                                                    member.last_done = False
                                                obs = f"Posted board message #{msg.seq}."
                                                ok = True
                                            elif t_name == "read_board":
                                                since = int(t_args.get("since_seq") or 0)
                                                rows = self.board.read_board(sid, since_seq=since)
                                                if rows:
                                                    member.last_seq_seen = max(member.last_seq_seen, rows[-1].seq)
                                                obs = json.dumps([r.to_dict() for r in rows])
                                                ok = True
                                            elif t_name == "swarm_wait":
                                                timeout_s = float(t_args.get("timeout") or 30)
                                                member.status = "waiting"
                                                await _emit_member_state(member)
                                                msgs = await self.board.wait_for_messages(
                                                    sid,
                                                    since_seq=member.last_seq_seen,
                                                    for_recipient=member.name,
                                                    ignore_sender=member.name,
                                                    timeout=min(timeout_s, 120.0),
                                                    cancel_event=cancel_event,
                                                )
                                                member.status = "working"
                                                await _emit_member_state(member)
                                                if msgs:
                                                    member.last_seq_seen = max(member.last_seq_seen, msgs[-1].seq)
                                                obs = json.dumps([m.to_dict() for m in msgs]) if msgs else "Timed out waiting for messages."
                                                ok = True
                                            else:
                                                res = await registry.execute_tool(
                                                    t_name,
                                                    t_args,
                                                    approval_notifier=notify_approval,
                                                    cancel_event=cancel_event,
                                                )
                                                ok = res.success
                                                obs = res.output if res.success else (res.error or res.output)
                                                cap = max(400, self.settings.max_observation_chars)
                                                if t_name in HIGH_CAP_OBSERVATION_TOOLS:
                                                    cap = max(cap, 12000)
                                                obs = _truncate_observation(obs, t_name, t_args, cap)

                                            if t_name in FILE_MUTATING_TOOLS:
                                                has_mutation |= ok
                                                has_wait_only = False
                                                if ok:
                                                    rel_mut = _canonical_worker_rel_path(
                                                        ws_path, str(t_args.get("path") or t_args.get("file_path") or "")
                                                    )
                                                    if rel_mut and rel_mut not in member.files_edited:
                                                        member.files_edited.append(rel_mut)
                                                    _invalidate_member_read_ranges(member, [rel_mut] if rel_mut else None)
                                            elif t_name in CHECK_EXEC_TOOLS:
                                                has_check = True
                                                has_wait_only = False
                                                member.last_command_output = obs
                                                if not ok:
                                                    check_failed = True
                                                if t_name in {"run_checks", "run_tests"} and member.workspace_mode == "inherit":
                                                    chk_key = _check_result_key(t_name, t_args)
                                                    if not ok:
                                                        initially_failed_checks.setdefault(chk_key, obs[:200])
                                                    _reconcile_check_result(latest_checks, chk_key, ok)
                                                    checks_run_all.append(
                                                        f"{t_name}({t_args.get('tool') or t_args.get('test_path') or '.'}): "
                                                        f"{'pass' if ok else 'fail'}"
                                                    )
                                                    checks_since_land.add(chk_key)
                                            elif t_name in READ_ONLY_WORKER_TOOLS:
                                                has_wait_only = False
                                                if ok:
                                                    if t_name in {"read_file", "read_symbol", "read_files"}:
                                                        novel_read_units += _record_read_spans_from_output(
                                                            member,
                                                            t_name,
                                                            t_args,
                                                            obs,
                                                            step,
                                                            hotspots=file_hotspots,
                                                        )
                                                    elif call_sig not in member.seen_search_sigs:
                                                        member.seen_search_sigs.add(call_sig)
                                                        novel_read_units += 1

                                            if ok:
                                                all_turn_calls_failed = False
                                                member.parse_error_counts.clear()
                                                if t_name in FILE_MUTATING_TOOLS:
                                                    member.sigs_since_last_edit.clear()
                                            else:
                                                if t_name not in CHECK_EXEC_TOOLS:
                                                    turn_failed_sigs.append(call_sig)
                                                else:
                                                    all_turn_calls_failed = False

                                    valid_calls.append(call)
                                    tool_observations.append((call_id, t_name, obs))

                                await emit(
                                    "swarm_worker_log",
                                    {
                                        "swarm_id": sid,
                                        "member": member.name,
                                        "event_type": "tool_result",
                                        "step": step,
                                        "tool": t_name,
                                        "success": ok,
                                        "output": obs[:400],
                                    },
                                    log_member=member.name,
                                )

                            append_tool_turn_to_history(
                                w_messages,
                                text=text,
                                thinking_parts=thinking_parts,
                                valid_calls=valid_calls,
                                tool_observations=tool_observations,
                                deferred_errors=deferred_errors,
                                finish_reason=step_finish_reason,
                            )

                            failed_sig_tuple = tuple(sorted(set(turn_failed_sigs))) if (all_turn_calls_failed and turn_failed_sigs) else ()
                            turn_outcome = TurnOutcome(
                                has_mutation=has_mutation,
                                has_check=has_check,
                                check_failed=check_failed,
                                has_board_post=has_board_post,
                                novel_read_units=novel_read_units,
                                all_failed_identical=bool(
                                    failed_sig_tuple and failed_sig_tuple == member.phase_tracker.last_failed_turn_sigs
                                ),
                                has_wait_only=has_wait_only,
                            )
                            phase_res = member.phase_tracker.record_turn(
                                turn_outcome,
                                failed_sigs=failed_sig_tuple,
                            )
                            if phase_res.phase_changed:
                                await emit(
                                    "swarm_worker_log",
                                    {
                                        "swarm_id": sid,
                                        "member": member.name,
                                        "event_type": "phase_transition",
                                        "step": step,
                                        "from_phase": phase_res.previous_phase.value,
                                        "to_phase": phase_res.new_phase.value,
                                        "phase": phase_res.new_phase.value,
                                    },
                                    log_member=member.name,
                                )

                            if not abort_reason and not posted_done and phase_res.abort_reason:
                                abort_reason = phase_res.abort_reason

                            if abort_reason:
                                prev_p, new_p = member.phase_tracker.mark_aborted()
                                if prev_p != new_p:
                                    await emit(
                                        "swarm_worker_log",
                                        {
                                            "swarm_id": sid,
                                            "member": member.name,
                                            "event_type": "phase_transition",
                                            "step": step,
                                            "from_phase": prev_p.value,
                                            "to_phase": new_p.value,
                                            "phase": new_p.value,
                                        },
                                        log_member=member.name,
                                    )
                                recovery_brief = build_surgical_recovery_brief(
                                    ws_path,
                                    member.brief,
                                    error_reason=abort_reason,
                                    last_command_output=member.last_command_output,
                                    touched_files=member.files_edited,
                                    read_files=list(member.seen_read_ranges.keys()),
                                )
                                member.recovery_context = recovery_brief
                                await emit(
                                    "swarm_worker_log",
                                    {
                                        "swarm_id": sid,
                                        "member": member.name,
                                        "event_type": "recovery_brief",
                                        "step": step,
                                        "text": recovery_brief[:800],
                                    },
                                    log_member=member.name,
                                )
                                await emit(
                                    "swarm_worker_log",
                                    {
                                        "swarm_id": sid,
                                        "member": member.name,
                                        "event_type": "loop_abort",
                                        "step": step,
                                        "text": abort_reason,
                                    },
                                    log_member=member.name,
                                )
                                recovery_preview = recovery_brief[:450]
                                await self.board.post_message(
                                    sid,
                                    member.name,
                                    f"@coordinator [incomplete] {abort_reason} {last_summary[:300]}\n{recovery_preview}".strip(),
                                )
                                posted_incomplete = True
                                member.last_incomplete = True
                                member.last_done = False
                                break

                            if not posted_done and phase_res.nudge_message:
                                if w_messages and w_messages[-1].get("role") == "user":
                                    w_messages[-1]["content"] = f"{w_messages[-1].get('content', '')}\n\n{phase_res.nudge_message}"
                                else:
                                    w_messages.append({"role": "user", "content": phase_res.nudge_message})

                            if posted_done:
                                prev_p, new_p = member.phase_tracker.mark_done()
                                if prev_p != new_p:
                                    await emit(
                                        "swarm_worker_log",
                                        {
                                            "swarm_id": sid,
                                            "member": member.name,
                                            "event_type": "phase_transition",
                                            "step": step,
                                            "from_phase": prev_p.value,
                                            "to_phase": new_p.value,
                                            "phase": new_p.value,
                                        },
                                        log_member=member.name,
                                    )
                                break
                            if step >= worker_budget and not extended_budget and actions_taken > 0 and not (cancel_event and cancel_event.is_set()):
                                extended_budget = True
                                worker_budget += 12
                                await emit(
                                    "swarm_worker_log",
                                    {
                                        "swarm_id": sid,
                                        "member": member.name,
                                        "event_type": "budget_extension",
                                        "step": step,
                                        "text": f"Granted +12 grace steps (new limit: {worker_budget}) to finish active work.",
                                    },
                                    log_member=member.name,
                                )

                        if not posted_done and not posted_incomplete and member.status != "killed":
                            member.last_incomplete = True
                            member.last_done = False
                            recovery_brief = build_surgical_recovery_brief(
                                ws_path,
                                member.brief,
                                error_reason=f"Step limit reached after {actions_taken} tool turn(s).",
                                last_command_output=member.last_command_output,
                                touched_files=member.files_edited,
                                read_files=list(member.seen_read_ranges.keys()),
                            )
                            member.recovery_context = recovery_brief
                            await emit(
                                "swarm_worker_log",
                                {
                                    "swarm_id": sid,
                                    "member": member.name,
                                    "event_type": "recovery_brief",
                                    "step": step,
                                    "text": recovery_brief[:800],
                                },
                                log_member=member.name,
                            )
                            await self.board.post_message(
                                sid,
                                member.name,
                                (
                                    f"@coordinator [incomplete] Step limit reached after {actions_taken} tool turn(s). "
                                    f"{last_summary[:400] or 'Handing back before finishing all steps.'}\n"
                                    f"{recovery_brief[:400]}"
                                ),
                            )
                        if member.status != "killed":
                            # If another @mention arrived after our last board read while we were mid-step, revive cleanly
                            pending_after_read = [txt for seq, txt in member.pending_wakeups if seq > member.last_seq_seen]
                            if pending_after_read and not (cancel_event and cancel_event.is_set()):
                                member.task = asyncio.create_task(_run_worker(member, ""))
                            else:
                                member.pending_wakeups.clear()
                                member.status = "waiting"
                                await _emit_member_state(member)
                    except asyncio.CancelledError:
                        if member.status != "killed":
                            member.status = "stopped"
                            await _emit_member_state(member)
                    except Exception as exc:
                        logger.exception("Worker %s failed: %s", member.name, exc)
                        member.error = str(exc)
                        member.status = "stopped"
                        member.last_incomplete = True
                        member.last_done = False
                        await _emit_member_state(member)
                        await self.board.post_message(sid, member.name, f"@coordinator [error] Error: {exc}")

            def _spawn_worker(
                name: str,
                role: str,
                brief: str,
                *,
                model_override: str | None = None,
                workspace_mode: str = "branch",
                max_steps: int | None = None,
            ) -> _MemberRuntime:
                safe_name = _sanitize_worker_name(name)
                if safe_name in members:
                    suffix = 2
                    while f"{safe_name[:20]}-{suffix}" in members:
                        suffix += 1
                    safe_name = f"{safe_name[:20]}-{suffix}"

                default_worker_model = (
                    self.settings.verifier_model if "verif" in role.lower() and self.settings.verifier_model
                    else self.settings.worker_model or None
                )
                w_provider, w_model = self.llm.resolve_target(model=model_override or default_worker_model)
                handle = ws_mgr.create_workspace(safe_name, mode=workspace_mode)
                if max_steps is not None:
                    resolved_steps = max(4, min(80, int(max_steps)))
                elif self._explicit_worker_steps:
                    resolved_steps = default_worker_steps
                else:
                    resolved_steps = estimate_worker_steps(
                        brief,
                        role=role,
                        workspace_mode=handle.mode,
                        base_steps=default_worker_steps,
                    )
                m = _MemberRuntime(
                    name=safe_name,
                    role=role or "Worker",
                    model=w_model,
                    provider=w_provider,
                    status="working",
                    workspace_mode=handle.mode,
                    workspace_path=str(handle.path),
                    branch_name=handle.branch_name,
                    brief=brief,
                    max_steps=resolved_steps,
                    phase_tracker=WorkerPhaseTracker(role=role or "Worker"),
                    read_file_window_lines=self.settings.swarm_read_file_lines,
                )
                members[safe_name] = m
                preflight_pack = build_preflight_context_pack(
                    handle.path,
                    brief,
                    goal,
                    memory_service=self.memory_service,
                    memory_workspace_root=self.workspace_root,
                )
                initial_prompt = f"YOUR ASSIGNMENT:\n{brief}\n\nSWARM GOAL:\n{goal}"
                if preflight_pack:
                    initial_prompt = f"{initial_prompt}\n\n{preflight_pack}"
                m.task = asyncio.create_task(_run_worker(m, initial_prompt))
                return m

            coordinator_tools = [
                _make_schema(
                    "swarm_title",
                    "Set a concise title for this swarm session in the UI.",
                    {"title": {"type": "string", "description": "Short swarm title"}},
                    ["title"],
                ),
                _make_schema(
                    "update_steps",
                    "Update the live checklist of swarm execution steps shown to the user.",
                    {
                        "steps": {
                            "type": "array",
                            "description": "Ordered list of {title, status} where status is pending|in_progress|done|skipped|failed",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "title": {"type": "string"},
                                    "status": {"type": "string"},
                                },
                                "required": ["title", "status"],
                            },
                        }
                    },
                    ["steps"],
                ),
                _make_schema(
                    "swarm_add",
                    "Spawn one or more workers with scoped briefs. Pass `tasks` array to shard into <name>-1..N.",
                    {
                        "name": {"type": "string", "description": "Lowercase worker roster name (e.g. 'backend', 'tests', 'verifier')"},
                        "role": {"type": "string", "description": "Short job title (e.g. 'API Engineer', 'Verifier')"},
                        "brief": {"type": "string", "description": "What this worker owns and what done looks like"},
                        "model": {"type": "string", "description": "Optional model override (e.g. 'deepseek-reasoner' or 'gemini:gemini-2.5-flash')"},
                        "workspace": {"type": "string", "description": "'branch' (isolated edit copy, default), 'share' (isolated copy), or 'inherit' (shared root for readers/verifiers)"},
                        "max_steps": {"type": "integer", "description": "Optional step limit for this worker (8-80; auto-sized from brief complexity if omitted)"},
                        "tasks": {"type": "array", "items": {"type": "string"}, "description": "Optional per-worker task slices to spawn <name>-1..N in parallel"},
                    },
                    ["name", "brief"],
                ),
                _make_schema(
                    "swarm_limits",
                    "Dynamically adjust step budgets or output token limits for a worker, future workers, coordinator, or output_tokens.",
                    {
                        "name": {"type": "string", "description": "Optional worker name to adjust (omit to adjust defaults/coordinator)"},
                        "max_steps": {"type": "integer", "description": "New worker step budget (8-80)"},
                        "max_coordinator_steps": {"type": "integer", "description": "New coordinator step budget (8-160)"},
                        "output_tokens": {"type": "integer", "description": "Max output tokens per LLM turn (1024-8192)"},
                    },
                ),
                _make_schema(
                    "swarm_status",
                    "List all swarm members, their model, provider, status (working/waiting/stopped/killed), and token usage.",
                    {},
                ),
                _make_schema(
                    "swarm_model",
                    "Switch a worker's (or coordinator's) model.",
                    {
                        "name": {"type": "string", "description": "Member name"},
                        "model": {"type": "string", "description": "New model name or provider:model"},
                    },
                    ["name", "model"],
                ),
                _make_schema(
                    "swarm_land",
                    "Diff and integrate a worker's isolated workspace changes back into the main workspace (diff-gated by ApprovalManager).",
                    {
                        "name": {"type": "string", "description": "Worker name whose edits to land"},
                        "force": {"type": "boolean", "description": "Optional override to land an incomplete worker even if files overlap with [done] work"},
                    },
                    ["name"],
                ),
                _make_schema(
                    "swarm_kill",
                    "Terminate a finished worker and clean up its isolated workspace.",
                    {
                        "name": {"type": "string", "description": "Worker name to kill"},
                        "force": {
                            "type": "boolean",
                            "description": "Optional override to kill even if the worker has unlanded [done] diffs",
                        },
                    },
                    ["name"],
                ),
                _make_schema(
                    "post_message",
                    "Post a message on the shared swarm board.",
                    {"content": {"type": "string", "description": "Message text with optional @mentions and #seq references"}},
                    ["content"],
                ),
                _make_schema(
                    "read_board",
                    "Read messages from the shared swarm board.",
                    {"since_seq": {"type": "integer", "description": "Return messages with seq > since_seq"}},
                ),
                _make_schema(
                    "swarm_wait",
                    "Event-driven wait: sleep until a worker posts [done]/[incomplete]/[error] (up to 600s; returns immediately if no workers are active).",
                    {
                        "require_done": {"type": "boolean", "description": "Wake only on [done]/[incomplete]/[error] messages (default true)"},
                        "timeout": {"type": "integer", "description": "Max seconds to wait (default 180, max 600)"},
                    },
                ),
            ] + ToolRegistry(
                self.workspace_root, self.approval_manager, approval_mode=self.approval_mode
            ).get_ollama_tools(
                names=["list_files", "read_file", "search_files", "search_code", "inspect_project", "git_status", "run_checks"]
            )

            coord_reg_kwargs: dict[str, Any] = {
                "workspace_root": self.workspace_root,
                "approval_manager": self.approval_manager,
                "approval_mode": self.approval_mode,
                "read_cache": shared_read_cache,
            }
            if "read_file_window_lines" in inspect.signature(ToolRegistry.__init__).parameters:
                coord_reg_kwargs["read_file_window_lines"] = self.settings.swarm_read_file_lines
            coord_registry = ToolRegistry(**coord_reg_kwargs)

            # Build initial workspace summary & persistent memory context for coordinator
            ctx_text = ""
            try:
                builder = CompactContextBuilder(self.workspace_root, self.settings.workspace_scan_cache_seconds)
                compact = await asyncio.to_thread(builder.build_context, goal, self.settings.agent_context_tokens)
                ctx_text = compact.context_text
            except Exception as exc:
                logger.debug("Swarm context build skipped: %s", exc)

            memory_snippet = ""
            try:
                memory_snippet = self.memory_service.get_compact_prompt_memory(str(self.workspace_root), goal)
            except Exception as exc:
                logger.debug("Swarm memory lookup skipped: %s", exc)

            coord_user_content = f"SWARM GOAL:\n{goal}\n\nWORKSPACE CONTEXT:\n{ctx_text or '(empty workspace)'}"
            if memory_snippet:
                coord_user_content = f"{coord_user_content}\n\nPERSISTENT MEMORY:\n{memory_snippet}"

            coord_messages: list[dict[str, Any]] = [
                {"role": "system", "content": COORDINATOR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": coord_user_content,
                },
            ]

            def _worker_progress_snapshot() -> list[dict[str, Any]]:
                return [
                    {
                        "name": m.name,
                        "status": m.status,
                        "steps": m.steps_completed,
                        "max_steps": m.max_steps,
                        "last_tool": m.last_tool,
                    }
                    for m in members.values()
                    if m.name != "coordinator"
                ]

            def _preserve_unlanded_done_workspaces() -> None:
                for m in members.values():
                    if m.name == "coordinator" or m.status == "killed":
                        continue
                    if (
                        m.last_done
                        and not m.last_incomplete
                        and m.workspace_mode in {"branch", "share"}
                        and m.name not in landed_workers
                    ):
                        try:
                            pending_changes = ws_mgr.diff_workspace(m.name)
                        except Exception:
                            pending_changes = []
                        if pending_changes:
                            preserved_workspaces.add(m.name)
                            m.status = "stopped"
                            _sync_member_db(m)
                            if not any(u.get("worker") == m.name for u in unlanded_preserved):
                                unlanded_preserved.append({
                                    "worker": m.name,
                                    "workspace": m.workspace_path,
                                    "files": [ch.relative_path for ch in pending_changes],
                                })

            async def _execute_coordinator_loop_body() -> str:
                nonlocal title, coord_budget, default_worker_steps, effective_num_predict
                final_answer = ""
                coord_prose_nudges = 0
                hit_step_limit = False
                budget_warning_sent = False
                landing_reserve_notice_sent = False
                coord_sigs_since_land: list[str] = []
                coord_consecutive_reads = 0
                workers_spawned = 0
                step = 0

                def _compute_landing_reserve(budget: int) -> int:
                    cfg_reserve = max(0, int(getattr(self.settings, "swarm_coord_landing_reserve_steps", 10)))
                    if budget >= 14:
                        return min(cfg_reserve, max(0, budget - 4))
                    if budget >= 8:
                        return min(cfg_reserve, 2, max(0, budget - 4))
                    return 0

                async def _land_worker(target_name: str, *, force: bool = False) -> tuple[bool, str, list[str]]:
                    target_m = members.get(target_name)
                    if not target_m:
                        return False, f"Worker '{target_name}' not found.", []

                    pending_changes = ws_mgr.diff_workspace(target_name)
                    if not force and (target_m.last_incomplete or not target_m.last_done):
                        overlapping = [
                            ch.relative_path
                            for ch in pending_changes
                            if ch.relative_path in landed_by_done_worker and landed_by_done_worker[ch.relative_path] != target_name
                        ]
                        if overlapping:
                            owners = sorted({landed_by_done_worker[p] for p in overlapping})
                            err_payload = {
                                "error": (
                                    f"Refused to land incomplete worker '{target_name}' over newer [done] work: "
                                    f"overlapping file(s) {overlapping} already landed by {', '.join(owners)}. "
                                    "Revive the worker to rebase/fix, or pass force=true to override."
                                ),
                                "blocked_by_guard": True,
                                "overlapping_files": overlapping,
                                "landed_by": {p: landed_by_done_worker[p] for p in overlapping},
                            }
                            return False, json.dumps(err_payload), []

                    land_res = await ws_mgr.land_workspace(
                        target_name,
                        self.approval_manager,
                        auto_approve=self.auto_approve,
                        approval_mode=self.approval_mode,
                        approval_notifier=notify_approval,
                        cancel_event=cancel_event,
                    )
                    if land_res.landed_files or (not land_res.errors and not land_res.rejected_files):
                        landed_workers.add(target_name)
                    for lf in land_res.landed_files:
                        if lf not in landed_files_all:
                            landed_files_all.append(lf)
                        if target_m.last_done and not target_m.last_incomplete:
                            landed_by_done_worker[lf] = target_name

                    if land_res.landed_files:
                        checks_since_land.clear()
                        for lf in land_res.landed_files:
                            coord_registry.invalidate_read_cache(lf)
                        coord_rc = getattr(self, "_coord_read_cache", None)
                        if isinstance(coord_rc, dict) and coord_rc is not shared_read_cache:
                            _invalidate_read_cache_dict(coord_rc, land_res.landed_files)
                        for m in members.values():
                            if m.name != "coordinator" and m.workspace_mode == "inherit":
                                _invalidate_read_cache_dict(m.read_cache, land_res.landed_files)
                                _invalidate_member_read_ranges(m, land_res.landed_files)
                                m.sigs_since_last_edit.clear()
                        coord_sigs_since_land.clear()
                    elif not land_res.errors:
                        coord_sigs_since_land.clear()
                        for m in members.values():
                            if m.name != "coordinator" and m.workspace_mode == "inherit":
                                _invalidate_member_read_ranges(m, None)
                                m.sigs_since_last_edit.clear()

                    await emit("swarm_land", {"swarm_id": sid, **land_res.to_dict()})
                    ok_flag = not bool(land_res.errors)
                    return ok_flag, json.dumps(land_res.to_dict()), land_res.landed_files

                while step < coord_budget:
                    step += 1
                    if cancel_event and cancel_event.is_set():
                        return "Swarm cancelled by user."
                    coord_member.steps_completed += 1

                    coord_messages[:] = compact_worker_messages(coord_messages, max_messages=28, keep_tail=14)
                    steps_remaining = coord_budget - step + 1
                    landing_reserve = _compute_landing_reserve(coord_budget)
                    in_landing_reserve = landing_reserve > 0 and steps_remaining <= landing_reserve
                    if in_landing_reserve and not landing_reserve_notice_sent:
                        landing_reserve_notice_sent = True
                        reserve_msg = (
                            f"[LANDING & VERIFICATION RESERVE ACTIVE] Entering final {steps_remaining} reserve step(s) "
                            f"(step {step}/{coord_budget}, reserve={landing_reserve}). "
                            "`swarm_add` is now blocked. Immediately land finished `[done]` workers (`swarm_land`), "
                            "run checks (`run_checks`), update `update_steps`, and deliver your final report."
                        )
                        if coord_messages and coord_messages[-1].get("role") == "user":
                            coord_messages[-1]["content"] = f"{coord_messages[-1].get('content', '')}\n\n{reserve_msg}"
                        else:
                            coord_messages.append({"role": "user", "content": reserve_msg})
                    if not budget_warning_sent and coord_budget >= 6 and steps_remaining <= 3:
                        budget_warning_sent = True
                        budget_warn_msg = (
                            f"[BUDGET WARNING] Only {steps_remaining} coordinator step(s) remaining (step {step}/{coord_budget}). "
                            "STOP spawning new workers or micro-debugging. Immediately land any `[done]` workers (`swarm_land`), "
                            "run final verification (`run_checks`), kill finished workers (`swarm_kill`), and call `update_steps` "
                            "with accurate statuses (`pending|in_progress|done|skipped|failed`) before delivering your final report."
                        )
                        if coord_messages and coord_messages[-1].get("role") == "user":
                            coord_messages[-1]["content"] = f"{coord_messages[-1].get('content', '')}\n\n{budget_warn_msg}"
                        else:
                            coord_messages.append({"role": "user", "content": budget_warn_msg})

                    await emit(
                        "activity",
                        {"phase": "SWARM", "message": f"Coordinator reasoning ({coord_member.model}, step {step})..."},
                    )

                    tool_calls: list[dict[str, Any]] = []
                    parts: list[str] = []
                    thinking_parts: list[str] = []
                    step_usage = TokenUsage()
                    coord_finish_reason: str | None = None

                    async for delta in self.llm.stream_events(
                        coord_messages,
                        tools=coordinator_tools,
                        model=coord_member.model,
                        provider=coord_member.provider,
                        cancel_event=cancel_event,
                        max_tokens=effective_num_predict,
                        usage_scope=f"swarm:{sid}:coordinator",
                    ):
                        if delta.thinking:
                            thinking_parts.append(delta.thinking)
                            await emit(
                                "thinking",
                                {"phase": "SWARM", "iteration": f"coord_{step}", "thought": "".join(thinking_parts)},
                                log_member="coordinator",
                            )
                        if delta.text:
                            parts.append(delta.text)
                            await emit("token", {"token": delta.text})
                        if delta.tool_calls:
                            tool_calls.extend(delta.tool_calls)
                        if delta.finish_reason:
                            coord_finish_reason = delta.finish_reason
                        if delta.usage:
                            step_usage.add(delta.usage)
                            coord_member.usage.add(delta.usage)
                            swarm_usage.add(delta.usage)

                    if thinking_parts:
                        await emit("thought", {"iteration": f"coord_{step}", "thought": "".join(thinking_parts)})
                    if step_usage.input_tokens or step_usage.output_tokens:
                        await _emit_member_state(coord_member)
                        await emit("usage", swarm_usage.to_dict())

                    coord_input_tokens = step_usage.input_tokens or estimate_messages_tokens(coord_messages)
                    coord_ctx_window = get_model_context_window(
                        coord_member.provider, coord_member.model, self.settings.context_window
                    )
                    coord_warn = build_context_warning(
                        coord_input_tokens,
                        coord_ctx_window,
                        model=coord_member.model,
                        source="swarm:coordinator",
                    )
                    if coord_warn:
                        if coord_warn["level"] != coord_member.last_context_warn_level:
                            coord_member.last_context_warn_level = coord_warn["level"]
                            await emit("context_warning", coord_warn, log_member="coordinator")
                    else:
                        coord_member.last_context_warn_level = None

                    text = "".join(parts)
                    if text:
                        final_answer = text

                    if not tool_calls:
                        active_workers = [
                            m.name
                            for m in members.values()
                            if m.name != "coordinator"
                            and m.status == "working"
                            and m.task is not None
                            and not m.task.done()
                        ]
                        unlanded_workers = [
                            m.name
                            for m in members.values()
                            if m.name != "coordinator"
                            and m.status == "waiting"
                            and m.workspace_mode in {"branch", "share"}
                            and m.name not in landed_workers
                            and ws_mgr.diff_workspace(m.name)
                        ]
                        unfinished_steps = [
                            str(s.get("title") or "")
                            for s in steps_state
                            if s.get("status") in {"pending", "in_progress"}
                        ]
                        if (
                            (active_workers or unlanded_workers or (unfinished_steps and coord_prose_nudges < 2))
                            and coord_prose_nudges < 3
                            and step < coord_budget
                        ):
                            coord_prose_nudges += 1
                            reasons: list[str] = []
                            if active_workers:
                                reasons.append(f"Workers still running: {', '.join(active_workers)} (call swarm_wait).")
                            if unlanded_workers:
                                reasons.append(f"Workers with unlanded diffs: {', '.join(unlanded_workers)} (call swarm_land).")
                            if unfinished_steps:
                                reasons.append(f"Steps not marked done: {', '.join(unfinished_steps[:4])}.")
                            coord_messages.append({"role": "assistant", "content": text})
                            coord_messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "Do not stop yet — " + " ".join(reasons) +
                                        " Finish remaining tool calls, verify, update_steps, and swarm_kill before your final summary."
                                    ),
                                }
                            )
                            continue
                        break

                    coord_prose_nudges = 0
                    coord_valid_calls: list[dict[str, Any]] = []
                    coord_observations: list[tuple[str, str, str]] = []
                    coord_deferred_errors: list[str] = []

                    for call in tool_calls:
                        call_id = str(call.get("id") or "") or f"call_coord_{step}_{len(coord_valid_calls)}"
                        fn = call.get("function") or {}
                        t_name = str(fn.get("name") or "")
                        coord_member.last_tool = t_name
                        t_args, parse_error = parse_tool_call_args(fn.get("arguments") or {}, t_name)

                        await emit("tool_call", {"iteration": f"coord_{step}", "tool": t_name, "arguments": t_args}, log_member="coordinator")
                        ok = True
                        obs = ""

                        if parse_error:
                            ok = False
                            obs = f"Invalid JSON tool arguments for '{t_name}': {parse_error}. Retry with valid compact JSON."
                            coord_deferred_errors.append(obs)

                        elif in_landing_reserve and t_name not in {"swarm_land", "run_checks", "update_steps"}:
                            ok = False
                            obs = (
                                f"LANDING RESERVE ACTIVE ({steps_remaining} step(s) remaining of {coord_budget}): "
                                f"`{t_name}` is blocked. Use `swarm_land`, `run_checks`, `update_steps` or report."
                            )

                        elif t_name == "swarm_title":
                            title = str(t_args.get("title") or title).strip() or title
                            self.store.update_swarm(sid, title=title)
                            await emit("swarm_title", {"swarm_id": sid, "title": title})
                            obs = f"Swarm title set to '{title}'."

                        elif t_name == "update_steps":
                            raw_steps = t_args.get("steps") or []
                            steps_state.clear()
                            for s in raw_steps[:12]:
                                if isinstance(s, dict):
                                    steps_state.append({
                                        "title": str(s.get("title", "")),
                                        "status": _normalize_step_status(s.get("status", "pending")),
                                    })
                            self.store.update_swarm(sid, steps=steps_state)
                            await emit("steps", {"swarm_id": sid, "steps": steps_state})
                            obs = f"Updated {len(steps_state)} steps."

                        elif t_name == "swarm_add":
                            raw_name = str(t_args.get("name") or "").strip()
                            brief = str(t_args.get("brief") or "").strip()
                            if not raw_name or not brief:
                                ok = False
                                obs = "swarm_add requires non-empty 'name' and 'brief' arguments."
                            else:
                                role = str(t_args.get("role") or "Worker")
                                model_ov = t_args.get("model")
                                ws_mode = str(t_args.get("workspace") or self.settings.swarm_default_workspace_mode or "branch")
                                raw_max_steps = t_args.get("max_steps")
                                explicit_steps = int(raw_max_steps) if raw_max_steps is not None else None
                                tasks = t_args.get("tasks")

                                spawned: list[_MemberRuntime] = []
                                if isinstance(tasks, list) and tasks:
                                    for idx, slice_target in enumerate(tasks, start=1):
                                        w_name = f"{_sanitize_worker_name(raw_name)[:18]}-{idx}"
                                        slice_brief = f"{brief}\n\nAssigned slice: {slice_target}"
                                        m = _spawn_worker(
                                            w_name,
                                            role,
                                            slice_brief,
                                            model_override=model_ov,
                                            workspace_mode=ws_mode,
                                            max_steps=explicit_steps,
                                        )
                                        spawned.append(m)
                                else:
                                    m = _spawn_worker(
                                        raw_name,
                                        role,
                                        brief,
                                        model_override=model_ov,
                                        workspace_mode=ws_mode,
                                        max_steps=explicit_steps,
                                    )
                                    spawned.append(m)

                                for m in spawned:
                                    await _emit_member_state(m)
                                    await self.board.post_message(sid, "coordinator", f"@{m.name} {m.brief}")
                                workers_spawned += len(spawned)
                                coord_consecutive_reads = 0
                                obs = json.dumps([
                                    {
                                        "name": m.name,
                                        "role": m.role,
                                        "model": f"{m.provider}:{m.model}",
                                        "workspace": m.workspace_mode,
                                        "max_steps": m.max_steps,
                                    }
                                    for m in spawned
                                ])

                        elif t_name == "swarm_limits":
                            coord_consecutive_reads = 0
                            target_name = str(t_args.get("name") or "").strip()
                            changes: dict[str, Any] = {}
                            if t_args.get("max_steps") is not None:
                                clamped_steps = max(8, min(80, int(t_args["max_steps"])))
                                if target_name:
                                    m = members.get(target_name)
                                    if not m or target_name == "coordinator":
                                        ok = False
                                        obs = f"Worker '{target_name}' not found."
                                    else:
                                        m.max_steps = clamped_steps
                                        changes["worker"] = target_name
                                        changes["max_steps"] = m.max_steps
                                else:
                                    default_worker_steps = clamped_steps
                                    changes["default_worker_steps"] = default_worker_steps
                            if ok and t_args.get("max_coordinator_steps") is not None:
                                coord_budget = max(8, min(160, int(t_args["max_coordinator_steps"])))
                                changes["max_coordinator_steps"] = coord_budget
                                if coord_budget - step + 1 > 3:
                                    budget_warning_sent = False
                                new_reserve = _compute_landing_reserve(coord_budget)
                                if new_reserve == 0 or (coord_budget - step + 1) > new_reserve:
                                    landing_reserve_notice_sent = False
                            if ok and t_args.get("output_tokens") is not None:
                                effective_num_predict = max(1024, min(8192, int(t_args["output_tokens"])))
                                changes["output_tokens"] = effective_num_predict
                            if ok and not changes:
                                ok = False
                                obs = "Specify at least one of: max_steps, max_coordinator_steps, output_tokens."
                            elif ok:
                                obs = json.dumps({"updated": changes})

                        elif t_name == "swarm_status":
                            obs = json.dumps([
                                {
                                    "name": m.name,
                                    "role": m.role,
                                    "model": f"{m.provider}:{m.model}",
                                    "status": m.status,
                                    "workspace_mode": m.workspace_mode,
                                    "steps": m.steps_completed,
                                    "max_steps": m.max_steps if m.name != "coordinator" else coord_budget,
                                    "last_tool": m.last_tool,
                                    "usage": m.usage.to_dict(),
                                }
                                for m in members.values()
                            ])

                        elif t_name == "swarm_model":
                            target_name = str(t_args.get("name") or "")
                            new_model = str(t_args.get("model") or "")
                            m = members.get(target_name)
                            if not m:
                                ok = False
                                obs = f"Member '{target_name}' not found."
                            else:
                                new_prov, new_mid = self.llm.resolve_target(model=new_model)
                                m.provider = new_prov
                                m.model = new_mid
                                await _emit_member_state(m)
                                obs = f"Switched {target_name} model to {new_prov}:{new_mid}."

                        elif t_name == "swarm_land":
                            target_name = str(t_args.get("name") or "")
                            force_land = bool(t_args.get("force", False))
                            ok, obs, _landed = await _land_worker(target_name, force=force_land)
                            coord_consecutive_reads = 0

                        elif t_name == "swarm_kill":
                            coord_consecutive_reads = 0
                            target_name = str(t_args.get("name") or "")
                            force_kill = bool(t_args.get("force", False))
                            m = members.get(target_name)
                            if not m or target_name == "coordinator":
                                ok = False
                                obs = f"Cannot kill '{target_name}'."
                            else:
                                pending_diffs = (
                                    ws_mgr.diff_workspace(target_name)
                                    if (
                                        not force_kill
                                        and m.last_done
                                        and not m.last_incomplete
                                        and m.workspace_mode in {"branch", "share"}
                                        and target_name not in landed_workers
                                    )
                                    else []
                                )
                                if pending_diffs:
                                    pending_files = [ch.relative_path for ch in pending_diffs]
                                    ok = False
                                    obs = (
                                        f"Refused to kill worker '{target_name}': it has unlanded [done] changes in isolated workspace "
                                        f"({', '.join(pending_files[:10])}). Call `swarm_land(name='{target_name}')` first to integrate its work, "
                                        "or pass `force=true` to discard its workspace."
                                    )
                                else:
                                    if m.task and not m.task.done():
                                        m.task.cancel()
                                    ws_mgr.cleanup_workspace(target_name)
                                    m.status = "killed"
                                    await _emit_member_state(m)
                                    obs = f"Killed worker '{target_name}' and cleaned up workspace."

                        elif t_name == "post_message":
                            coord_consecutive_reads = 0
                            msg = await self.board.post_message(sid, "coordinator", str(t_args.get("content") or ""))
                            obs = f"Posted #{msg.seq}."

                        elif t_name == "read_board":
                            since = int(t_args.get("since_seq") or 0)
                            rows = self.board.read_board(sid, since_seq=since)
                            if rows:
                                coord_member.last_seq_seen = max(coord_member.last_seq_seen, rows[-1].seq)
                            obs = json.dumps([r.to_dict() for r in rows])

                        elif t_name == "swarm_wait":
                            coord_consecutive_reads = 0
                            req_done = bool(t_args.get("require_done", True))
                            timeout_s = min(max(1.0, float(t_args.get("timeout") or 180)), 600.0)
                            unread_now = [
                                m
                                for m in self.board.read_board(sid, since_seq=coord_member.last_seq_seen)
                                if SwarmBoard._matches(
                                    m,
                                    for_recipient=None,
                                    require_done=req_done,
                                    ignore_sender="coordinator",
                                    wake_on_incomplete=req_done,
                                )
                            ]
                            if unread_now:
                                coord_member.last_seq_seen = max(coord_member.last_seq_seen, unread_now[-1].seq)
                                obs = json.dumps([m.to_dict() for m in unread_now])
                            else:
                                active_now = [
                                    m.name
                                    for m in members.values()
                                    if m.name != "coordinator"
                                    and m.status == "working"
                                    and m.task is not None
                                    and not m.task.done()
                                ]
                                if not active_now:
                                    obs = json.dumps({
                                        "messages": [],
                                        "active_workers": [],
                                        "workers": _worker_progress_snapshot(),
                                        "note": "No workers are currently active. Check read_board, revive incomplete workers, or land/kill finished workers.",
                                    })
                                else:
                                    coord_member.status = "waiting"
                                    await _emit_member_state(coord_member)
                                    await emit("activity", {"phase": "SWARM", "message": "Waiting for worker updates on board..."})
                                    msgs = await self.board.wait_for_messages(
                                        sid,
                                        since_seq=coord_member.last_seq_seen,
                                        ignore_sender="coordinator",
                                        require_done=req_done,
                                        wake_on_incomplete=req_done,
                                        timeout=timeout_s,
                                        cancel_event=cancel_event,
                                    )
                                    coord_member.status = "working"
                                    await _emit_member_state(coord_member)
                                    if msgs:
                                        coord_member.last_seq_seen = max(coord_member.last_seq_seen, msgs[-1].seq)
                                        obs = json.dumps([m.to_dict() for m in msgs])
                                    else:
                                        active_after = [
                                            m.name
                                            for m in members.values()
                                            if m.name != "coordinator"
                                            and m.status == "working"
                                            and m.task is not None
                                            and not m.task.done()
                                        ]
                                        obs = json.dumps({
                                            "timed_out": True,
                                            "waited_seconds": timeout_s,
                                            "active_workers": active_after,
                                            "workers": _worker_progress_snapshot(),
                                            "hint": "Workers are still running. Call swarm_wait again if steps are progressing, or adjust limits with swarm_limits.",
                                        })

                        else:
                            if t_name in READ_ONLY_WORKER_TOOLS:
                                coord_sig = f"{t_name}:{json.dumps(t_args, sort_keys=True)}"
                                read_cap = 12 if workers_spawned == 0 else 14
                                if coord_consecutive_reads >= read_cap:
                                    ok = False
                                    obs = (
                                        f"COORDINATOR READ CAP REACHED ({coord_consecutive_reads} consecutive reads). "
                                        "Stop inspecting files yourself and immediately call `swarm_add` (or `post_message` / `swarm_land`)."
                                    )
                                elif coord_sig in coord_sigs_since_land:
                                    ok = False
                                    obs = (
                                        f"ALREADY READ: '{t_name}' with identical arguments was already fetched earlier in this session. "
                                        "Use the output already in context and delegate work via `swarm_add`."
                                    )
                                else:
                                    res = await coord_registry.execute_tool(
                                        t_name,
                                        t_args,
                                        approval_notifier=notify_approval,
                                        cancel_event=cancel_event,
                                    )
                                    ok = res.success
                                    obs = res.output if res.success else (res.error or res.output)
                                    if ok:
                                        coord_sigs_since_land.append(coord_sig)
                                    coord_cap = max(
                                        self.settings.max_observation_chars * 2,
                                        12000 if t_name in HIGH_CAP_OBSERVATION_TOOLS else 6000,
                                    )
                                    obs = _truncate_observation(
                                        obs,
                                        t_name,
                                        t_args,
                                        coord_cap,
                                        context_label=" for coordinator context",
                                    )
                                coord_consecutive_reads += 1
                            else:
                                coord_consecutive_reads = 0
                                res = await coord_registry.execute_tool(
                                    t_name,
                                    t_args,
                                    approval_notifier=notify_approval,
                                    cancel_event=cancel_event,
                                )
                                ok = res.success
                                obs = res.output if res.success else (res.error or res.output)
                                if t_name in {"run_checks", "run_tests"}:
                                    chk_key = _check_result_key(t_name, t_args)
                                    if not ok:
                                        initially_failed_checks.setdefault(chk_key, obs[:200])
                                    checks_run_all.append(f"{t_name}({t_args.get('tool') or t_args.get('test_path') or '.'}): {'pass' if ok else 'fail'}")
                                    _reconcile_check_result(latest_checks, chk_key, ok)
                                    checks_since_land.add(chk_key)
                                coord_cap = max(
                                    self.settings.max_observation_chars * 2,
                                    12000 if t_name in HIGH_CAP_OBSERVATION_TOOLS else 6000,
                                )
                                obs = _truncate_observation(
                                    obs,
                                    t_name,
                                    t_args,
                                    coord_cap,
                                    context_label=" for coordinator context",
                                )

                        await emit(
                            "tool_result",
                            {"iteration": f"coord_{step}", "tool": t_name, "success": ok, "output": obs[:800]},
                            log_member="coordinator",
                        )
                        if not parse_error:
                            coord_valid_calls.append(call)
                            coord_observations.append((call_id, t_name, obs))

                    append_tool_turn_to_history(
                        coord_messages,
                        text=text,
                        thinking_parts=thinking_parts,
                        valid_calls=coord_valid_calls,
                        tool_observations=coord_observations,
                        deferred_errors=coord_deferred_errors,
                        finish_reason=coord_finish_reason,
                    )

                    nudge_threshold = 8 if workers_spawned == 0 else 10
                    if coord_consecutive_reads >= nudge_threshold:
                        coord_nudge = (
                            f"STOP reading files directly ({coord_consecutive_reads} consecutive read/search calls). "
                            "You are the Coordinator: immediately spawn scoped workers with `swarm_add` (or act on existing workers) instead of reading more files."
                        )
                        if coord_messages and coord_messages[-1].get("role") == "user":
                            coord_messages[-1]["content"] = f"{coord_messages[-1].get('content', '')}\n\n{coord_nudge}"
                        else:
                            coord_messages.append({"role": "user", "content": coord_nudge})

                    if step >= coord_budget:
                        hit_step_limit = True

                # Gracefully wait up to 60s for active workers before finalizing so they are not killed mid-step.
                running_tasks = [
                    m.task
                    for m in members.values()
                    if m.name != "coordinator" and m.task is not None and not m.task.done()
                ]
                if running_tasks and not (cancel_event and cancel_event.is_set()):
                    await emit("activity", {"phase": "SWARM", "message": "Waiting for active workers to wrap up..."})
                    await asyncio.wait(running_tasks, timeout=60.0)

                if not (cancel_event and cancel_event.is_set()):
                    # Post-Swarm Finalizer (runs on both hit_step_limit and normal prose exit):
                    # 1. Auto-land clean [done] workers or preserve conflicting/manual [done] workspaces; clean up others.
                    for m in members.values():
                        if m.name == "coordinator" or m.status in {"killed", "stopped"}:
                            continue
                        if m.last_done and not m.last_incomplete and m.workspace_mode in {"branch", "share"} and m.name not in landed_workers:
                            pending_changes = ws_mgr.diff_workspace(m.name)
                            if pending_changes:
                                can_auto_land = (
                                    self.approval_mode in {"auto", "turbo"}
                                    and not any(ch.conflict for ch in pending_changes)
                                    and all(
                                        not should_require_approval(
                                            self.approval_mode,
                                            ch.operation,
                                            tool_name="swarm_land",
                                            relative_path=ch.relative_path,
                                            isolated_workspace=False,
                                            is_conflict=ch.conflict,
                                        )
                                        for ch in pending_changes
                                    )
                                )
                                if can_auto_land:
                                    land_ok, _land_obs, _landed = await _land_worker(m.name)
                                    if land_ok and m.name in landed_workers:
                                        ws_mgr.cleanup_workspace(m.name)
                                        m.status = "killed"
                                        await _emit_member_state(m)
                                        continue
                                preserved_workspaces.add(m.name)
                                m.status = "stopped"
                                await _emit_member_state(m)
                                if not any(u.get("worker") == m.name for u in unlanded_preserved):
                                    unlanded_preserved.append({
                                        "worker": m.name,
                                        "workspace": m.workspace_path,
                                        "files": [ch.relative_path for ch in pending_changes],
                                    })
                                continue
                        ws_mgr.cleanup_workspace(m.name)
                        m.status = "killed"
                        await _emit_member_state(m)

                    # 2. Run file-type-targeted post-land checks in auto/turbo when landed files are unverified.
                    checks_needed = (
                        self.approval_mode in {"auto", "turbo"}
                        and bool(landed_files_all)
                    )
                    finalizer_checks: list[str] = []
                    if checks_needed:
                        targets_info = _detect_workspace_check_targets(self.workspace_root, landed_files_all)
                        planned_checks: list[tuple[str, str]] = []
                        for py_target in (targets_info["py_landed"] or [])[:3]:
                            planned_checks.append(("py_compile", py_target))
                            planned_checks.append(("ruff", py_target))
                        if targets_info["has_tests"]:
                            for t_target in targets_info["test_targets"]:
                                planned_checks.append(("pytest", t_target))
                        for project in targets_info["tsc_targets"]:
                            planned_checks.append(("tsc", project))

                        for chk_tool, chk_target in planned_checks:
                            chk_args = {"tool": chk_tool, "target": chk_target}
                            if any(
                                tool == chk_tool and (
                                    target == chk_target if tool == "tsc" else _is_target_covered_by(chk_target, target)
                                )
                                for tool, target in checks_since_land
                            ):
                                continue
                            chk_res = await coord_registry.execute_tool(
                                "run_checks",
                                chk_args,
                                cancel_event=cancel_event,
                            )
                            chk_ok = chk_res.success
                            chk_obs = chk_res.output if chk_ok else (chk_res.error or chk_res.output)
                            chk_key = _check_result_key("run_checks", chk_args)
                            if not chk_ok:
                                initially_failed_checks.setdefault(chk_key, chk_obs[:200])
                            _reconcile_check_result(latest_checks, chk_key, chk_ok)
                            label = f"run_checks({chk_tool}:{chk_target}): {'pass' if chk_ok else 'fail'}"
                            checks_run_all.append(label)
                            finalizer_checks.append(label)
                            checks_since_land.add(chk_key)
                            await emit(
                                "tool_result",
                                {
                                    "iteration": "finalizer",
                                    "tool": "run_checks",
                                    "success": chk_ok,
                                    "output": chk_obs[:800],
                                },
                                log_member="coordinator",
                            )

                    # 3. Reconcile steps_state accurately from landed/preserved/check outcomes.
                    if steps_state and any(s.get("status") in {"pending", "in_progress"} for s in steps_state):
                        any_check_failed = any(not passed for passed in latest_checks.values())
                        if not any_check_failed and not unlanded_preserved:
                            for s in steps_state:
                                if s.get("status") in {"pending", "in_progress"}:
                                    s["status"] = "done"
                        else:
                            unlanded_names = {u["worker"] for u in unlanded_preserved}
                            has_land_step = any(
                                any(k in str(st.get("title") or "").lower() for k in ("land", "integrat", "merge", "apply"))
                                for st in steps_state
                            )
                            saw_failure = False
                            for s in steps_state:
                                cur_status = s.get("status")
                                if cur_status not in {"pending", "in_progress"}:
                                    if cur_status == "failed":
                                        saw_failure = True
                                    continue
                                title_lower = str(s.get("title") or "").lower()
                                is_verify = any(
                                    k in title_lower
                                    for k in ("verif", "test", "pytest", "ruff", "lint", "check", "tsc", "compile", "typecheck")
                                )
                                is_land = any(k in title_lower for k in ("land", "integrat", "merge", "apply"))
                                is_cleanup = any(k in title_lower for k in ("clean", "kill", "report", "summar", "final"))
                                matched_workers = [
                                    m
                                    for m in members.values()
                                    if m.name != "coordinator"
                                    and re.search(rf"\b{re.escape(m.name.lower())}\b", title_lower)
                                ]

                                if cur_status == "pending" and saw_failure:
                                    new_status = "skipped"
                                elif is_verify:
                                    if any_check_failed:
                                        new_status = "failed"
                                    elif latest_checks:
                                        new_status = "done"
                                    else:
                                        new_status = "skipped"
                                elif is_land:
                                    if unlanded_preserved:
                                        new_status = "failed"
                                    elif landed_workers:
                                        new_status = "done"
                                    else:
                                        new_status = "skipped"
                                elif is_cleanup:
                                    new_status = "skipped"
                                elif matched_workers:
                                    if any(m.name in unlanded_names or m.last_incomplete for m in matched_workers):
                                        new_status = "failed"
                                    elif all(
                                        m.name in landed_workers or (m.last_done and not m.last_incomplete)
                                        for m in matched_workers
                                    ):
                                        new_status = "done"
                                    else:
                                        new_status = "skipped" if cur_status == "pending" else "failed"
                                else:
                                    has_done_or_landed = bool(landed_workers) or any(
                                        m.name != "coordinator" and m.last_done and not m.last_incomplete
                                        for m in members.values()
                                    )
                                    if cur_status == "in_progress":
                                        if landed_workers:
                                            new_status = "done"
                                        elif (
                                            has_done_or_landed
                                            and has_land_step
                                            and not any(m.name != "coordinator" and m.last_incomplete for m in members.values())
                                        ):
                                            new_status = "done"
                                        elif has_done_or_landed and not unlanded_names:
                                            new_status = "done"
                                        else:
                                            new_status = "failed"
                                    else:
                                        new_status = "skipped"

                                s["status"] = _normalize_step_status(new_status)
                                if s["status"] == "failed":
                                    saw_failure = True
                        self.store.update_swarm(sid, steps=steps_state)
                        await emit("steps", {"swarm_id": sid, "steps": steps_state})

                    # 4. Record persistent episodic/project memory lessons from swarm outcomes.
                    try:
                        for (chk_tool, chk_target), passed in latest_checks.items():
                            if passed:
                                self.memory_service.record_episode(
                                    workspace_root=str(self.workspace_root),
                                    kind="verified_command",
                                    title=f"run_checks:{chk_tool} {chk_target}",
                                    detail=f"Verified passing via {chk_tool} on {chk_target}.",
                                    tags=[chk_tool, "passed", "swarm"],
                                    file_paths=[chk_target] if chk_target not in {".", ""} else [],
                                    source_swarm_id=sid,
                                    confidence=1.0,
                                )
                                if (chk_tool, chk_target) in initially_failed_checks:
                                    prior_err = initially_failed_checks[(chk_tool, chk_target)]
                                    self.memory_service.record_episode(
                                        workspace_root=str(self.workspace_root),
                                        kind="error_fix",
                                        title=f"Resolved {chk_tool} failure on {chk_target}",
                                        detail=f"Failure ({prior_err[:140]}) resolved during swarm.",
                                        tags=[chk_tool, "fixed", "swarm"],
                                        file_paths=landed_files_all[:10],
                                        source_swarm_id=sid,
                                        confidence=1.0,
                                    )
                        for rel_p, line_cnt in list(file_hotspots.items())[:8]:
                            self.memory_service.record_episode(
                                workspace_root=str(self.workspace_root),
                                kind="file_hotspot",
                                title=rel_p,
                                detail=f"Large module ({line_cnt} lines); use read_file_outline, read_symbol, or line ranges.",
                                tags=["hotspot", "large_file"],
                                file_paths=[rel_p],
                                source_swarm_id=sid,
                                confidence=1.0,
                            )
                        if landed_files_all or checks_run_all or unlanded_preserved:
                            summary_detail = (
                                f"Landed {len(landed_files_all)} file(s): {', '.join(landed_files_all[:8]) or 'none'}; "
                                f"Checks: {', '.join(checks_run_all[:6]) or 'none'}"
                            )
                            self.memory_service.record_episode(
                                workspace_root=str(self.workspace_root),
                                kind="swarm_outcome",
                                title=title or goal[:120],
                                detail=summary_detail,
                                tags=["swarm", "completed"],
                                file_paths=landed_files_all[:10],
                                source_swarm_id=sid,
                                confidence=1.0,
                            )
                            self.memory_service.record_completed_task(
                                str(self.workspace_root),
                                f"{title}: {summary_detail}"[:300],
                            )
                    except Exception as exc:
                        logger.debug("Swarm memory recording skipped: %s", exc)

                    await emit(
                        "swarm_worker_log",
                        {
                            "swarm_id": sid,
                            "member": "coordinator",
                            "event_type": "finalizer",
                            "step": step,
                            "hit_step_limit": hit_step_limit,
                            "landed_files": landed_files_all,
                            "unlanded_preserved": [u["worker"] for u in unlanded_preserved],
                            "auto_checks": finalizer_checks,
                        },
                        log_member="coordinator",
                    )

                    # 5. Run tool-free synthesis if coordinator hit step limit or has no final answer.
                    if hit_step_limit or not final_answer.strip():
                        preserved_note = (
                            "\n- Unlanded [done] workspaces preserved: "
                            + "; ".join(f"{u['worker']} ({u['workspace']}): {', '.join(u['files'])}" for u in unlanded_preserved)
                            if unlanded_preserved
                            else ""
                        )
                        synth_prompt = (
                            "All active tool steps and worker wrap-up are complete. Do NOT call any tools.\n"
                            "Write the concise final completion report with two clear markdown sections:\n"
                            "## What Was Built\n"
                            f"- Verified landed files: {', '.join(landed_files_all) or '(see workspace)'}\n"
                            f"- Verified checks: {', '.join(checks_run_all) or '(none recorded)'}"
                            f"{preserved_note}\n"
                            "## How to Run This Project\n"
                            "- Provide exact setup/install, launch command, local URL, and test command."
                        )
                        if coord_messages and coord_messages[-1].get("role") == "user":
                            coord_messages[-1]["content"] = f"{coord_messages[-1].get('content', '')}\n\n{synth_prompt}"
                        else:
                            coord_messages.append({"role": "user", "content": synth_prompt})
                        synth_parts: list[str] = []
                        try:
                            async for delta in self.llm.stream_events(
                                coord_messages,
                                tools=None,
                                model=coord_member.model,
                                provider=coord_member.provider,
                                cancel_event=cancel_event,
                                max_tokens=self.settings.num_predict_agent,
                                usage_scope=f"swarm:{sid}:coordinator",
                            ):
                                if delta.text:
                                    synth_parts.append(delta.text)
                                if delta.usage:
                                    coord_member.usage.add(delta.usage)
                                    swarm_usage.add(delta.usage)
                        except Exception as exc:
                            logger.debug("Swarm final synthesis fallback: %s", exc)
                        synth_text = "".join(synth_parts).strip()
                        if synth_text:
                            final_answer = synth_text
                            await emit("usage", swarm_usage.to_dict())
                        elif not final_answer:
                            final_answer = (
                                f"## What Was Built\nLanded files: {', '.join(landed_files_all) or 'workspace updated'}.\n"
                                f"Checks: {', '.join(checks_run_all) or 'completed'}.\n\n"
                                "## How to Run This Project\nSee `README.md` for install, run, and `pytest` commands."
                            )

                return final_answer

            async def _execute_coordinator_loop() -> str:
                loop_exception = False
                try:
                    return await _execute_coordinator_loop_body()
                except Exception:
                    loop_exception = True
                    raise
                finally:
                    if loop_exception:
                        _preserve_unlanded_done_workspaces()

            coord_task = asyncio.create_task(_execute_coordinator_loop())
            try:
                idle_ticks = 0
                while not coord_task.done():
                    try:
                        ev = await asyncio.wait_for(event_queue.get(), timeout=0.15)
                        idle_ticks = 0
                        yield ev
                    except TimeoutError:
                        idle_ticks += 1
                        # Keep HTTP/fetch SSE streams alive across long swarm_wait pauses (avoid Node/undici 300s bodyTimeout)
                        if idle_ticks >= 100:
                            idle_ticks = 0
                            yield _sse("ping", {"swarm_id": sid})
                        continue
                while not event_queue.empty():
                    yield await event_queue.get()

                final_text = await coord_task

                # Ensure all worker tasks finish or are cancelled cleanly, and notify UI of final states
                for m in members.values():
                    if m.task and not m.task.done():
                        m.task.cancel()
                        try:
                            await m.task
                        except asyncio.CancelledError:
                            pass
                    if m.name != "coordinator" and m.status not in {"killed", "stopped"}:
                        m.status = "waiting"
                        await _emit_member_state(m)

                coord_member.status = "waiting" if not (cancel_event and cancel_event.is_set()) else "stopped"
                await _emit_member_state(coord_member)

                final_status = "cancelled" if (cancel_event and cancel_event.is_set()) else "completed"
                self.store.update_swarm(sid, status=final_status)
                await emit("swarm_status", {"swarm_id": sid, "status": final_status})
                while not event_queue.empty():
                    yield await event_queue.get()

                self.session_manager.add_message(session_id, "assistant", final_text or "Swarm execution completed.")
                remaining_issues = "None"
                if final_status != "completed":
                    remaining_issues = final_status
                elif unlanded_preserved:
                    remaining_issues = "Preserved unlanded [done] workspaces: " + "; ".join(
                        f"{u['worker']} ({u['workspace']}): {', '.join(u['files'])}" for u in unlanded_preserved
                    )
                yield _sse(
                    "report",
                    {
                        "summary": (final_text or "Swarm completed.")[:4000],
                        "files_created": landed_files_all,
                        "files_modified": [],
                        "commands_executed": [],
                        "tests_performed": checks_run_all,
                        "test_results": f"Swarm {sid} ({len(members) - 1} workers) {final_status}",
                        "remaining_issues": remaining_issues,
                        "suggested_next_steps": [],
                    },
                )
                yield _sse("done", {"status": final_status, "swarm_id": sid, "usage": swarm_usage.to_dict()})

            except Exception as exc:
                logger.exception("Swarm execution failed: %s", exc)
                _preserve_unlanded_done_workspaces()
                self.store.update_swarm(sid, status="failed")
                yield _sse("swarm_status", {"swarm_id": sid, "status": "failed"})
                yield _sse("error", {"error": str(exc), "swarm_id": sid})
                yield _sse("done", {"status": "failed", "swarm_id": sid})
        finally:
            for m in members.values():
                if m.task and not m.task.done():
                    m.task.cancel()
            if ws_mgr is not None:
                if preserved_workspaces:
                    for name in list(ws_mgr._handles.keys()):
                        if name not in preserved_workspaces:
                            ws_mgr.cleanup_workspace(name)
                else:
                    ws_mgr.cleanup_all()
            self.board.remove_listeners(sid)
            swarm_concurrency.unregister_swarm(sid)
