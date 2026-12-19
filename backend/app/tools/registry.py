"""Extensible agent tool registry implementing all 18 core file, dev, and git tools."""
import asyncio
import importlib.util
import inspect
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.context.file_reader import FileAccessError, SafeFileReader, SecurityPathViolationError
from app.context.outline import extract_file_outline, format_outline, resolve_symbol_range
from app.context.scanner import (
    DEFAULT_IGNORE_DIRS,
    DEFAULT_IGNORE_EXTENSIONS,
    WorkspaceScanner,
    is_ignored_rel_path,
    is_link_or_junction,
)
from app.context.search import CodeSearchEngine
from app.execution.command_runner import CommandRunner
from app.schemas.approval import ApprovalRequest, OperationType
from app.security.approval_manager import ApprovalManager, get_approval_manager
from app.security.approval_policy import ApprovalMode, resolve_approval_mode, should_require_approval
from app.security.path_guard import PathSecurityError, resolve_safe_workspace_path
from app.tools.error_inspector import inspect_error_trace
from app.tools.file_ops import FileTools

logger = logging.getLogger(__name__)

CACHED_READ_TOOLS = frozenset({
    "read_file",
    "read_file_outline",
    "read_symbol",
    "read_files",
    "list_files",
    "search_files",
    "search_code",
    "inspect_project",
    "detect_dependencies",
})
MAX_BATCH_READ_FILES = 8
MAX_BATCH_READ_CHARS = 14_000
CACHE_INVALIDATING_TOOLS = frozenset({
    "create_file",
    "write_file",
    "append_file",
    "edit_file",
    "delete_file",
    "run_python_file",
    "run_tests",
    "run_checks",
    "install_dependencies",
})
PATH_SCOPED_INVALIDATING_TOOLS = frozenset({
    "create_file",
    "write_file",
    "append_file",
    "edit_file",
    "delete_file",
})


class ToolResult(BaseModel):
    """Standardized output returned by every registered agent tool."""
    success: bool
    tool_name: str
    output: str
    approval_required: bool = False
    approval_request: ApprovalRequest | None = None
    error: str | None = None


@dataclass
class ToolDefinition:
    """Metadata and execution handler for a single agent tool."""
    name: str
    description: str
    parameters: dict[str, str]
    required: list[str]
    requires_approval: bool
    handler: Callable[[dict[str, Any]], Awaitable[ToolResult]]
    parameter_schemas: dict[str, dict[str, Any]] | None = None


class ToolRegistry:
    """
    Central registry managing all 18 local agent tools with validation,
    sandboxing, and permission policy enforcement.
    """

    def __init__(
        self,
        workspace_root: Path,
        approval_manager: ApprovalManager | None = None,
        auto_approve: bool = False,
        approval_mode: ApprovalMode | None = None,
        *,
        isolated_workspace: bool = False,
        read_cache: dict[str, str] | None = None,
        main_workspace_root: Path | None = None,
        read_file_window_lines: int = 250,
    ):
        self.workspace_root = workspace_root.resolve()
        self.approval_manager = approval_manager or get_approval_manager()
        self.approval_mode = resolve_approval_mode(approval_mode, auto_approve=auto_approve, fallback_mode="manual")
        self.auto_approve = self.approval_mode == "turbo"
        self.isolated_workspace = isolated_workspace
        self.read_cache: dict[str, str] = read_cache if read_cache is not None else {}
        self.read_file_window_lines = max(1, int(read_file_window_lines))
        self._main_workspace_root: Path | None = (
            main_workspace_root.resolve()
            if main_workspace_root is not None
            else (self._infer_main_workspace_root() if isolated_workspace else None)
        )

        self.scanner = WorkspaceScanner(self.workspace_root)
        self.search_engine = CodeSearchEngine(self.workspace_root)
        self.file_reader = SafeFileReader(self.workspace_root)
        self.file_tools = FileTools(self.workspace_root, self.approval_manager)
        cmd_runner_sig = inspect.signature(CommandRunner.__init__)
        if "main_workspace_root" in cmd_runner_sig.parameters:
            self.command_runner = CommandRunner(
                self.workspace_root,
                self.approval_manager,
                main_workspace_root=self._main_workspace_root,
            )
        else:
            self.command_runner = CommandRunner(self.workspace_root, self.approval_manager)

        self._tools: dict[str, ToolDefinition] = {}
        self._register_all_tools()

    def _infer_main_workspace_root(self) -> Path | None:
        """Infer main workspace root when running inside .localforge/swarms/<id>/<worker>."""
        parts = self.workspace_root.parts
        if (
            len(parts) >= 5
            and self.workspace_root.parent.parent.name == "swarms"
            and self.workspace_root.parent.parent.parent.name == ".localforge"
        ):
            return self.workspace_root.parents[3]
        return None

    def _requires_approval(
        self,
        operation: OperationType,
        *,
        tool_name: str = "",
        relative_path: str | None = None,
        command: str | None = None,
    ) -> bool:
        return should_require_approval(
            self.approval_mode,
            operation,
            tool_name=tool_name,
            relative_path=relative_path,
            command=command,
            isolated_workspace=self.isolated_workspace,
        )

    def _register_all_tools(self):
        # --- FILE OPERATIONS (1 - 8) ---
        self.register(ToolDefinition(
            name="list_files",
            description="List files in workspace or subdirectory.",
            parameters={"directory": "Relative directory path (default '.')", "max_files": "Max entries (default 60)"},
            required=[],
            requires_approval=False,
            handler=self._tool_list_files,
        ))
        self.register(ToolDefinition(
            name="search_files",
            description="Search for files matching a filename pattern or substring.",
            parameters={"pattern": "Filename or glob pattern (e.g. '*.py' or 'main')"},
            required=["pattern"],
            requires_approval=False,
            handler=self._tool_search_files,
        ))
        self.register(ToolDefinition(
            name="search_code",
            description="Search code contents for text, regex, or symbol definitions.",
            parameters={"query": "Search term or symbol name", "search_type": "'text' or 'symbol'"},
            required=["query"],
            requires_approval=False,
            handler=self._tool_search_code,
        ))
        self.register(ToolDefinition(
            name="read_file",
            description="Read contents or specific line ranges of a workspace file.",
            parameters={"path": "Relative file path", "start_line": "1-based start line", "end_line": "1-based end line"},
            required=["path"],
            requires_approval=False,
            handler=self._tool_read_file,
        ))
        self.register(ToolDefinition(
            name="read_file_outline",
            description="Extract a compact AST/regex symbol outline (classes, functions, methods, constants with line numbers) without reading full file text.",
            parameters={"path": "Relative file path"},
            required=["path"],
            requires_approval=False,
            handler=self._tool_read_file_outline,
        ))
        self.register(ToolDefinition(
            name="read_symbol",
            description="Read the exact line range of a named class, function, method (Class.method), or constant.",
            parameters={
                "path": "Relative file path",
                "symbol": "Symbol name (e.g. 'my_func' or 'MyClass.method')",
                "context_lines": "Extra surrounding lines before/after symbol (default 2)",
            },
            required=["path", "symbol"],
            requires_approval=False,
            handler=self._tool_read_symbol,
        ))
        self.register(ToolDefinition(
            name="read_files",
            description="Batch-read up to 8 workspace files (or {path, start_line, end_line} ranges) in a single call.",
            parameters={
                "paths": "List of relative file paths (max 8) or objects {path, start_line, end_line}",
            },
            required=["paths"],
            requires_approval=False,
            handler=self._tool_read_files,
            parameter_schemas={
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of up to 8 relative file paths",
                }
            },
        ))
        self.register(ToolDefinition(
            name="create_file",
            description="Create a new file (fails if file already exists; requires approval).",
            parameters={"path": "Relative file path", "content": "Full text content", "description": "Reason"},
            required=["path", "content"],
            requires_approval=True,
            handler=self._tool_create_file,
        ))
        self.register(ToolDefinition(
            name="write_file",
            description="Write or overwrite an entire file (requires approval).",
            parameters={"path": "Relative file path", "content": "Full text content", "description": "Reason"},
            required=["path", "content"],
            requires_approval=True,
            handler=self._tool_write_file,
        ))
        self.register(ToolDefinition(
            name="append_file",
            description="Append text to the end of a file (creates if missing; use for writing >2 KB files in chunks after create_file).",
            parameters={"path": "Relative file path", "content": "Text chunk to append", "description": "Reason"},
            required=["path", "content"],
            requires_approval=True,
            handler=self._tool_append_file,
        ))
        self.register(ToolDefinition(
            name="edit_file",
            description="Replace an exact target code snippet in an existing file (requires approval).",
            parameters={"path": "Relative file path", "target": "Exact text to replace", "replacement": "New text"},
            required=["path", "target", "replacement"],
            requires_approval=True,
            handler=self._tool_edit_file,
        ))
        self.register(ToolDefinition(
            name="delete_file",
            description="Delete a file in the workspace (requires approval).",
            parameters={"path": "Relative file path", "description": "Reason for deletion"},
            required=["path"],
            requires_approval=True,
            handler=self._tool_delete_file,
        ))

        # --- DEVELOPMENT OPERATIONS (9 - 15) ---
        self.register(ToolDefinition(
            name="run_python_file",
            description="Execute a Python script inside the workspace (requires approval).",
            parameters={"path": "Relative path to .py file", "args": "Optional CLI arguments"},
            required=["path"],
            requires_approval=True,
            handler=self._tool_run_python_file,
        ))
        self.register(ToolDefinition(
            name="run_tests",
            description="Run automated test suite using pytest or npm test (requires approval).",
            parameters={"test_path": "Test folder or file (default 'tests')", "framework": "'pytest' or 'npm'"},
            required=[],
            requires_approval=True,
            handler=self._tool_run_tests,
        ))
        self.register(ToolDefinition(
            name="run_checks",
            description="Run code quality/syntax checks inside workspace: 'ruff', 'pytest', 'tsc', or 'py_compile' (requires approval).",
            parameters={"tool": "'ruff', 'pytest', 'tsc', or 'py_compile'", "target": "Relative file or directory path (default '.')"},
            required=["tool"],
            requires_approval=True,
            handler=self._tool_run_checks,
        ))
        self.register(ToolDefinition(
            name="inspect_project",
            description="Scan repository to inspect structure, languages, frameworks, and entry points.",
            parameters={},
            required=[],
            requires_approval=False,
            handler=self._tool_inspect_project,
        ))
        self.register(ToolDefinition(
            name="detect_dependencies",
            description="Inspect project manifests (requirements.txt, package.json) for dependencies.",
            parameters={},
            required=[],
            requires_approval=False,
            handler=self._tool_detect_dependencies,
        ))
        self.register(ToolDefinition(
            name="install_dependencies",
            description="Install packages via pip or npm (requires explicit approval).",
            parameters={"packages": "List of package names or space-separated string", "manager": "'pip' or 'npm'"},
            required=["packages"],
            requires_approval=True,
            handler=self._tool_install_dependencies,
        ))
        self.register(ToolDefinition(
            name="inspect_error",
            description="Analyze traceback/error output and extract surrounding failing source code.",
            parameters={"error_output": "Full error traceback or test failure text"},
            required=["error_output"],
            requires_approval=False,
            handler=self._tool_inspect_error,
        ))
        self.register(ToolDefinition(
            name="get_terminal_output",
            description="Retrieve stdout/stderr from the latest terminal command execution.",
            parameters={"execution_id": "Optional execution ID"},
            required=[],
            requires_approval=False,
            handler=self._tool_get_terminal_output,
        ))

        # --- GIT OPERATIONS (16 - 18) ---
        self.register(ToolDefinition(
            name="git_status",
            description="Check current git repository working tree status.",
            parameters={},
            required=[],
            requires_approval=False,
            handler=self._tool_git_status,
        ))
        self.register(ToolDefinition(
            name="git_diff",
            description="Inspect git diff of modified workspace files.",
            parameters={"path": "Optional specific file path"},
            required=[],
            requires_approval=False,
            handler=self._tool_git_diff,
        ))
        self.register(ToolDefinition(
            name="git_log",
            description="View recent git commit history.",
            parameters={"limit": "Number of recent commits (default 10)"},
            required=[],
            requires_approval=False,
            handler=self._tool_git_log,
        ))

    def register(self, tool: ToolDefinition):
        self._tools[tool.name] = tool

    def list_tools(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    def get_compact_prompt_catalog(self) -> str:
        """Render a compact, token-efficient tool guide optimized for 4B-7B models."""
        lines = []
        for t in self._tools.values():
            params = ", ".join(f"{k}{' (req)' if k in t.required else ''}: {v}" for k, v in t.parameters.items())
            lines.append(f"- {t.name}({params}): {t.description}")
        return "\n".join(lines)

    # Arguments that are numeric rather than text.
    INTEGER_ARGS = {"max_files", "start_line", "end_line", "limit", "context_lines"}

    def get_ollama_tools(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        """
        Render registered tools as Ollama function-calling schemas.

        Ollama (and the model template) handle when to call them; no keyword
        routing is involved.
        """
        schemas: list[dict[str, Any]] = []
        for name, tool in self._tools.items():
            if names is not None and name not in names:
                continue

            properties: dict[str, Any] = {}
            for param, description in tool.parameters.items():
                if tool.parameter_schemas and param in tool.parameter_schemas:
                    prop = dict(tool.parameter_schemas[param])
                    prop.setdefault("description", description)
                else:
                    prop = {
                        "type": "integer" if param in self.INTEGER_ARGS else "string",
                        "description": description,
                    }
                properties[param] = prop
            parameters: dict[str, Any] = {"type": "object", "properties": properties}
            if tool.required:
                parameters["required"] = list(tool.required)

            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": tool.description,
                        "parameters": parameters,
                    },
                }
            )
        return schemas

    async def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        approval_notifier: Callable[[ApprovalRequest], Awaitable[None]] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> ToolResult:
        """
        Validate arguments, enforce sandbox and approval gates, and execute the tool.
        """
        tool = self._tools.get(tool_name)
        if not tool:
            available = ", ".join(self._tools.keys())
            return ToolResult(
                success=False,
                tool_name=tool_name,
                output="",
                error=f"Unknown tool '{tool_name}'. Available tools: {available}",
            )

        # Normalize common argument aliases emitted by smaller LLMs
        args = self._normalize_arguments(tool_name, arguments or {})

        # Recovery: If LLM calls edit_file with full 'content' instead of target/replacement, route to write_file
        if tool_name == "edit_file" and "content" in args and ("target" not in args or "replacement" not in args):
            tool_name = "write_file"
            tool = self._tools["write_file"]

        if "_json_parse_error" in args:
            return ToolResult(
                success=False,
                tool_name=tool_name,
                output="",
                error=str(args["_json_parse_error"]),
            )

        # Validate required arguments
        missing = [req for req in tool.required if req not in args or args[req] is None]
        if missing:
            return ToolResult(
                success=False,
                tool_name=tool_name,
                output="",
                error=f"Missing required argument(s) for '{tool_name}': {', '.join(missing)}. Expected parameters: {tool.parameters}",
            )

        # Recovery: If LLM calls create_file on an existing regular file, route to write_file
        if tool_name == "create_file" and args.get("content") is not None and args.get("path"):
            try:
                target = resolve_safe_workspace_path(self.workspace_root, str(args["path"]))
            except (PathSecurityError, SecurityPathViolationError) as sec_err:
                return ToolResult(
                    success=False,
                    tool_name=tool_name,
                    output="",
                    error=str(sec_err),
                )
            if target.is_file():
                tool_name = "write_file"
                tool = self._tools["write_file"]

        cache_key = self._build_read_cache_key(tool_name, args)
        if cache_key is not None and cache_key in self.read_cache:
            return ToolResult(
                success=True,
                tool_name=tool_name,
                output=f"[cached]\n{self.read_cache[cache_key]}",
            )

        try:
            result = await tool.handler(args)

            # If approval is required and we are not auto-approving, wait for human resolution!
            if result.approval_required and result.approval_request is not None:
                if approval_notifier:
                    await approval_notifier(result.approval_request)

                decision = await self.approval_manager.wait_for_decision(
                    result.approval_request.id,
                    timeout=300.0,
                    cancel_event=cancel_event,
                )
                if decision.success and tool_name in CACHE_INVALIDATING_TOOLS:
                    mutated_path = str(args.get("path") or "") if tool_name in PATH_SCOPED_INVALIDATING_TOOLS else None
                    self.invalidate_read_cache(mutated_path)
                return ToolResult(
                    success=decision.success,
                    tool_name=tool_name,
                    output=decision.message,
                    approval_required=False,
                    approval_request=decision.approval_request,
                    error=None if decision.success else decision.message,
                )

            if tool_name in CACHE_INVALIDATING_TOOLS:
                if tool_name not in PATH_SCOPED_INVALIDATING_TOOLS or result.success:
                    mutated_path = str(args.get("path") or "") if tool_name in PATH_SCOPED_INVALIDATING_TOOLS else None
                    self.invalidate_read_cache(mutated_path)
            elif cache_key is not None and result.success:
                self.read_cache[cache_key] = result.output
                if tool_name == "read_file" and not args.get("start_line") and not args.get("end_line"):
                    m_span = re.match(r"^File:\s+.+?\s+\(Lines\s+(\d+)-(\d+)\s+of\s+(\d+)\)", result.output)
                    if m_span:
                        s_line, e_line, tot_lines = int(m_span.group(1)), int(m_span.group(2)), int(m_span.group(3))
                        if e_line < tot_lines:
                            rel = self._canonical_rel_path(str(args.get("path", "")))
                            if rel:
                                self.read_cache[f"{self.workspace_root}|read_file|{rel}|{s_line}|{e_line}"] = result.output

            return result
        except (PathSecurityError, SecurityPathViolationError) as sec_err:
            return ToolResult(
                success=False,
                tool_name=tool_name,
                output="",
                error=str(sec_err),
            )
        except Exception as exc:
            logger.exception("Tool '%s' raised exception: %s", tool_name, exc)
            detail = str(exc).strip() or repr(exc)
            return ToolResult(
                success=False,
                tool_name=tool_name,
                output="",
                error=f"Tool execution error ({type(exc).__name__}): {detail}",
            )

    def _normalize_arguments(self, tool_name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Handle harmless LLM parameter naming variations (e.g. file_path -> path)."""
        args = dict(raw_args)
        if "path" not in args:
            for alias in ("file_path", "filepath", "file", "filename"):
                if alias in args and args[alias]:
                    args["path"] = args[alias]
                    break
        if tool_name == "search_files" and "pattern" not in args:
            for alias in ("query", "filename", "name", "path"):
                if alias in args:
                    args["pattern"] = args[alias]
                    break
        if tool_name == "search_code" and "query" not in args:
            for alias in ("pattern", "text", "symbol"):
                if alias in args:
                    args["query"] = args[alias]
                    break
        return args

    def _canonical_rel_path(self, raw_path: str) -> str:
        cleaned = str(raw_path or "").strip()
        if not cleaned:
            return ""
        try:
            resolved = resolve_safe_workspace_path(self.workspace_root, cleaned)
            return resolved.relative_to(self.workspace_root).as_posix()
        except Exception:
            return cleaned.replace("\\", "/").lstrip("./")

    def _parse_read_files_items(self, raw_paths: Any) -> list[tuple[str, int | None, int | None]] | None:
        items_raw = raw_paths
        if isinstance(items_raw, str):
            stripped = items_raw.strip()
            if stripped.startswith("["):
                try:
                    items_raw = json.loads(stripped)
                except json.JSONDecodeError:
                    return None
            else:
                return None
        if not isinstance(items_raw, list) or not items_raw:
            return None

        parsed: list[tuple[str, int | None, int | None]] = []
        for entry in items_raw[:MAX_BATCH_READ_FILES]:
            if isinstance(entry, str):
                p = entry.strip()
                if p:
                    parsed.append((p, None, None))
            elif isinstance(entry, dict):
                p = str(entry.get("path") or entry.get("file_path") or "").strip()
                if not p:
                    continue
                s = int(entry["start_line"]) if entry.get("start_line") else None
                e = int(entry["end_line"]) if entry.get("end_line") else None
                parsed.append((p, s, e))
        return parsed or None

    def _build_read_cache_key(self, tool_name: str, args: dict[str, Any]) -> str | None:
        if tool_name not in CACHED_READ_TOOLS:
            return None
        ws = str(self.workspace_root)
        try:
            if tool_name == "read_file":
                rel = self._canonical_rel_path(str(args.get("path", "")))
                start_line = int(args["start_line"]) if args.get("start_line") else None
                end_line = int(args["end_line"]) if args.get("end_line") else None
                return f"{ws}|read_file|{rel}|{start_line}|{end_line}"
            if tool_name == "read_file_outline":
                rel = self._canonical_rel_path(str(args.get("path", "")))
                return f"{ws}|read_file_outline|{rel}"
            if tool_name == "read_symbol":
                rel = self._canonical_rel_path(str(args.get("path", "")))
                sym = str(args.get("symbol", "")).strip()
                ctx = int(args.get("context_lines", 2))
                return f"{ws}|read_symbol|{rel}|{sym}|{ctx}"
            if tool_name == "read_files":
                items = self._parse_read_files_items(args.get("paths"))
                if not items:
                    return None
                canon = [[self._canonical_rel_path(p), s, e] for p, s, e in items]
                return f"{ws}|read_files|{json.dumps(canon, separators=(',', ':'))}"
            if tool_name == "list_files":
                rel_dir = str(args.get("directory", ".")).strip() or "."
                if rel_dir in {".", "./", ".\\"}:
                    rel_dir = "."
                else:
                    rel_dir = self._canonical_rel_path(rel_dir) or rel_dir
                max_files = int(args.get("max_files", 60))
                return f"{ws}|list_files|{rel_dir}|{max_files}"
            if tool_name == "search_files":
                return f"{ws}|search_files|{args.get('pattern', '')}"
            if tool_name == "search_code":
                search_type = str(args.get("search_type", "text"))
                return f"{ws}|search_code|{search_type}|{args.get('query', '')}"
            if tool_name == "inspect_project":
                return f"{ws}|inspect_project"
            if tool_name == "detect_dependencies":
                return f"{ws}|detect_dependencies"
        except (TypeError, ValueError):
            return None
        return None

    def invalidate_read_cache(self, path: str | None = None) -> None:
        """Invalidate cached workspace reads (full clear or path-scoped + directory/search entries)."""
        if not path:
            self.read_cache.clear()
            return
        rel = self._canonical_rel_path(path)
        if not rel:
            self.read_cache.clear()
            return
        ws = str(self.workspace_root)
        read_prefix = f"{ws}|read_file|"
        outline_prefix = f"{ws}|read_file_outline|"
        symbol_prefix = f"{ws}|read_symbol|"
        batch_prefix = f"{ws}|read_files|"
        path_scoped_prefixes = (read_prefix, outline_prefix, symbol_prefix)
        target_prefixes = (
            f"{read_prefix}{rel}|",
            f"{outline_prefix}{rel}",
            f"{symbol_prefix}{rel}|",
        )
        for key in list(self.read_cache.keys()):
            if key.startswith(batch_prefix):
                if f'"{rel}"' in key:
                    self.read_cache.pop(key, None)
            elif not key.startswith(path_scoped_prefixes):
                self.read_cache.pop(key, None)
            elif any(key.startswith(tp) for tp in target_prefixes):
                if key.startswith(f"{outline_prefix}{rel}") and key != f"{outline_prefix}{rel}":
                    continue
                self.read_cache.pop(key, None)

    # ---------------- Tool Handler Implementations ----------------

    async def _tool_list_files(self, args: dict[str, Any]) -> ToolResult:
        rel_dir = str(args.get("directory", ".")).strip() or "."
        max_files = int(args.get("max_files", 60))

        target_dir = resolve_safe_workspace_path(self.workspace_root, rel_dir)
        rel_dir_norm = target_dir.relative_to(self.workspace_root).as_posix()
        if rel_dir_norm != "." and is_ignored_rel_path(rel_dir_norm, DEFAULT_IGNORE_DIRS):
            return ToolResult(
                success=True,
                tool_name="list_files",
                output="(Directory is ignored by workspace policy)",
            )
        if not target_dir.exists() or not target_dir.is_dir():
            return ToolResult(success=False, tool_name="list_files", output="", error=f"Directory not found: {rel_dir}")
        if is_link_or_junction(target_dir):
            return ToolResult(
                success=True,
                tool_name="list_files",
                output="(Directory is ignored by workspace policy)",
            )

        collected = []
        for root, dirs, files in os.walk(target_dir):
            root_path = Path(root)
            dirs[:] = sorted(
                d
                for d in dirs
                if d not in DEFAULT_IGNORE_DIRS
                and not d.startswith(".git")
                and not is_link_or_junction(root_path / d)
            )
            if root_path != self.workspace_root:
                rel_root = root_path.relative_to(self.workspace_root).as_posix()
                if is_ignored_rel_path(rel_root, DEFAULT_IGNORE_DIRS):
                    dirs[:] = []
                    continue
            for file in sorted(files):
                ext = os.path.splitext(file)[1].lower()
                if ext in DEFAULT_IGNORE_EXTENSIONS:
                    continue
                p = root_path / file
                if is_link_or_junction(p):
                    continue
                rel_file = p.relative_to(self.workspace_root).as_posix()
                if is_ignored_rel_path(rel_file, DEFAULT_IGNORE_DIRS):
                    continue
                collected.append(rel_file)
                if len(collected) >= max_files:
                    break
            if len(collected) >= max_files:
                break

        output = "\n".join(sorted(collected)) if collected else "(No files found)"
        return ToolResult(success=True, tool_name="list_files", output=output)

    async def _tool_search_files(self, args: dict[str, Any]) -> ToolResult:
        res = self.search_engine.search(query=str(args["pattern"]), search_type="filename", max_results=30)
        paths = [r.relative_path for r in res.results]
        output = "\n".join(paths) if paths else f"No files matching '{args['pattern']}'."
        return ToolResult(success=True, tool_name="search_files", output=output)

    async def _tool_search_code(self, args: dict[str, Any]) -> ToolResult:
        search_type = str(args.get("search_type", "text"))
        res = self.search_engine.search(query=str(args["query"]), search_type=search_type, max_results=20)
        if res.total_matches == 0:
            return ToolResult(success=True, tool_name="search_code", output=f"No matches for '{args['query']}'.")

        lines = []
        for file_res in res.results:
            for m in file_res.matches:
                lines.append(f"{file_res.relative_path}:{m.line_number}: {m.line_content}")
        return ToolResult(success=True, tool_name="search_code", output="\n".join(lines))

    async def _tool_read_file(self, args: dict[str, Any]) -> ToolResult:
        try:
            start_line = int(args["start_line"]) if args.get("start_line") else None
            end_line = int(args["end_line"]) if args.get("end_line") else None
            res = self.file_reader.read_file(str(args["path"]), start_line=start_line, end_line=end_line)
            window = self.read_file_window_lines
            if start_line is None and end_line is None and res.total_lines > window:
                res = self.file_reader.read_file(str(args["path"]), start_line=1, end_line=window)
                footer = (
                    f"\n... [Showing lines 1-{window} of {res.total_lines}. "
                    f"Call read_file(path='{res.relative_path}', start_line={window + 1}, end_line={window * 2}) to read more.]"
                )
            else:
                footer = ""
            if start_line is None and end_line is None and res.total_lines > 250:
                symbols = extract_file_outline(Path(res.path))
                outline_txt = format_outline(res.relative_path, res.total_lines, symbols)
                if outline_txt:
                    footer = f"{footer}\n\n{outline_txt}"
            header = f"File: {res.relative_path} (Lines {res.start_line}-{res.end_line} of {res.total_lines})\n"
            return ToolResult(success=True, tool_name="read_file", output=header + res.content + footer)
        except (FileNotFoundError, FileAccessError) as exc:
            return ToolResult(success=False, tool_name="read_file", output="", error=str(exc))

    async def _tool_read_file_outline(self, args: dict[str, Any]) -> ToolResult:
        try:
            res = self.file_reader.read_file(str(args["path"]))
            symbols = extract_file_outline(Path(res.path), text=res.content)
            outline_txt = format_outline(res.relative_path, res.total_lines, symbols)
            if not outline_txt:
                outline_txt = (
                    f"[SYMBOL OUTLINE] ({res.relative_path}, {res.total_lines} lines)\n"
                    "(No symbols found; use read_file with start_line/end_line.)"
                )
            return ToolResult(success=True, tool_name="read_file_outline", output=outline_txt)
        except (FileNotFoundError, FileAccessError) as exc:
            return ToolResult(success=False, tool_name="read_file_outline", output="", error=str(exc))

    async def _tool_read_symbol(self, args: dict[str, Any]) -> ToolResult:
        try:
            path_arg = str(args["path"])
            sym_arg = str(args["symbol"]).strip()
            context_lines = max(0, min(20, int(args.get("context_lines", 2))))
            full_res = self.file_reader.read_file(path_arg)
            span = resolve_symbol_range(Path(full_res.path), sym_arg, text=full_res.content)
            if span is None:
                return ToolResult(
                    success=False,
                    tool_name="read_symbol",
                    output="",
                    error=(
                        f"Symbol '{sym_arg}' not found in '{full_res.relative_path}'. "
                        f"Call read_file_outline(path='{full_res.relative_path}') to list available symbols."
                    ),
                )
            s_line = max(1, span[0] - context_lines)
            e_line = min(full_res.total_lines, span[1] + context_lines)
            res = self.file_reader.read_file(path_arg, start_line=s_line, end_line=e_line)
            header = (
                f"File: {res.relative_path} "
                f"(Symbol '{sym_arg}', Lines {res.start_line}-{res.end_line} of {res.total_lines})\n"
            )
            return ToolResult(success=True, tool_name="read_symbol", output=header + res.content)
        except (FileNotFoundError, FileAccessError, TypeError, ValueError) as exc:
            return ToolResult(success=False, tool_name="read_symbol", output="", error=str(exc))

    async def _tool_read_files(self, args: dict[str, Any]) -> ToolResult:
        items = self._parse_read_files_items(args.get("paths"))
        if not items:
            return ToolResult(
                success=False,
                tool_name="read_files",
                output="",
                error="'paths' must be a non-empty list of file paths (or {path, start_line, end_line} objects).",
            )

        sections: list[str] = []
        used_chars = 0
        any_success = False
        first_error = ""

        for idx, (item_path, s_line, e_line) in enumerate(items):
            if used_chars >= MAX_BATCH_READ_CHARS:
                remaining = [p for p, _, _ in items[idx:]]
                sections.append(
                    f"... [Batch char cap ({MAX_BATCH_READ_CHARS}) reached; omitted: {', '.join(remaining)}]"
                )
                break
            try:
                res = self.file_reader.read_file(item_path, start_line=s_line, end_line=e_line)
                footer = ""
                if s_line is None and e_line is None and res.total_lines > 250:
                    preview_end = min(120, self.read_file_window_lines)
                    res = self.file_reader.read_file(item_path, start_line=1, end_line=preview_end)
                    footer = f"\n... [Showing lines 1-{preview_end} of {res.total_lines}]"
                    symbols = extract_file_outline(Path(res.path))
                    outline_txt = format_outline(res.relative_path, res.total_lines, symbols)
                    if outline_txt:
                        footer = f"{footer}\n{outline_txt}"
                section = (
                    f"=== File: {res.relative_path} (Lines {res.start_line}-{res.end_line} of {res.total_lines}) ===\n"
                    f"{res.content}{footer}"
                )
                any_success = True
            except (FileNotFoundError, FileAccessError, PathSecurityError, SecurityPathViolationError) as exc:
                section = f"=== File: {item_path} (ERROR) ===\n{exc}"
                if not first_error:
                    first_error = str(exc)

            join_cost = 2 if sections else 0
            remaining_chars = MAX_BATCH_READ_CHARS - used_chars - join_cost
            if remaining_chars <= 0:
                remaining = [p for p, _, _ in items[idx:]]
                sections.append(
                    f"... [Batch char cap ({MAX_BATCH_READ_CHARS}) reached; omitted: {', '.join(remaining)}]"
                )
                break
            if len(section) > remaining_chars:
                if remaining_chars > 200:
                    trunc_note = f"\n... [Truncated to fit {MAX_BATCH_READ_CHARS} char batch cap]"
                    section = section[: remaining_chars - len(trunc_note)].rstrip() + trunc_note
                    sections.append(section)
                    used_chars += join_cost + len(section)
                remaining = [p for p, _, _ in items[idx + 1 :]]
                if remaining:
                    sections.append(
                        f"... [Batch char cap ({MAX_BATCH_READ_CHARS}) reached; omitted: {', '.join(remaining)}]"
                    )
                break

            sections.append(section)
            used_chars += join_cost + len(section)

        if not any_success:
            return ToolResult(
                success=False,
                tool_name="read_files",
                output="",
                error=first_error or "Failed to read requested files.",
            )
        return ToolResult(success=True, tool_name="read_files", output="\n\n".join(sections))

    async def _tool_create_file(self, args: dict[str, Any]) -> ToolResult:
        rel_path = str(args["path"])
        op_res = await self.file_tools.create_file(
            path=rel_path,
            content=str(args["content"]),
            description=args.get("description"),
            require_approval=self._requires_approval(
                OperationType.CREATE_FILE, tool_name="create_file", relative_path=rel_path
            ),
        )
        return ToolResult(
            success=op_res.success,
            tool_name="create_file",
            output=op_res.message,
            approval_required=op_res.approval_required,
            approval_request=op_res.approval_request,
            error=None if op_res.success else op_res.message,
        )

    async def _tool_write_file(self, args: dict[str, Any]) -> ToolResult:
        rel_path = str(args["path"])
        op_res = await self.file_tools.write_file(
            path=rel_path,
            content=str(args["content"]),
            description=args.get("description"),
            require_approval=self._requires_approval(
                OperationType.EDIT_FILE, tool_name="write_file", relative_path=rel_path
            ),
        )
        return ToolResult(
            success=op_res.success,
            tool_name="write_file",
            output=op_res.message,
            approval_required=op_res.approval_required,
            approval_request=op_res.approval_request,
            error=None if op_res.success else op_res.message,
        )

    async def _tool_append_file(self, args: dict[str, Any]) -> ToolResult:
        rel_path = str(args["path"])
        op_res = await self.file_tools.append_file(
            path=rel_path,
            content=str(args["content"]),
            description=args.get("description"),
            require_approval=self._requires_approval(
                OperationType.EDIT_FILE, tool_name="append_file", relative_path=rel_path
            ),
        )
        return ToolResult(
            success=op_res.success,
            tool_name="append_file",
            output=op_res.message,
            approval_required=op_res.approval_required,
            approval_request=op_res.approval_request,
            error=None if op_res.success else op_res.message,
        )

    async def _tool_edit_file(self, args: dict[str, Any]) -> ToolResult:
        rel_path = str(args["path"])
        op_res = await self.file_tools.edit_file(
            path=rel_path,
            target=str(args["target"]),
            replacement=str(args["replacement"]),
            description=args.get("description"),
            require_approval=self._requires_approval(
                OperationType.EDIT_FILE, tool_name="edit_file", relative_path=rel_path
            ),
        )
        return ToolResult(
            success=op_res.success,
            tool_name="edit_file",
            output=op_res.message,
            approval_required=op_res.approval_required,
            approval_request=op_res.approval_request,
            error=None if op_res.success else op_res.message,
        )

    async def _tool_delete_file(self, args: dict[str, Any]) -> ToolResult:
        rel_path = str(args["path"])
        op_res = await self.file_tools.delete_file(
            path=rel_path,
            description=args.get("description"),
            require_approval=self._requires_approval(
                OperationType.DELETE_FILE, tool_name="delete_file", relative_path=rel_path
            ),
        )
        return ToolResult(
            success=op_res.success,
            tool_name="delete_file",
            output=op_res.message,
            approval_required=op_res.approval_required,
            approval_request=op_res.approval_request,
            error=None if op_res.success else op_res.message,
        )

    async def _tool_run_python_file(self, args: dict[str, Any]) -> ToolResult:
        resolved = resolve_safe_workspace_path(self.workspace_root, str(args["path"]))
        if not resolved.exists():
            return ToolResult(success=False, tool_name="run_python_file", output="", error=f"File not found: {args['path']}")

        rel = resolved.relative_to(self.workspace_root).as_posix()
        py_exe = self.command_runner.get_python_executable()
        extra_args = str(args.get("args", "")).strip()
        base_cmd = f'"{py_exe}" "{rel}" {extra_args}'.strip()

        backend_dir = self.workspace_root / "backend"
        if (backend_dir / "app").is_dir() or rel.startswith("backend/"):
            pp_entries = [str(backend_dir), str(self.workspace_root)]
            existing_pp = os.environ.get("PYTHONPATH", "").strip()
            if existing_pp:
                pp_entries.append(existing_pp)
            pp_val = os.pathsep.join(pp_entries)
            if os.name == "nt":
                cmd = f'set "PYTHONPATH={pp_val}" && {base_cmd}'
            else:
                cmd = f'PYTHONPATH="{pp_val}" {base_cmd}'
        else:
            cmd = base_cmd

        op_res, _ = await self.command_runner.propose_command(
            command=cmd,
            description=f"Run Python script '{rel}'",
            operation_type=OperationType.EXECUTE_COMMAND,
            require_approval=self._requires_approval(
                OperationType.EXECUTE_COMMAND, tool_name="run_python_file", relative_path=rel, command=cmd
            ),
        )
        return ToolResult(
            success=op_res.success,
            tool_name="run_python_file",
            output=op_res.message,
            approval_required=op_res.approval_required,
            approval_request=op_res.approval_request,
            error=None if op_res.success else op_res.message,
        )

    async def _tool_run_tests(self, args: dict[str, Any]) -> ToolResult:
        framework = str(args.get("framework", "pytest")).lower()
        test_path = str(args.get("test_path", "")).strip()

        if framework == "npm":
            cmd = "npm test"
        else:
            py_exe = self.command_runner.get_python_executable()
            # If no test_path is specified, check if any test files exist in the workspace
            if not test_path:
                test_candidates = [
                    p for p in self.workspace_root.glob("**/test_*.py")
                    if not any(part.startswith(".") or part in {"node_modules", "venv", "__pycache__"} for part in p.parts)
                ] + [
                    p for p in self.workspace_root.glob("**/*_test.py")
                    if not any(part.startswith(".") or part in {"node_modules", "venv", "__pycache__"} for part in p.parts)
                ]
                if not test_candidates:
                    return ToolResult(
                        success=True,
                        tool_name="run_tests",
                        output="No automated test files found in workspace (e.g., test_*.py). Test verification skipped. Proceed with final_answer.",
                        error=None,
                    )
            cmd = f'"{py_exe}" -m pytest {test_path}'.strip()

        op_res, cmd_res = await self.command_runner.propose_command(
            command=cmd,
            description=f"Run automated tests ({cmd})",
            operation_type=OperationType.EXECUTE_COMMAND,
            require_approval=self._requires_approval(
                OperationType.EXECUTE_COMMAND, tool_name="run_tests", command=cmd
            ),
        )

        # Pytest exit code 5 means NO_TESTS_COLLECTED (valid syntax, 0 tests collected)
        is_success = op_res.success
        msg = op_res.message
        if cmd_res and cmd_res.return_code == 5:
            is_success = True
            msg = "Pytest executed: No automated tests collected (exit code 5). Source files parsed without collection errors. Conclude with final_answer."

        return ToolResult(
            success=is_success,
            tool_name="run_tests",
            output=msg,
            approval_required=op_res.approval_required,
            approval_request=op_res.approval_request,
            error=None if is_success else msg,
        )

    async def _tool_run_checks(self, args: dict[str, Any]) -> ToolResult:
        tool_kind = str(args.get("tool", "ruff")).strip().lower()
        target = str(args.get("target", ".")).strip() or "."
        resolved = resolve_safe_workspace_path(self.workspace_root, target)
        rel = resolved.relative_to(self.workspace_root).as_posix() if resolved != self.workspace_root else "."
        py_exe = self.command_runner.get_python_executable()

        if tool_kind == "ruff":
            if resolved.is_file() and resolved.suffix.lower() not in {".py", ".pyi"}:
                return ToolResult(
                    success=False,
                    tool_name="run_checks",
                    output="",
                    error=f"ruff only checks .py/.pyi files or Python directories (got '{rel}').",
                )
            cmd = f'"{py_exe}" -m ruff check "{rel}"'
        elif tool_kind == "pytest":
            cmd = f'"{py_exe}" -m pytest "{rel}" -q'
        elif tool_kind == "py_compile":
            if resolved.is_dir():
                cmd = f'"{py_exe}" -m compileall -q "{rel}"'
            elif resolved.is_file() and resolved.suffix.lower() != ".py":
                return ToolResult(
                    success=False,
                    tool_name="run_checks",
                    output="",
                    error=f"py_compile only checks .py files or Python directories (got '{rel}').",
                )
            else:
                cmd = f'"{py_exe}" -m py_compile "{rel}"'
        elif tool_kind == "tsc":
            tsconfig_dir = resolved if resolved.is_dir() else resolved.parent
            if not (tsconfig_dir / "tsconfig.json").exists():
                probe = tsconfig_dir
                found_cfg_dir: Path | None = None
                while True:
                    if (probe / "tsconfig.json").exists():
                        found_cfg_dir = probe
                        break
                    if probe == self.workspace_root or probe.parent == probe:
                        break
                    probe = probe.parent
                if found_cfg_dir is not None:
                    tsconfig_dir = found_cfg_dir
                elif (self.workspace_root / "frontend" / "tsconfig.json").exists():
                    tsconfig_dir = self.workspace_root / "frontend"

            tsc_rel_dir = (
                tsconfig_dir.relative_to(self.workspace_root).as_posix()
                if tsconfig_dir != self.workspace_root
                else "."
            )
            tsconfig_flag = f'-p "{tsc_rel_dir}/tsconfig.json"' if tsc_rel_dir != "." else ""

            search_dirs: list[Path] = []
            cur = tsconfig_dir
            while True:
                search_dirs.append(cur)
                if cur == self.workspace_root or cur.parent == cur:
                    break
                cur = cur.parent

            if self._main_workspace_root is not None:
                for d in list(search_dirs):
                    try:
                        rel_d = d.relative_to(self.workspace_root)
                    except ValueError:
                        continue
                    main_cand = self._main_workspace_root if str(rel_d) == "." else self._main_workspace_root / rel_d
                    if main_cand not in search_dirs:
                        search_dirs.append(main_cand)

            bin_names = ("tsc.cmd", "tsc") if os.name == "nt" else ("tsc", "tsc.cmd")
            tsc_bin: str | None = None
            for cand_dir in search_dirs:
                for bname in bin_names:
                    cand = cand_dir / "node_modules" / ".bin" / bname
                    if cand.exists():
                        if cand.is_relative_to(self.workspace_root):
                            tsc_bin = f'"{cand.relative_to(self.workspace_root).as_posix()}"'
                        else:
                            tsc_bin = f'"{cand}"'
                        break
                if tsc_bin is not None:
                    break

            if tsc_bin is None:
                tsc_bin = "npx --no-install tsc"
            cmd = f"{tsc_bin} {tsconfig_flag} --noEmit".strip()
        else:
            return ToolResult(
                success=False,
                tool_name="run_checks",
                output="",
                error=f"Unsupported check tool '{tool_kind}'. Use 'ruff', 'pytest', 'py_compile', or 'tsc'.",
            )

        op_res, _ = await self.command_runner.propose_command(
            command=cmd,
            description=f"Run check '{tool_kind}' on '{rel}'",
            operation_type=OperationType.EXECUTE_COMMAND,
            require_approval=self._requires_approval(
                OperationType.EXECUTE_COMMAND, tool_name="run_checks", relative_path=rel, command=cmd
            ),
        )
        return ToolResult(
            success=op_res.success,
            tool_name="run_checks",
            output=op_res.message,
            approval_required=op_res.approval_required,
            approval_request=op_res.approval_request,
            error=None if op_res.success else op_res.message,
        )

    async def _tool_inspect_project(self, _args: dict[str, Any]) -> ToolResult:
        summary = self.scanner.scan()
        return ToolResult(
            success=True,
            tool_name="inspect_project",
            output=summary.model_dump_json(indent=2),
        )

    async def _tool_detect_dependencies(self, _args: dict[str, Any]) -> ToolResult:
        summary = self.scanner.scan()
        deps = [{"name": d.name, "version": d.version, "category": d.category} for d in summary.dependencies]
        return ToolResult(
            success=True,
            tool_name="detect_dependencies",
            output=json.dumps({"frameworks": summary.frameworks, "dependencies": deps}, indent=2),
        )

    async def _tool_install_dependencies(self, args: dict[str, Any]) -> ToolResult:
        raw_pkgs = args["packages"]
        if isinstance(raw_pkgs, list):
            pkg_str = " ".join(str(p).strip() for p in raw_pkgs if str(p).strip())
        else:
            pkg_str = str(raw_pkgs).strip()

        manager = str(args.get("manager", "pip")).lower()

        # Fast path: check if package(s) are already importable in Python environment
        if manager != "npm" and pkg_str:
            pkgs = [p.strip() for p in pkg_str.split() if p.strip()]
            if pkgs:
                all_installed = True
                for p in pkgs:
                    clean_name = re.split(r"[><=~]", p)[0].strip().replace("-", "_")
                    try:
                        if not importlib.util.find_spec(clean_name):
                            all_installed = False
                            break
                    except Exception:
                        all_installed = False
                        break
                if all_installed:
                    return ToolResult(
                        success=True,
                        tool_name="install_dependencies",
                        output=f"Package(s) '{pkg_str}' are already installed and available in the environment.",
                    )

        if manager == "npm":
            cmd = f"npm install {pkg_str}"
        else:
            py_exe = self.command_runner.get_python_executable()
            cmd = f'"{py_exe}" -m pip install {pkg_str}'

        op_res, _ = await self.command_runner.propose_command(
            command=cmd,
            description=f"Install dependencies via {manager}: {pkg_str}",
            operation_type=OperationType.INSTALL_DEPENDENCY,
            require_approval=self._requires_approval(
                OperationType.INSTALL_DEPENDENCY, tool_name="install_dependencies", command=cmd
            ),
        )
        return ToolResult(
            success=op_res.success,
            tool_name="install_dependencies",
            output=op_res.message,
            approval_required=op_res.approval_required,
            approval_request=op_res.approval_request,
            error=None if op_res.success else op_res.message,
        )

    async def _tool_inspect_error(self, args: dict[str, Any]) -> ToolResult:
        err_text = str(args.get("error_output", "")).strip()
        # If model passed a summary/placeholder string, fall back to actual terminal output
        if len(err_text) < 50 or ("line " not in err_text and ".py" not in err_text):
            latest = self.command_runner.get_latest_output()
            if latest and (latest.stderr or latest.stdout):
                err_text = f"{latest.stdout}\n{latest.stderr}"
        info = inspect_error_trace(self.workspace_root, err_text)
        return ToolResult(
            success=True,
            tool_name="inspect_error",
            output=json.dumps(info, indent=2),
        )

    async def _tool_get_terminal_output(self, args: dict[str, Any]) -> ToolResult:
        exec_id = args.get("execution_id")
        res = self.command_runner.get_latest_output(execution_id=str(exec_id) if exec_id else None)
        if not res:
            return ToolResult(success=True, tool_name="get_terminal_output", output="No terminal commands executed yet.")
        return ToolResult(
            success=True,
            tool_name="get_terminal_output",
            output=f"[{res.execution_id}] {res.command} (exit {res.return_code})\n{res.combined_output()}",
        )

    async def _tool_git_status(self, _args: dict[str, Any]) -> ToolResult:
        res = await self.command_runner.execute_direct("git status --short")
        return ToolResult(
            success=res.success,
            tool_name="git_status",
            output=res.combined_output(),
            error=None if res.success else res.stderr,
        )

    async def _tool_git_diff(self, args: dict[str, Any]) -> ToolResult:
        path = args.get("path")
        if path:
            resolved = resolve_safe_workspace_path(self.workspace_root, str(path))
            rel = resolved.relative_to(self.workspace_root).as_posix()
            cmd = f'git diff -- "{rel}"'
        else:
            cmd = "git diff"
        res = await self.command_runner.execute_direct(cmd)
        return ToolResult(
            success=res.success,
            tool_name="git_diff",
            output=res.combined_output(),
            error=None if res.success else res.stderr,
        )

    async def _tool_git_log(self, args: dict[str, Any]) -> ToolResult:
        limit = int(args.get("limit", 10))
        res = await self.command_runner.execute_direct(f"git log -n {limit} --oneline")
        return ToolResult(
            success=res.success,
            tool_name="git_log",
            output=res.combined_output(),
            error=None if res.success else res.stderr,
        )
