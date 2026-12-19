"""Deterministic Pre-Flight Context Pack and Surgical Recovery Brief builders (R4, R5)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from app.context.outline import extract_file_outline, format_outline
from app.context.scanner import DEFAULT_IGNORE_DIRS, is_ignored_rel_path, is_link_or_junction
from app.context.search import CodeSearchEngine
from app.security.path_guard import PathSecurityError, resolve_safe_workspace_path
from app.tools.error_inspector import inspect_error_trace

if TYPE_CHECKING:
    from app.memory.project_memory import MemoryService

_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z0-9_.-]+(?:[\\/][A-Za-z0-9_.-]+)*\.[A-Za-z0-9]{1,8})(?![A-Za-z0-9_])"
)
_SYMBOL_CANDIDATE_RE = re.compile(r"\b([A-Z][A-Z0-9_]{3,}|[A-Z][a-zA-Z0-9]{3,}|[a-z]+_[a-z0-9_]{3,})\b")
_FASTAPI_ROUTE_RE = re.compile(r"^\s*@(?:router|app)\.(?:get|post|put|patch|delete)\(([^)\n]+)\)")
_PYDANTIC_MODEL_RE = re.compile(r"^\s*class\s+([A-Za-z_]\w*)\([^)]*BaseModel[^)]*\):")
_TS_EXPORT_ANCHOR_RE = re.compile(
    r"^\s*export\s+(?:default\s+)?(?:interface|type|enum|function|const|class)\s+([A-Za-z_$][\w$]*)"
)

_STOP_SYMBOLS = frozenset({
    "README", "TODO", "DONE", "GOAL", "FILE", "FILES", "NONE", "TRUE", "FALSE",
    "EXISTS", "create_file", "write_file", "edit_file", "append_file", "delete_file",
    "read_file", "read_files", "read_file_outline", "read_symbol", "list_files",
    "search_code", "search_files", "run_checks", "run_tests", "post_message",
    "swarm_wait", "read_board", "start_line", "end_line", "workspace_root",
})


def _extract_candidate_paths(text: str, workspace_root: Path) -> list[str]:
    """Extract normalized workspace-relative file paths mentioned in text."""
    seen: set[str] = set()
    candidates: list[str] = []
    for match in _FILE_PATH_RE.findall(text or ""):
        norm = match.replace("\\", "/").lstrip("./")
        if not norm or norm.startswith("/") or ".." in Path(norm).parts:
            continue
        if is_ignored_rel_path(norm, DEFAULT_IGNORE_DIRS):
            continue
        # Filter out obvious version strings like 3.0 or 0.115.0 or domains
        ext = Path(norm).suffix.lower()
        if ext in {".0", ".1", ".2", ".3", ".4", ".5", ".6", ".7", ".8", ".9"}:
            continue
        if norm not in seen:
            seen.add(norm)
            candidates.append(norm)
            continue
    # Also resolve basename matches if only a filename was mentioned and it exists uniquely in root
    resolved_list: list[str] = []
    for cand in candidates:
        if (workspace_root / cand).exists():
            resolved_list.append(cand)
        else:
            resolved_list.append(cand)
    return resolved_list


def _discover_siblings_and_tests(workspace_root: Path, target_paths: list[str], max_extra: int = 8) -> list[str]:
    """Find nearby sibling files in target directories and matching test files."""
    seen = set(target_paths)
    extras: list[str] = []

    for rel in target_paths:
        if len(extras) >= max_extra:
            break
        rel_p = Path(rel)
        parent_dir = (workspace_root / rel_p).parent
        if parent_dir.is_dir() and not is_link_or_junction(parent_dir):
            try:
                for child in sorted(parent_dir.iterdir(), key=lambda p: p.name):
                    if len(extras) >= max_extra:
                        break
                    if not child.is_file() or is_link_or_junction(child):
                        continue
                    c_rel = child.relative_to(workspace_root).as_posix()
                    if is_ignored_rel_path(c_rel, DEFAULT_IGNORE_DIRS) or c_rel in seen:
                        continue
                    if child.suffix.lower() in {".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".sql", ".json"}:
                        seen.add(c_rel)
                        extras.append(c_rel)
            except OSError:
                pass

        stem = rel_p.stem
        if stem and not stem.startswith("test_"):
            test_candidates = [
                f"tests/test_{stem}.py",
                f"backend/tests/test_{stem}.py",
                f"tests/{stem}_test.py",
                f"backend/tests/{stem}_test.py",
                (rel_p.parent / f"test_{stem}.py").as_posix(),
                (rel_p.parent / f"{stem}.test.ts").as_posix(),
                (rel_p.parent / f"{stem}.test.tsx").as_posix(),
            ]
            for tc in test_candidates:
                if len(extras) >= max_extra:
                    break
                tc_clean = tc.lstrip("./")
                if tc_clean in seen or is_ignored_rel_path(tc_clean, DEFAULT_IGNORE_DIRS):
                    continue
                if (workspace_root / tc_clean).is_file():
                    seen.add(tc_clean)
                    extras.append(tc_clean)

    return extras


def _extract_contract_anchors(text: str, rel_path: str) -> list[str]:
    """Extract FastAPI routes, Pydantic models, and TS exported contract anchors."""
    anchors: list[str] = []
    ext = Path(rel_path).suffix.lower()
    for line in text.splitlines()[:400]:
        if ext in {".py", ".pyi"}:
            m_route = _FASTAPI_ROUTE_RE.match(line)
            if m_route:
                anchors.append(f"route({m_route.group(1).strip()[:50]})")
            m_model = _PYDANTIC_MODEL_RE.match(line)
            if m_model:
                anchors.append(f"model {m_model.group(1)}")
        elif ext in {".ts", ".tsx", ".js", ".jsx"}:
            m_ts = _TS_EXPORT_ANCHOR_RE.match(line)
            if m_ts:
                anchors.append(f"export {m_ts.group(1)}")
        if len(anchors) >= 8:
            break
    return anchors


def _summarize_file_entry(workspace_root: Path, rel_path: str, *, include_anchors: bool = True) -> str:
    """Produce a concise summary line + symbols for a target or sibling file."""
    try:
        resolved = resolve_safe_workspace_path(workspace_root, rel_path)
    except (PathSecurityError, OSError):
        return ""
    if not resolved.exists():
        parent_state = "dir exists" if resolved.parent.is_dir() else "new dir"
        return f"- `{rel_path}`: NEW FILE ({parent_state})"
    if not resolved.is_file() or is_link_or_junction(resolved):
        return ""

    try:
        text = resolved.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return f"- `{rel_path}`: EXISTS (unreadable)"

    total_lines = len(text.splitlines())
    lines = [f"- `{rel_path}`: EXISTS ({total_lines} lines)"]

    symbols = extract_file_outline(resolved, text=text, max_symbols=16)
    if symbols:
        sym_strs = [
            f"L{s.start_line}-{s.end_line}: {s.signature}" if s.start_line != s.end_line else f"L{s.start_line}: {s.signature}"
            for s in symbols[:10]
        ]
        lines.append("  Symbols: " + " | ".join(sym_strs))

    if include_anchors:
        anchors = _extract_contract_anchors(text, rel_path)
        if anchors:
            lines.append("  Contracts: " + ", ".join(anchors[:6]))

    return "\n".join(lines)


def build_preflight_context_pack(
    workspace_root: Path,
    brief: str,
    goal: str,
    memory_service: MemoryService | None = None,
    *,
    memory_workspace_root: Path | None = None,
    max_chars: int = 5500,
) -> str:
    """Deterministically build a compact Pre-Flight Context Pack for a worker's initial prompt."""
    root = workspace_root.resolve()
    mem_root = (memory_workspace_root or root).resolve()
    target_paths = _extract_candidate_paths(brief, root)
    if not target_paths:
        target_paths = _extract_candidate_paths(goal, root)[:6]

    sibling_paths = _discover_siblings_and_tests(root, target_paths, max_extra=6) if target_paths else []

    sections: list[str] = ["[PRE-FLIGHT CONTEXT PACK]"]
    sections.append(
        "Tip: Use `read_file_outline`, `read_symbol`, `read_files`, or `read_file(path, start_line, end_line)` "
        "to jump directly to relevant sections."
    )

    if target_paths:
        target_lines = ["Target Files:"]
        for rel in target_paths[:12]:
            entry = _summarize_file_entry(root, rel, include_anchors=True)
            if entry:
                target_lines.append(entry)
        if len(target_lines) > 1:
            sections.append("\n".join(target_lines))

    if sibling_paths:
        sib_lines = ["Sibling & Test Files:"]
        for rel in sibling_paths[:6]:
            entry = _summarize_file_entry(root, rel, include_anchors=False)
            if entry:
                sib_lines.append(entry)
        if len(sib_lines) > 1:
            sections.append("\n".join(sib_lines))

    if memory_service is not None:
        try:
            mem_text = memory_service.get_compact_prompt_memory(
                str(mem_root),
                f"{brief}\n{goal}",
                max_chars=900,
            )
            if mem_text:
                sections.append(f"[PROJECT MEMORY HINTS]\n{mem_text}")
        except Exception:
            pass

    if len(sections) <= 2 and not target_paths and not sibling_paths:
        return ""

    packed = "\n\n".join(sections)
    if len(packed) > max_chars:
        packed = packed[: max_chars - 24].rstrip() + "\n... [preflight truncated]"
    return packed


def _extract_search_identifiers(brief: str, error_reason: str) -> list[str]:
    """Extract high-signal code identifiers from worker brief and error text."""
    seen: set[str] = set()
    identifiers: list[str] = []
    for text in (error_reason, brief):
        for tok in _SYMBOL_CANDIDATE_RE.findall(text or ""):
            if tok in _STOP_SYMBOLS or len(tok) < 4:
                continue
            if tok not in seen:
                seen.add(tok)
                identifiers.append(tok)
            if len(identifiers) >= 5:
                return identifiers
    return identifiers


def build_surgical_recovery_brief(
    workspace_root: Path,
    brief: str,
    *,
    error_reason: str = "",
    last_command_output: str = "",
    touched_files: list[str] | None = None,
    read_files: list[str] | None = None,
    max_chars: int = 3500,
) -> str:
    """Build a targeted recovery brief with search hits, tracebacks, and large-file outlines (R5)."""
    root = workspace_root.resolve()
    sections: list[str] = ["[SURGICAL RECOVERY BRIEF]"]
    if error_reason:
        sections.append(f"Previous Stall/Stop Reason: {error_reason.strip()[:300]}")

    if touched_files:
        sections.append("Files Already Edited: " + ", ".join(touched_files[:10]))
    if read_files:
        sections.append("Files Already Read: " + ", ".join(read_files[:12]))

    # 1. Extract failing test/runtime traceback snippets
    trace_source = last_command_output or error_reason
    if trace_source and (".py" in trace_source or ".ts" in trace_source or "Traceback" in trace_source or "line " in trace_source):
        try:
            trace_info = inspect_error_trace(root, trace_source)
            prob = trace_info.get("probable_exception") or ""
            snippets = trace_info.get("snippets") or []
            if snippets or (prob and prob != "Unknown error"):
                tb_lines = ["Failing Traceback Context:"]
                if prob:
                    tb_lines.append(f"- Probable exception: {prob[:200]}")
                for snip in snippets[:2]:
                    tb_lines.append(
                        f"- {snip['file']} (error line {snip['error_line']}, lines {snip['start_line']}-{snip['end_line']}):\n"
                        f"{str(snip['code'])[:500]}"
                    )
                sections.append("\n".join(tb_lines))
        except Exception:
            pass

    # 2. Targeted search_code hits for identifiers in brief/error
    identifiers = _extract_search_identifiers(brief, error_reason)
    if identifiers:
        try:
            engine = CodeSearchEngine(root)
            hit_lines: list[str] = []
            for ident in identifiers[:4]:
                res = engine.search(ident, search_type="symbol", max_results=4)
                if res.total_matches == 0:
                    res = engine.search(ident, search_type="text", max_results=4)
                for file_res in res.results[:2]:
                    for m in file_res.matches[:2]:
                        hit_lines.append(f"- {file_res.relative_path}:{m.line_number}: {m.line_content[:120]}")
                if len(hit_lines) >= 8:
                    break
            if hit_lines:
                sections.append("Targeted Code Search Hits:\n" + "\n".join(hit_lines[:8]))
        except Exception:
            pass

    # 3. Outline of large target files (>250 lines)
    target_paths = _extract_candidate_paths(brief, root)
    outlines_added = 0
    for rel in target_paths:
        if outlines_added >= 2:
            break
        try:
            resolved = resolve_safe_workspace_path(root, rel)
        except (PathSecurityError, OSError):
            continue
        if not resolved.is_file() or is_link_or_junction(resolved):
            continue
        try:
            text = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        total_lines = len(text.splitlines())
        if total_lines > 250:
            syms = extract_file_outline(resolved, text=text, max_symbols=25)
            formatted = format_outline(rel, total_lines, syms)
            if formatted:
                sections.append(formatted)
                outlines_added += 1

    sections.append(
        "Next Action: Use `read_symbol`, `read_file(path, start_line, end_line)`, or `edit_file` directly on the coordinates above."
    )

    packed = "\n\n".join(sections)
    if len(packed) > max_chars:
        packed = packed[: max_chars - 24].rstrip() + "\n... [recovery truncated]"
    return packed
