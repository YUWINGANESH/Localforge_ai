"""Safe parallel workspace isolation (git worktrees / snapshots) and diff-gated landing."""
from __future__ import annotations

import asyncio
import difflib
import hashlib
import logging
import os
import shutil
import stat
import subprocess
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.context.scanner import DEFAULT_IGNORE_DIRS, DEFAULT_IGNORE_EXTENSIONS, invalidate_workspace_cache
from app.schemas.approval import ApprovalRequest, OperationType
from app.security.approval_manager import ApprovalManager
from app.security.approval_policy import ApprovalMode, resolve_approval_mode, should_require_approval
from app.tools.diff_generator import generate_unified_diff

logger = logging.getLogger(__name__)

SKIP_COPY_DIRS = DEFAULT_IGNORE_DIRS | {".git", ".localforge", ".pytest_cache", ".ruff_cache", "node_modules", ".venv", "venv"}
SKIP_COPY_EXTS = DEFAULT_IGNORE_EXTENSIONS | {".db", ".db-wal", ".db-shm", ".sqlite"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_git_repo(root: Path) -> bool:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0 and proc.stdout.strip().lower() == "true"
    except Exception:
        return False


def _git_has_commits(root: Path) -> bool:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _is_link_or_junction(path: Path) -> bool:
    """Return True if path is a symlink or a Windows NTFS reparse point / directory junction."""
    try:
        if path.is_symlink() or os.path.islink(path):
            return True
        is_junction = getattr(os.path, "isjunction", None)
        if callable(is_junction) and is_junction(path):
            return True
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        return bool(attrs & reparse_flag)
    except OSError:
        return False


def _unlink_link_or_junction(path: Path) -> None:
    """Remove a symlink or directory junction without touching its target contents."""
    if os.name == "nt":
        try:
            if path.is_dir():
                os.rmdir(path)
                return
        except OSError:
            pass
        try:
            path.unlink(missing_ok=True)
            return
        except OSError:
            pass
        try:
            os.rmdir(path)
        except OSError:
            pass
    else:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _unlink_nested_links(root: Path) -> None:
    """Remove any nested symlinks or NTFS junctions inside root without traversing them."""
    if not root.exists() and not _is_link_or_junction(root):
        return
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            entry_path = Path(entry.path)
            if _is_link_or_junction(entry_path):
                _unlink_link_or_junction(entry_path)
            elif entry.is_dir(follow_symlinks=False):
                stack.append(entry_path)


def _safe_rmtree(root: Path) -> None:
    """Safely remove a directory tree, unlinking any junctions/symlinks first."""
    if _is_link_or_junction(root):
        _unlink_link_or_junction(root)
        return
    if not root.exists():
        return
    _unlink_nested_links(root)
    shutil.rmtree(root, ignore_errors=True)


def _link_directory(target: Path, link_path: Path) -> bool:
    """Link link_path -> target using an NTFS junction on Windows or symlink elsewhere."""
    if link_path.exists() or _is_link_or_junction(link_path):
        return False
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(link_path))
            return True
        except Exception as exc:
            # CPython's CreateJunction creates the empty directory before setting the reparse point;
            # remove any empty leftover directory if setting the junction failed.
            if link_path.exists() and not _is_link_or_junction(link_path):
                try:
                    os.rmdir(link_path)
                except OSError:
                    pass
            logger.debug("CreateJunction failed for %s -> %s: %s", link_path, target, exc)
    try:
        os.symlink(str(target), str(link_path), target_is_directory=True)
        return True
    except OSError as exc:
        logger.debug("Symlink failed for %s -> %s: %s", link_path, target, exc)
        return False


def _link_node_modules(src: Path, dst: Path) -> None:
    """Link node_modules directories from src into dst without copying or descending into them."""
    if not src.exists() or not dst.exists():
        return
    stack: list[Path] = [src]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            entry_path = Path(entry.path)
            if entry.name == "node_modules" and entry.is_dir(follow_symlinks=True):
                rel = entry_path.relative_to(src)
                _link_directory(entry_path.resolve(), dst / rel)
                continue
            if entry.name in SKIP_COPY_DIRS or _is_link_or_junction(entry_path):
                continue
            if entry.is_dir(follow_symlinks=False):
                stack.append(entry_path)


def _snapshot_tree(root: Path) -> dict[str, str]:
    """Return {relative_posix_path: sha256} for all trackable workspace files."""
    hashes: dict[str, str] = {}
    if not root.exists() or _is_link_or_junction(root):
        return hashes
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            entry_path = Path(entry.path)
            if _is_link_or_junction(entry_path):
                continue
            if entry.name in SKIP_COPY_DIRS:
                continue
            if entry.is_dir(follow_symlinks=False):
                stack.append(entry_path)
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            if entry_path.suffix.lower() in SKIP_COPY_EXTS:
                continue
            rel = entry_path.relative_to(root)
            try:
                hashes[rel.as_posix()] = _sha256_bytes(entry_path.read_bytes())
            except OSError:
                continue
    return hashes


def _copy_workspace_tree(src: Path, dst: Path) -> None:
    """Copy workspace tree into isolated directory while skipping heavy/runtime directories."""
    dst.mkdir(parents=True, exist_ok=True)
    if not src.exists() or _is_link_or_junction(src):
        return
    stack: list[Path] = [src]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            entry_path = Path(entry.path)
            rel = entry_path.relative_to(src)
            if entry.name == "node_modules" and entry.is_dir(follow_symlinks=True):
                _link_directory(entry_path.resolve(), dst / rel)
                continue
            if _is_link_or_junction(entry_path) or entry.name in SKIP_COPY_DIRS:
                continue
            if entry.is_dir(follow_symlinks=False):
                (dst / rel).mkdir(parents=True, exist_ok=True)
                stack.append(entry_path)
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            if entry_path.suffix.lower() in SKIP_COPY_EXTS:
                continue
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(entry_path, target)
            except OSError as exc:
                logger.debug("Skipping file copy %s: %s", rel, exc)


def _three_way_merge(base: str, main_curr: str, worker_prop: str) -> tuple[bool, str]:
    """Attempt an exact line-level 3-way merge; returns (ok, merged_text)."""
    if main_curr == base:
        return True, worker_prop
    if worker_prop == base or main_curr == worker_prop:
        return True, main_curr

    base_lines = base.splitlines(keepends=True)
    main_lines = main_curr.splitlines(keepends=True)
    work_lines = worker_prop.splitlines(keepends=True)

    main_hunks = [
        (i1, i2, main_lines[j1:j2])
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, base_lines, main_lines).get_opcodes()
        if tag != "equal"
    ]
    work_hunks = [
        (i1, i2, work_lines[j1:j2])
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, base_lines, work_lines).get_opcodes()
        if tag != "equal"
    ]

    # Detect overlapping or conflicting edits between main and worker hunks.
    dedup_work: list[tuple[int, int, list[str]]] = []
    for wb1, wb2, wrep in work_hunks:
        matched_identical = False
        for mb1, mb2, mrep in main_hunks:
            if (wb1, wb2, wrep) == (mb1, mb2, mrep):
                matched_identical = True
                break
            if wb1 == wb2 and mb1 == mb2 and wb1 == mb1:
                return False, ""
            if wb1 == wb2 and mb1 < wb1 < mb2:
                return False, ""
            if mb1 == mb2 and wb1 < mb1 < wb2:
                return False, ""
            if wb1 < wb2 and mb1 < mb2 and max(wb1, mb1) < min(wb2, mb2):
                return False, ""
        if not matched_identical:
            dedup_work.append((wb1, wb2, wrep))

    all_hunks = sorted(main_hunks + dedup_work, key=lambda h: (h[0], h[1]))
    out: list[str] = []
    cursor = 0
    for b1, b2, rep in all_hunks:
        if b1 < cursor:
            return False, ""
        out.extend(base_lines[cursor:b1])
        out.extend(rep)
        cursor = b2
    out.extend(base_lines[cursor:])
    return True, "".join(out)


def _read_utf8_text(path: Path) -> tuple[str | None, bool]:
    """Read a file strictly as UTF-8. Returns (text, is_binary_decode_error)."""
    try:
        return path.read_text(encoding="utf-8"), False
    except UnicodeDecodeError:
        return None, True
    except OSError:
        return None, False


def _is_temp_probe_file(rel_path: str) -> bool:
    """Identify temporary scratch/probe files created by workers that should not land in main."""
    p = Path(rel_path)
    return p.name.startswith(("_tmp_", "_probe_"))


@dataclass
class WorkspaceHandle:
    """Tracks an active swarm member's workspace and initial baseline."""

    worker_name: str
    mode: str  # "inherit" | "branch" | "share"
    path: Path
    branch_name: str | None = None
    is_git_worktree: bool = False
    base_hashes: dict[str, str] = field(default_factory=dict)
    base_contents: dict[str, str] = field(default_factory=dict)
    omitted_base_files: set[str] = field(default_factory=set)


@dataclass
class WorkspaceFileChange:
    """Represents one created, modified, or deleted file in a worker workspace."""

    relative_path: str
    operation: OperationType
    original_content: str
    proposed_content: str
    diff: str
    additions: int
    deletions: int
    conflict: bool = False
    base_hash: str | None = None
    main_hash: str | None = None
    stale_base_merged: bool = False
    conflict_reason: str = ""
    is_binary: bool = False


@dataclass
class LandResult:
    """Outcome of landing a worker's isolated workspace back into main workspace."""

    worker_name: str
    landed_files: list[str] = field(default_factory=list)
    rejected_files: list[str] = field(default_factory=list)
    conflict_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_name": self.worker_name,
            "landed_files": self.landed_files,
            "rejected_files": self.rejected_files,
            "conflict_files": self.conflict_files,
            "errors": self.errors,
        }


class SwarmWorkspaceManager:
    """Creates, diffs, lands, and cleans up isolated worker workspaces."""

    def __init__(self, main_workspace: Path, swarm_id: str):
        self.main_workspace = main_workspace.resolve()
        self.swarm_id = swarm_id
        self.swarm_root = self.main_workspace / ".localforge" / "swarms" / swarm_id
        self._handles: dict[str, WorkspaceHandle] = {}

    def get_handle(self, worker_name: str) -> WorkspaceHandle | None:
        return self._handles.get(worker_name)

    def _capture_baseline(self, root: Path) -> tuple[dict[str, str], dict[str, str], set[str]]:
        hashes = _snapshot_tree(root)
        contents: dict[str, str] = {}
        omitted: set[str] = set()
        for rel in hashes:
            p = root / rel
            try:
                if p.stat().st_size <= 256_000:
                    contents[rel] = p.read_text(encoding="utf-8")
                else:
                    omitted.add(rel)
            except (OSError, UnicodeDecodeError):
                omitted.add(rel)
        return hashes, contents, omitted

    def create_workspace(self, worker_name: str, mode: str = "branch") -> WorkspaceHandle:
        """Create an isolated workspace ('branch' or 'share') or return main ('inherit')."""
        norm_mode = (mode or "branch").strip().lower()
        if norm_mode not in {"inherit", "branch", "share"}:
            norm_mode = "branch"

        if norm_mode == "inherit":
            hashes, contents, omitted = self._capture_baseline(self.main_workspace)
            handle = WorkspaceHandle(
                worker_name=worker_name,
                mode="inherit",
                path=self.main_workspace,
                base_hashes=hashes,
                base_contents=contents,
                omitted_base_files=omitted,
            )
            self._handles[worker_name] = handle
            return handle

        target_dir = self.swarm_root / worker_name
        if target_dir.exists() or _is_link_or_junction(target_dir):
            _safe_rmtree(target_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)

        branch_name: str | None = None
        is_worktree = False

        # Try git worktree for clean git repos when mode == "branch"
        if norm_mode == "branch" and _is_git_repo(self.main_workspace) and _git_has_commits(self.main_workspace):
            dirty = subprocess.run(
                ["git", "-C", str(self.main_workspace), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            # Only use pure git worktree when working tree is clean; otherwise copy working tree snapshot
            if dirty.returncode == 0 and not dirty.stdout.strip():
                branch_name = f"swarm/{self.swarm_id[:8]}/{worker_name}"
                proc = subprocess.run(
                    ["git", "-C", str(self.main_workspace), "worktree", "add", "-b", branch_name, str(target_dir)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if proc.returncode == 0 and target_dir.exists():
                    is_worktree = True
                else:
                    branch_name = None

        if is_worktree:
            _link_node_modules(self.main_workspace, target_dir)
        else:
            _copy_workspace_tree(self.main_workspace, target_dir)
            if norm_mode == "branch":
                branch_name = f"snapshot/{self.swarm_id[:8]}/{worker_name}"

        hashes, contents, omitted = self._capture_baseline(target_dir)
        handle = WorkspaceHandle(
            worker_name=worker_name,
            mode=norm_mode,
            path=target_dir,
            branch_name=branch_name,
            is_git_worktree=is_worktree,
            base_hashes=hashes,
            base_contents=contents,
            omitted_base_files=omitted,
        )
        self._handles[worker_name] = handle
        return handle

    def diff_workspace(self, worker_name: str) -> list[WorkspaceFileChange]:
        """Compute all file creations, edits, and deletions made inside a worker's workspace."""
        handle = self._handles.get(worker_name)
        if not handle or handle.mode == "inherit":
            return []

        current_hashes = _snapshot_tree(handle.path)
        main_hashes = _snapshot_tree(self.main_workspace)
        all_paths = sorted(set(handle.base_hashes) | set(current_hashes))
        changes: list[WorkspaceFileChange] = []

        for rel in all_paths:
            base_h = handle.base_hashes.get(rel)
            curr_h = current_hashes.get(rel)
            if base_h == curr_h:
                continue

            main_h = main_hashes.get(rel)
            conflict = main_h != base_h
            stale_base_merged = False
            conflict_reason = ""
            is_binary = False
            is_omitted = rel in handle.omitted_base_files
            main_file = self.main_workspace / rel
            worker_file = handle.path / rel

            if base_h is None and curr_h is not None:
                op = OperationType.CREATE_FILE
                orig = ""
                prop_text, prop_bin = _read_utf8_text(worker_file)
                if prop_bin:
                    is_binary = True
                    prop = ""
                else:
                    prop = prop_text if prop_text is not None else ""
            elif base_h is not None and curr_h is None:
                op = OperationType.DELETE_FILE
                prop = ""
                if is_omitted:
                    if not conflict and main_file.is_file() and not _is_link_or_junction(main_file):
                        orig_text, orig_bin = _read_utf8_text(main_file)
                        if orig_bin:
                            is_binary = True
                            orig = ""
                        else:
                            orig = orig_text if orig_text is not None else ""
                    else:
                        orig = ""
                else:
                    orig = handle.base_contents.get(rel, "")
            else:
                op = OperationType.EDIT_FILE
                prop_text, prop_bin = _read_utf8_text(worker_file)
                if prop_bin:
                    is_binary = True
                    prop = ""
                else:
                    prop = prop_text if prop_text is not None else ""

                if is_omitted:
                    if not conflict and main_file.is_file() and not _is_link_or_junction(main_file):
                        orig_text, orig_bin = _read_utf8_text(main_file)
                        if orig_bin:
                            is_binary = True
                            orig = ""
                        else:
                            orig = orig_text if orig_text is not None else ""
                    else:
                        orig = ""
                else:
                    orig = handle.base_contents.get(rel, "")

            if conflict:
                if main_h == curr_h:
                    # Main workspace already matches worker's exact state.
                    continue
                main_curr_text: str | None = None
                main_curr_bin = False
                if main_file.is_file() and not _is_link_or_junction(main_file):
                    main_curr_text, main_curr_bin = _read_utf8_text(main_file)
                    if main_curr_bin:
                        is_binary = True

                if (
                    op == OperationType.EDIT_FILE
                    and not is_omitted
                    and not is_binary
                    and base_h is not None
                    and main_h is not None
                    and main_curr_text is not None
                ):
                    merged_ok, merged_text = _three_way_merge(orig, main_curr_text, prop)
                    if merged_ok:
                        conflict = False
                        stale_base_merged = True
                        orig = main_curr_text
                        prop = merged_text
                    else:
                        orig = main_curr_text
                        conflict_reason = (
                            f"stale base {base_h[:8]}: main workspace modified file to {main_h[:8]} "
                            "with overlapping changes"
                        )
                else:
                    if main_curr_text is not None and not is_binary:
                        orig = main_curr_text
                    base_desc = base_h[:8] if base_h else "none"
                    main_desc = main_h[:8] if main_h else "deleted"
                    if is_omitted and op == OperationType.EDIT_FILE and main_h is not None:
                        kind = "binary/non-UTF-8" if is_binary else "large/omitted-baseline"
                        conflict_reason = (
                            f"stale base {base_desc}: main workspace modified {kind} file to {main_desc}; "
                            "3-way merge skipped"
                        )
                    elif is_binary:
                        conflict_reason = (
                            f"stale base {base_desc}: main workspace binary/non-UTF-8 file state is {main_desc}"
                        )
                    else:
                        conflict_reason = (
                            f"stale base {base_desc}: main workspace state is {main_desc}"
                        )

            if is_binary:
                verb = (
                    "created"
                    if op == OperationType.CREATE_FILE
                    else "deleted" if op == OperationType.DELETE_FILE else "modified"
                )
                diff_text = f"--- a/{rel}\n+++ b/{rel}\nBinary/non-UTF-8 file {verb}: {rel}\n"
                additions, deletions = 0, 0
            else:
                diff_text, additions, deletions = generate_unified_diff(orig, prop, rel)

            changes.append(
                WorkspaceFileChange(
                    relative_path=rel,
                    operation=op,
                    original_content=orig,
                    proposed_content=prop,
                    diff=diff_text,
                    additions=additions,
                    deletions=deletions,
                    conflict=conflict,
                    base_hash=base_h,
                    main_hash=main_h,
                    stale_base_merged=stale_base_merged,
                    conflict_reason=conflict_reason,
                    is_binary=is_binary,
                )
            )
        return changes

    async def land_workspace(
        self,
        worker_name: str,
        approval_manager: ApprovalManager,
        *,
        auto_approve: bool = False,
        approval_mode: ApprovalMode | None = None,
        approval_notifier: Callable[[ApprovalRequest], Awaitable[None]] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> LandResult:
        """Integrate a worker's isolated file changes back into main_workspace with diff gates."""
        result = LandResult(worker_name=worker_name)
        handle = self._handles.get(worker_name)
        if not handle:
            result.errors.append(f"No workspace handle found for worker '{worker_name}'.")
            return result
        if handle.mode == "inherit":
            return result

        mode = resolve_approval_mode(approval_mode, auto_approve=auto_approve)
        changes = self.diff_workspace(worker_name)
        for ch in changes:
            dest_path = (self.main_workspace / ch.relative_path).resolve()
            if not dest_path.is_relative_to(self.main_workspace):
                result.errors.append(f"Path escape rejected: {ch.relative_path}")
                continue

            if ch.operation == OperationType.CREATE_FILE and _is_temp_probe_file(ch.relative_path):
                result.rejected_files.append(ch.relative_path)
                continue

            if ch.conflict:
                result.conflict_files.append(ch.relative_path)
                if mode == "turbo":
                    reason = f" ({ch.conflict_reason})" if ch.conflict_reason else " (modified in main workspace while worker ran)"
                    result.errors.append(
                        f"Skipped conflicting file '{ch.relative_path}'{reason}."
                    )
                    continue

            async def _apply_change(change: WorkspaceFileChange = ch, target: Path = dest_path):
                from app.schemas.approval import FileOperationResult

                if change.operation == OperationType.DELETE_FILE:
                    if target.exists():
                        target.unlink()
                    msg = f"Deleted {change.relative_path} (landed from {worker_name})"
                elif change.is_binary:
                    src_file = handle.path / change.relative_path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(src_file.read_bytes())
                    msg = f"Applied {change.operation.value} to binary file {change.relative_path} (landed from {worker_name})"
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(change.proposed_content, encoding="utf-8")
                    msg = f"Applied {change.operation.value} to {change.relative_path} (landed from {worker_name})"
                invalidate_workspace_cache(self.main_workspace)
                return FileOperationResult(
                    success=True,
                    operation=change.operation,
                    file_path=str(target),
                    relative_path=change.relative_path,
                    message=msg,
                    diff=change.diff,
                )

            needs_approval = should_require_approval(
                mode,
                ch.operation,
                tool_name="swarm_land",
                relative_path=ch.relative_path,
                isolated_workspace=False,
                is_conflict=ch.conflict,
            )
            if not needs_approval:
                await _apply_change()
                result.landed_files.append(ch.relative_path)
                continue

            conflict_note = (
                f" [CONFLICT: {ch.conflict_reason or 'file also changed in main workspace'}]"
                if ch.conflict
                else ""
            )
            req = approval_manager.create_request(
                operation=ch.operation,
                description=f"Swarm land from @{worker_name}: {ch.relative_path}{conflict_note}",
                file_path=str(dest_path),
                relative_path=ch.relative_path,
                diff=ch.diff,
                original_content=ch.original_content,
                proposed_content=ch.proposed_content,
                additions=ch.additions,
                deletions=ch.deletions,
                execution_callback=_apply_change,
            )
            if approval_notifier:
                await approval_notifier(req)

            decision = await approval_manager.wait_for_decision(
                req.id,
                timeout=300.0,
                cancel_event=cancel_event,
            )
            if decision.success:
                result.landed_files.append(ch.relative_path)
            else:
                result.rejected_files.append(ch.relative_path)

        return result

    def cleanup_workspace(self, worker_name: str) -> None:
        """Remove a worker's isolated directory or git worktree."""
        handle = self._handles.pop(worker_name, None)
        if not handle or handle.mode == "inherit":
            return

        if handle.path.exists():
            _unlink_nested_links(handle.path)

        if handle.is_git_worktree:
            try:
                subprocess.run(
                    ["git", "-C", str(self.main_workspace), "worktree", "remove", "--force", str(handle.path)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if handle.branch_name:
                    subprocess.run(
                        ["git", "-C", str(self.main_workspace), "branch", "-D", handle.branch_name],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
            except Exception as exc:
                logger.warning("Git worktree cleanup warning for %s: %s", worker_name, exc)

        _safe_rmtree(handle.path)

    def cleanup_all(self) -> None:
        for name in list(self._handles.keys()):
            self.cleanup_workspace(name)
        _safe_rmtree(self.swarm_root)


def cleanup_stale_swarms(workspace_root: Path) -> int:
    """Remove orphaned swarm workspace directories left by an unexpected shutdown."""
    swarms_dir = workspace_root.resolve() / ".localforge" / "swarms"
    if not swarms_dir.exists():
        return 0
    removed = 0
    for child in list(swarms_dir.iterdir()):
        if child.is_dir() or _is_link_or_junction(child):
            _safe_rmtree(child)
            removed += 1
    return removed
