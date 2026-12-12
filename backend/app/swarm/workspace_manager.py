"""Safe parallel workspace isolation (git worktrees / snapshots) and diff-gated landing."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import shutil
import subprocess
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.context.scanner import DEFAULT_IGNORE_DIRS, DEFAULT_IGNORE_EXTENSIONS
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


def _snapshot_tree(root: Path) -> dict[str, str]:
    """Return {relative_posix_path: sha256} for all trackable workspace files."""
    hashes: dict[str, str] = {}
    if not root.exists():
        return hashes
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_COPY_DIRS for part in rel.parts):
            continue
        if p.suffix.lower() in SKIP_COPY_EXTS:
            continue
        try:
            hashes[rel.as_posix()] = _sha256_bytes(p.read_bytes())
        except OSError:
            continue
    return hashes


def _copy_workspace_tree(src: Path, dst: Path) -> None:
    """Copy workspace tree into isolated directory while skipping heavy/runtime directories."""
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        if any(part in SKIP_COPY_DIRS for part in rel.parts):
            continue
        if p.is_dir():
            (dst / rel).mkdir(parents=True, exist_ok=True)
            continue
        if p.suffix.lower() in SKIP_COPY_EXTS:
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(p, target)
        except OSError as exc:
            logger.debug("Skipping file copy %s: %s", rel, exc)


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

    def _capture_baseline(self, root: Path) -> tuple[dict[str, str], dict[str, str]]:
        hashes = _snapshot_tree(root)
        contents: dict[str, str] = {}
        for rel in hashes:
            p = root / rel
            try:
                if p.stat().st_size <= 256_000:
                    contents[rel] = p.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
        return hashes, contents

    def create_workspace(self, worker_name: str, mode: str = "branch") -> WorkspaceHandle:
        """Create an isolated workspace ('branch' or 'share') or return main ('inherit')."""
        norm_mode = (mode or "branch").strip().lower()
        if norm_mode not in {"inherit", "branch", "share"}:
            norm_mode = "branch"

        if norm_mode == "inherit":
            hashes, contents = self._capture_baseline(self.main_workspace)
            handle = WorkspaceHandle(
                worker_name=worker_name,
                mode="inherit",
                path=self.main_workspace,
                base_hashes=hashes,
                base_contents=contents,
            )
            self._handles[worker_name] = handle
            return handle

        target_dir = self.swarm_root / worker_name
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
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

        if not is_worktree:
            _copy_workspace_tree(self.main_workspace, target_dir)
            if norm_mode == "branch":
                branch_name = f"snapshot/{self.swarm_id[:8]}/{worker_name}"

        hashes, contents = self._capture_baseline(target_dir)
        handle = WorkspaceHandle(
            worker_name=worker_name,
            mode=norm_mode,
            path=target_dir,
            branch_name=branch_name,
            is_git_worktree=is_worktree,
            base_hashes=hashes,
            base_contents=contents,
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

            if base_h is None and curr_h is not None:
                op = OperationType.CREATE_FILE
                orig = ""
                prop = (handle.path / rel).read_text(encoding="utf-8", errors="replace")
            elif base_h is not None and curr_h is None:
                op = OperationType.DELETE_FILE
                orig = handle.base_contents.get(rel, "")
                prop = ""
            else:
                op = OperationType.EDIT_FILE
                orig = handle.base_contents.get(rel, "")
                prop = (handle.path / rel).read_text(encoding="utf-8", errors="replace")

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

            if ch.conflict:
                result.conflict_files.append(ch.relative_path)
                if mode == "turbo":
                    result.errors.append(
                        f"Skipped conflicting file '{ch.relative_path}' (modified in main workspace while worker ran)."
                    )
                    continue

            async def _apply_change(change: WorkspaceFileChange = ch, target: Path = dest_path):
                from app.schemas.approval import FileOperationResult

                if change.operation == OperationType.DELETE_FILE:
                    if target.exists():
                        target.unlink()
                    msg = f"Deleted {change.relative_path} (landed from {worker_name})"
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(change.proposed_content, encoding="utf-8")
                    msg = f"Applied {change.operation.value} to {change.relative_path} (landed from {worker_name})"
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

            conflict_note = " [CONFLICT: file also changed in main workspace]" if ch.conflict else ""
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

        if handle.path.exists():
            shutil.rmtree(handle.path, ignore_errors=True)

    def cleanup_all(self) -> None:
        for name in list(self._handles.keys()):
            self.cleanup_workspace(name)
        if self.swarm_root.exists():
            shutil.rmtree(self.swarm_root, ignore_errors=True)


def cleanup_stale_swarms(workspace_root: Path) -> int:
    """Remove orphaned swarm workspace directories left by an unexpected shutdown."""
    swarms_dir = workspace_root.resolve() / ".localforge" / "swarms"
    if not swarms_dir.exists():
        return 0
    removed = 0
    for child in list(swarms_dir.iterdir()):
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
            removed += 1
    return removed
