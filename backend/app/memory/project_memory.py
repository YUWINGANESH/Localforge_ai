"""Level 2 (Task Memory), Level 3 (Project Memory), and Level 4 (Episodic Memory) persistence managers."""
import logging
import re
import uuid
from pathlib import Path
from typing import Any

from app.database.sqlite_store import SQLiteStore, get_sqlite_store
from app.schemas.agent import TaskPlan
from app.schemas.context import ProjectSummary

logger = logging.getLogger(__name__)

VALID_EPISODE_KINDS = frozenset({
    "verified_command",
    "error_fix",
    "file_hotspot",
    "convention",
    "swarm_outcome",
})

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "this", "that", "from", "into", "are",
    "was", "were", "can", "you", "your", "please", "have", "has", "not",
    "but", "all", "use", "using", "when", "what", "how", "why",
})

_PATH_TOKEN_RE = re.compile(r"[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]+")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")


def normalize_workspace_root(workspace_root: str | None) -> str:
    """Normalize workspace root path consistently across reads, writes, and API routes."""
    if not workspace_root:
        return ""
    stripped = str(workspace_root).strip()
    if not stripped or stripped == "*":
        return stripped
    return str(Path(stripped).resolve())


def _extract_query_signals(query: str) -> tuple[set[str], set[str]]:
    """Return (word_tokens, path_tokens) extracted deterministically from a query string."""
    if not query:
        return set(), set()
    lower = query.lower()
    path_tokens: set[str] = set()
    for match in _PATH_TOKEN_RE.findall(lower):
        norm = match.replace("\\", "/").lstrip("./")
        if norm:
            path_tokens.add(norm)
            basename = norm.rsplit("/", 1)[-1]
            if basename:
                path_tokens.add(basename)
                stem = basename.rsplit(".", 1)[0]
                if len(stem) >= 2:
                    path_tokens.add(stem)

    word_tokens = {
        tok for tok in _WORD_TOKEN_RE.findall(lower)
        if tok not in _STOPWORDS
    }
    return word_tokens, path_tokens


class MemoryService:
    """Manages persistent Task Memory (L2), Project Memory (L3), and Episodic Memory (L4)."""

    def __init__(self, store: SQLiteStore | None = None):
        self.store = store or SQLiteStore(":memory:")
        self._active_tasks: dict[str, dict[str, Any]] = {}

    # ---------------- Level 2: Task Memory ----------------

    def start_task(self, session_id: str, workspace_root: str, objective: str) -> str:
        """Create and persist a new task execution state."""
        ws = normalize_workspace_root(workspace_root)
        task_id = str(uuid.uuid4())
        state = {
            "task_id": task_id,
            "session_id": session_id,
            "workspace_root": ws,
            "objective": objective,
            "plan": None,
            "completed_steps": [],
            "failed_steps": [],
            "pending_tasks": [],
            "referenced_files": [],
            "status": "running",
        }
        self._active_tasks[task_id] = state
        self.store.upsert_task_memory(**state)
        return task_id

    def set_task_plan(self, task_id: str, plan: TaskPlan):
        state = self._active_tasks.get(task_id)
        if not state:
            return
        state["plan"] = plan.model_dump(mode="json")
        state["pending_tasks"] = list(plan.required_changes)
        self.store.upsert_task_memory(**state)

    def record_tool_step(
        self,
        task_id: str,
        step_desc: str,
        success: bool,
        referenced_file: str | None = None,
    ):
        state = self._active_tasks.get(task_id)
        if not state:
            return
        if success:
            state["completed_steps"].append(step_desc)
            if state["pending_tasks"]:
                state["pending_tasks"].pop(0)
        else:
            state["failed_steps"].append(step_desc)

        if referenced_file and referenced_file not in state["referenced_files"]:
            state["referenced_files"].append(referenced_file)

        self.store.upsert_task_memory(**state)

    def finish_task(self, task_id: str, status: str = "completed"):
        state = self._active_tasks.get(task_id)
        if not state:
            return
        state["status"] = status
        if status == "completed":
            state["pending_tasks"] = []
        self.store.upsert_task_memory(**state)

    def get_session_tasks(self, session_id: str) -> list[dict[str, Any]]:
        return self.store.get_tasks_for_session(session_id)

    def get_workspace_tasks(self, workspace_root: str, limit: int = 10) -> list[dict[str, Any]]:
        ws = normalize_workspace_root(workspace_root)
        return self.store.get_tasks_by_workspace(ws, limit=limit)

    def clear_workspace_tasks(self, workspace_root: str | None = None) -> int:
        if workspace_root is None or workspace_root == "*":
            self._active_tasks.clear()
            return self.store.delete_tasks_by_workspace(None)
        ws = normalize_workspace_root(workspace_root)
        for tid in [k for k, v in self._active_tasks.items() if v.get("workspace_root") == ws]:
            self._active_tasks.pop(tid, None)
        return self.store.delete_tasks_by_workspace(ws)

    # ---------------- Level 3: Project Memory ----------------

    def sync_project_summary(self, summary: ProjectSummary):
        """Update persisted project structure, frameworks, and dependencies without storing file bodies."""
        ws = normalize_workspace_root(summary.workspace_root)
        existing = self.store.get_project_memory(ws) or {}
        dep_names = [d.name for d in summary.dependencies[:30]]

        self.store.upsert_project_memory(
            workspace_root=ws,
            structure_summary=summary.structure_tree[:2000],
            frameworks=summary.frameworks,
            dependencies=dep_names,
            conventions=existing.get("conventions", []),
            architectural_decisions=existing.get("architectural_decisions", []),
            completed_tasks=existing.get("completed_tasks", []),
        )

    def add_project_convention(self, workspace_root: str, convention: str):
        ws = normalize_workspace_root(workspace_root)
        existing = self.store.get_project_memory(ws) or {}
        conventions = existing.get("conventions", [])
        if convention not in conventions:
            conventions.append(convention)
        self.store.upsert_project_memory(
            workspace_root=ws,
            structure_summary=existing.get("structure_summary", ""),
            frameworks=existing.get("frameworks", []),
            dependencies=existing.get("dependencies", []),
            conventions=conventions[-20:],
            architectural_decisions=existing.get("architectural_decisions", []),
            completed_tasks=existing.get("completed_tasks", []),
        )

    def add_architectural_decision(self, workspace_root: str, decision: str):
        ws = normalize_workspace_root(workspace_root)
        existing = self.store.get_project_memory(ws) or {}
        decisions = existing.get("architectural_decisions", [])
        if decision not in decisions:
            decisions.append(decision)
        self.store.upsert_project_memory(
            workspace_root=ws,
            structure_summary=existing.get("structure_summary", ""),
            frameworks=existing.get("frameworks", []),
            dependencies=existing.get("dependencies", []),
            conventions=existing.get("conventions", []),
            architectural_decisions=decisions[-20:],
            completed_tasks=existing.get("completed_tasks", []),
        )

    def record_completed_task(self, workspace_root: str, task_summary: str):
        ws = normalize_workspace_root(workspace_root)
        existing = self.store.get_project_memory(ws) or {}
        tasks = existing.get("completed_tasks", [])
        tasks.append(task_summary[:300])
        self.store.upsert_project_memory(
            workspace_root=ws,
            structure_summary=existing.get("structure_summary", ""),
            frameworks=existing.get("frameworks", []),
            dependencies=existing.get("dependencies", []),
            conventions=existing.get("conventions", []),
            architectural_decisions=existing.get("architectural_decisions", []),
            completed_tasks=tasks[-15:],
        )

    def get_project_memory(self, workspace_root: str) -> dict[str, Any] | None:
        ws = normalize_workspace_root(workspace_root)
        return self.store.get_project_memory(ws)

    def clear_project_memory(self, workspace_root: str | None = None):
        if workspace_root is None or workspace_root == "*":
            self.store.clear_project_memory(None)
            return
        ws = normalize_workspace_root(workspace_root)
        self.store.clear_project_memory(ws)

    # ---------------- Level 4: Episodic Memory ----------------

    def record_episode(
        self,
        workspace_root: str,
        kind: str,
        title: str,
        detail: str,
        tags: list[str] | None = None,
        file_paths: list[str] | None = None,
        source_swarm_id: str | None = None,
        confidence: float = 1.0,
    ) -> dict[str, Any]:
        """Persist or deduplicate-update an episodic lesson for the workspace."""
        ws = normalize_workspace_root(workspace_root)
        clean_kind = (kind or "convention").strip().lower()
        clean_title = (title or "Untitled episode").strip()[:200]
        clean_detail = (detail or "").strip()[:1500]
        return self.store.upsert_episode(
            episode_id=str(uuid.uuid4()),
            workspace_root=ws,
            kind=clean_kind,
            title=clean_title,
            detail=clean_detail,
            tags=tags,
            file_paths=file_paths,
            source_swarm_id=source_swarm_id,
            confidence=max(0.0, min(1.0, float(confidence))),
        )

    def get_episodes(
        self,
        workspace_root: str | None = None,
        kind: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        ws = normalize_workspace_root(workspace_root) if workspace_root and workspace_root != "*" else None
        return self.store.query_episodes(workspace_root=ws, kind=kind, limit=limit)

    def delete_episodes(
        self,
        workspace_root: str | None = None,
        episode_id: str | None = None,
    ) -> int:
        if episode_id:
            return self.store.delete_episodes(episode_id=episode_id)
        if workspace_root is None or workspace_root == "*":
            return self.store.delete_episodes(workspace_root=None)
        ws = normalize_workspace_root(workspace_root)
        return self.store.delete_episodes(workspace_root=ws)

    def _score_candidate(
        self,
        *,
        word_tokens: set[str],
        path_tokens: set[str],
        title: str,
        detail: str,
        tags: list[str],
        file_paths: list[str],
        base_score: float,
        hit_count: int = 1,
        confidence: float = 1.0,
        recency_rank: int = 0,
    ) -> float:
        score = base_score
        score += min(3.0, max(0, hit_count - 1) * 0.5)
        score += max(0.0, min(1.0, confidence)) * 0.5
        score += max(0.0, 1.0 - 0.04 * recency_rank)

        if not word_tokens and not path_tokens:
            return round(score, 4)

        title_l = title.lower()
        detail_l = detail.lower()
        tags_l = " ".join(t.lower() for t in tags)
        paths_l = [p.lower().replace("\\", "/") for p in file_paths]

        for pt in path_tokens:
            if any(pt == fp or fp.endswith("/" + pt) or pt in fp for fp in paths_l):
                score += 6.0
            elif pt in title_l or pt in detail_l:
                score += 3.5

        for wt in word_tokens:
            if wt in title_l:
                score += 2.5
            if wt in tags_l:
                score += 2.0
            if wt in detail_l:
                score += 1.0

        return round(score, 4)

    def query_relevant_memory(
        self,
        workspace_root: str,
        query: str = "",
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Rank relevant memory items across episodic_memory, project_memory, and recent task_memory."""
        ws = normalize_workspace_root(workspace_root)
        word_tokens, path_tokens = _extract_query_signals(query)

        kind_weights = {
            "verified_command": 2.5,
            "error_fix": 2.4,
            "convention": 2.2,
            "file_hotspot": 2.1,
            "swarm_outcome": 2.0,
        }

        candidates: list[dict[str, Any]] = []

        # 1. Episodic memory
        episodes = self.store.query_episodes(workspace_root=ws, limit=100)
        for idx, ep in enumerate(episodes):
            base = kind_weights.get(ep["kind"], 1.2)
            score = self._score_candidate(
                word_tokens=word_tokens,
                path_tokens=path_tokens,
                title=ep["title"],
                detail=ep["detail"],
                tags=ep.get("tags", []),
                file_paths=ep.get("file_paths", []),
                base_score=base,
                hit_count=ep.get("hit_count", 1),
                confidence=ep.get("confidence", 1.0),
                recency_rank=idx,
            )
            candidates.append({
                "source": "episodic_memory",
                "id": ep["id"],
                "kind": ep["kind"],
                "title": ep["title"],
                "detail": ep["detail"],
                "tags": ep.get("tags", []),
                "file_paths": ep.get("file_paths", []),
                "hit_count": ep.get("hit_count", 1),
                "confidence": ep.get("confidence", 1.0),
                "updated_at": ep["updated_at"],
                "score": score,
            })

        # 2. Project memory
        proj = self.store.get_project_memory(ws)
        if proj:
            proj_updated = proj.get("updated_at", "")
            for idx, conv in enumerate(proj.get("conventions", [])):
                score = self._score_candidate(
                    word_tokens=word_tokens,
                    path_tokens=path_tokens,
                    title=conv,
                    detail=conv,
                    tags=["convention"],
                    file_paths=[],
                    base_score=1.7,
                    recency_rank=idx,
                )
                candidates.append({
                    "source": "project_memory",
                    "kind": "convention",
                    "title": conv[:100],
                    "detail": conv,
                    "tags": ["convention"],
                    "file_paths": [],
                    "hit_count": 1,
                    "confidence": 1.0,
                    "updated_at": proj_updated,
                    "score": score,
                })
            for idx, dec in enumerate(proj.get("architectural_decisions", [])):
                score = self._score_candidate(
                    word_tokens=word_tokens,
                    path_tokens=path_tokens,
                    title=dec,
                    detail=dec,
                    tags=["decision"],
                    file_paths=[],
                    base_score=1.6,
                    recency_rank=idx,
                )
                candidates.append({
                    "source": "project_memory",
                    "kind": "decision",
                    "title": dec[:100],
                    "detail": dec,
                    "tags": ["decision"],
                    "file_paths": [],
                    "hit_count": 1,
                    "confidence": 1.0,
                    "updated_at": proj_updated,
                    "score": score,
                })
            for idx, task_txt in enumerate(reversed(proj.get("completed_tasks", []))):
                score = self._score_candidate(
                    word_tokens=word_tokens,
                    path_tokens=path_tokens,
                    title=task_txt,
                    detail=task_txt,
                    tags=["completed_task"],
                    file_paths=[],
                    base_score=1.15,
                    recency_rank=idx,
                )
                candidates.append({
                    "source": "project_memory",
                    "kind": "completed_task",
                    "title": task_txt[:100],
                    "detail": task_txt,
                    "tags": ["completed_task"],
                    "file_paths": [],
                    "hit_count": 1,
                    "confidence": 1.0,
                    "updated_at": proj_updated,
                    "score": score,
                })

        # 3. Recent task memory
        tasks = self.store.get_tasks_by_workspace(ws, limit=15)
        for idx, t in enumerate(tasks):
            ref_files = t.get("referenced_files", [])
            done_steps = t.get("completed_steps", [])
            detail = f"status={t['status']}; steps={len(done_steps)}"
            if ref_files:
                detail += f"; files={', '.join(ref_files[:5])}"
            score = self._score_candidate(
                word_tokens=word_tokens,
                path_tokens=path_tokens,
                title=t["objective"],
                detail=detail,
                tags=[t["status"]],
                file_paths=ref_files,
                base_score=0.9,
                recency_rank=idx,
            )
            candidates.append({
                "source": "task_memory",
                "id": t["task_id"],
                "kind": "task",
                "title": t["objective"][:100],
                "detail": detail,
                "tags": [t["status"]],
                "file_paths": ref_files,
                "hit_count": 1,
                "confidence": 1.0,
                "updated_at": t["updated_at"],
                "score": score,
            })

        candidates.sort(
            key=lambda c: (-float(c["score"]), str(c.get("updated_at") or ""), str(c["title"])),
        )
        return candidates[:max(1, limit)]

    def get_compact_prompt_memory(
        self,
        workspace_root: str,
        query: str = "",
        max_chars: int = 1200,
    ) -> str:
        """Return a concise, query-ranked project & episodic memory snippet capped near max_chars."""
        ws = normalize_workspace_root(workspace_root)
        mem = self.get_project_memory(ws)
        episodes = self.store.query_episodes(workspace_root=ws, limit=60)
        tasks = self.store.get_tasks_by_workspace(ws, limit=5)
        if not mem and not episodes and not tasks:
            return ""

        word_tokens, path_tokens = _extract_query_signals(query)

        def _rank(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            scored: list[tuple[float, dict[str, Any]]] = []
            for idx, ep in enumerate(items):
                s = self._score_candidate(
                    word_tokens=word_tokens,
                    path_tokens=path_tokens,
                    title=ep["title"],
                    detail=ep["detail"],
                    tags=ep.get("tags", []),
                    file_paths=ep.get("file_paths", []),
                    base_score=1.5,
                    hit_count=ep.get("hit_count", 1),
                    confidence=ep.get("confidence", 1.0),
                    recency_rank=idx,
                )
                scored.append((s, ep))
            scored.sort(key=lambda pair: (-pair[0], pair[1]["updated_at"], pair[1]["title"]))
            return [pair[1] for pair in scored]

        lines: list[str] = []
        raw_sections: list[tuple[str, list[str], str]] = []

        # Conventions (project_memory + episodic convention)
        conventions: list[str] = list((mem or {}).get("conventions", [])[:5])
        for ep in _rank([e for e in episodes if e["kind"] == "convention"])[:3]:
            entry = ep["detail"] or ep["title"]
            if entry and entry not in conventions:
                conventions.append(entry)
        if conventions:
            raw_sections.append(("Conventions: ", [c[:120] for c in conventions[:5]], "; "))

        # Architectural Decisions
        decisions = (mem or {}).get("architectural_decisions", [])[:5]
        if decisions:
            raw_sections.append(("Decisions: ", [d[:120] for d in decisions], "; "))

        # Verified Commands
        cmd_eps = _rank([e for e in episodes if e["kind"] == "verified_command"])[:4]
        if cmd_eps:
            cmds = [f"{e['title']} ({e['detail'][:80]})" if e["detail"] else e["title"] for e in cmd_eps]
            raw_sections.append(("Verified Commands: ", cmds, "; "))

        # File Hotspots
        hotspot_eps = _rank([e for e in episodes if e["kind"] == "file_hotspot"])[:4]
        if hotspot_eps:
            spots = [f"{e['title']}: {e['detail'][:80]}" if e["detail"] else e["title"] for e in hotspot_eps]
            raw_sections.append(("File Hotspots: ", spots, "; "))

        # Relevant Fixes & Outcomes
        fix_and_outcome_eps = _rank([
            e for e in episodes if e["kind"] in {"error_fix", "swarm_outcome"}
        ])[:4]
        outcome_items: list[str] = [
            f"[{e['kind']}] {e['title']}: {e['detail'][:100]}" for e in fix_and_outcome_eps
        ]
        completed_tasks = (mem or {}).get("completed_tasks", [])
        if completed_tasks:
            outcome_items.extend(t[:120] for t in completed_tasks[-3:])
        elif tasks and not fix_and_outcome_eps:
            for t in tasks[:2]:
                if t.get("status") == "completed":
                    outcome_items.append(f"Task: {t['objective'][:100]}")

        if outcome_items:
            raw_sections.append(("Recent Fixes & Outcomes: ", outcome_items[:4], " | "))

        if not raw_sections:
            return ""

        # Distribute character budget across non-empty sections so early verbose sections
        # never starve later sections while shorter sections leave headroom for others.
        cap = max(120, max_chars)
        num_sections = len(raw_sections)
        min_reserve_per_section = min(180, cap // num_sections)
        remaining_cap = cap
        for idx, (prefix, items, sep) in enumerate(raw_sections):
            reserved_later = (num_sections - 1 - idx) * min_reserve_per_section
            section_budget = max(80, remaining_cap - reserved_later)
            chosen: list[str] = []
            for item in items:
                candidate = prefix + sep.join(chosen + [item])
                if len(candidate) <= section_budget or not chosen:
                    if len(candidate) > section_budget and not chosen:
                        avail = max(24, section_budget - len(prefix) - 3)
                        chosen.append(item[:avail].rstrip() + "...")
                        break
                    chosen.append(item)
                else:
                    break
            rendered = prefix + sep.join(chosen)
            lines.append(rendered)
            remaining_cap -= len(rendered) + (1 if idx > 0 else 0)

        # Enforce strict max_chars cap
        result_lines: list[str] = []
        used = 0
        for line in lines:
            sep_len = 1 if result_lines else 0
            remaining = cap - used - sep_len
            if remaining <= 0:
                break
            if len(line) <= remaining:
                result_lines.append(line)
                used += sep_len + len(line)
            else:
                if remaining > 20:
                    result_lines.append(line[: remaining - 3].rstrip() + "...")
                break

        return "\n".join(result_lines)

    def clear_all_workspace_memory(self, workspace_root: str | None = None) -> dict[str, int]:
        """Clear project, episodic, and task memory for a workspace (or all workspaces)."""
        self.clear_project_memory(workspace_root)
        deleted_episodes = self.delete_episodes(workspace_root=workspace_root)
        deleted_tasks = self.clear_workspace_tasks(workspace_root=workspace_root)
        return {
            "deleted_episodes": deleted_episodes,
            "deleted_tasks": deleted_tasks,
        }


_global_memory_service: MemoryService | None = None


def get_memory_service() -> MemoryService:
    """Singleton getter for MemoryService backed by SQLiteStore."""
    global _global_memory_service
    if _global_memory_service is None:
        _global_memory_service = MemoryService(store=get_sqlite_store())
    return _global_memory_service
