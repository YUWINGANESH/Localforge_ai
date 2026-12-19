"""Constructs compact, relevance-filtered context for local LLM inference."""
import logging
import re
from pathlib import Path

from app.context.file_reader import SafeFileReader
from app.context.scanner import get_cached_project_summary
from app.context.search import CodeSearchEngine
from app.schemas.context import CompactContextResponse, ProjectSummary

logger = logging.getLogger(__name__)


class CompactContextBuilder:
    """Builds compact context blocks within tight token budgets (e.g. 4096 tokens total)."""

    def __init__(self, workspace_root: Path, cache_ttl_seconds: float = 20.0):
        self.workspace_root = workspace_root.resolve()
        self.search_engine = CodeSearchEngine(self.workspace_root)
        self.file_reader = SafeFileReader(self.workspace_root)
        self.cache_ttl_seconds = cache_ttl_seconds

    def get_summary(self, force_refresh: bool = False) -> ProjectSummary:
        """Get or refresh workspace project summary (shared TTL cache across requests)."""
        return get_cached_project_summary(self.workspace_root, self.cache_ttl_seconds, force_refresh)

    def build_context(
        self,
        user_query: str,
        max_tokens: int = 2000,
    ) -> CompactContextResponse:
        """
        Build compact context for the user query respecting token budget.
        (Approx 1 token ~= 4 characters).
        """
        max_chars = max(0, max_tokens * 4)
        min_viable_slice = 400
        truncation_marker = "\n... [truncated]\n"
        summary = self.get_summary()

        sections: list[str] = []
        referenced_files: set[str] = set()
        current_chars = 0

        def _append_section(text: str, *, allow_truncate: bool = True) -> bool:
            nonlocal current_chars
            if not text or max_chars <= 0:
                return False
            join_cost = 1 if sections else 0
            available = max_chars - current_chars - join_cost
            if available <= 0:
                return False
            if len(text) <= available:
                sections.append(text)
                current_chars += join_cost + len(text)
                return True
            if not allow_truncate or available < min_viable_slice:
                return False
            keep = available - len(truncation_marker)
            if keep <= 0:
                return False
            clipped = text[:keep]
            last_nl = clipped.rfind("\n")
            if last_nl >= keep // 2:
                clipped = clipped[:last_nl]
            clipped = clipped.rstrip() + truncation_marker
            if len(clipped) > available:
                clipped = text[:keep].rstrip() + truncation_marker
            if len(clipped) > available:
                clipped = text[:available]
            sections.append(clipped)
            current_chars += join_cost + len(clipped)
            return True

        # 1. Project High-Level Overview
        lang_str = ", ".join(f"{k} ({v})" for k, v in list(summary.languages.items())[:5]) or "Unknown"
        fw_str = ", ".join(summary.frameworks) or "None detected"
        entry_str = ", ".join(summary.entry_points[:4]) or "None detected"

        overview = (
            "=== WORKSPACE OVERVIEW ===\n"
            f"Languages: {lang_str}\n"
            f"Frameworks/Libraries: {fw_str}\n"
            f"Entry Points: {entry_str}\n"
            f"Total Files: {summary.total_files_scanned}\n"
        )
        if len(overview) <= max_chars:
            _append_section(overview, allow_truncate=False)
        elif max_chars > 0:
            sections.append(overview[:max_chars])
            current_chars = len(sections[0])

        # 2. Extract and prioritize explicitly mentioned file references in user query
        # Matches patterns like foo.py, app/main.ts, etc.
        raw_candidates = re.findall(r"[\w\./\\-]+\.[a-zA-Z0-9]+", user_query)
        resolved_candidates: list[str] = []
        seen_resolved: set[Path] = set()
        for candidate in raw_candidates:
            clean_cand = candidate.strip(".,;:()[]\"'")
            if not clean_cand:
                continue
            try:
                resolved = self.file_reader.resolve_safe_path(clean_cand)
                if resolved.exists() and resolved.is_file() and resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    resolved_candidates.append(clean_cand)
            except Exception:
                continue

        for idx, clean_cand in enumerate(resolved_candidates):
            remaining_count = len(resolved_candidates) - idx
            join_cost = 1 if sections else 0
            available = max_chars - current_chars - join_cost
            if available < min_viable_slice:
                break
            try:
                res = self.file_reader.read_file(clean_cand, start_line=1, end_line=100)
                snippet = f"=== FILE: {res.relative_path} (Lines {res.start_line}-{res.end_line}) ===\n{res.content}\n"
                if remaining_count > 1 and len(snippet) > available // remaining_count:
                    per_file_budget = max(min_viable_slice, available // remaining_count)
                    keep = per_file_budget - len(truncation_marker)
                    if keep > 0 and len(snippet) > per_file_budget:
                        clipped = snippet[:keep]
                        last_nl = clipped.rfind("\n")
                        if last_nl >= keep // 2:
                            clipped = clipped[:last_nl]
                        snippet = clipped.rstrip() + truncation_marker
                if _append_section(snippet, allow_truncate=True):
                    referenced_files.add(res.relative_path)
            except Exception:
                continue

        # 3. Compact file listing so questions about the project can be answered
        #    directly instead of falling back to "I can't see your files".
        if summary.structure_tree:
            tree_snippet = f"=== PROJECT FILES ===\n{summary.structure_tree}\n"
            _append_section(tree_snippet, allow_truncate=True)

        # 4. If space permits, search for keywords from user query
        if current_chars < max_chars - 500:
            words = [w for w in re.findall(r"[a-zA-Z_]\w{3,}", user_query) if w.lower() not in {"what", "how", "make", "create", "build", "this", "that", "code", "file", "test"}]
            if words:
                keyword = words[0]
                search_res = self.search_engine.search(query=keyword, search_type="text", max_results=5)
                for file_res in search_res.results:
                    if file_res.relative_path in referenced_files:
                        continue
                    if not file_res.matches:
                        continue

                    match_lines = [f"  L{m.line_number}: {m.line_content}" for m in file_res.matches[:4]]
                    snippet = f"=== RELEVANT MATCHES IN {file_res.relative_path} ===\n" + "\n".join(match_lines) + "\n"
                    if _append_section(snippet, allow_truncate=False):
                        referenced_files.add(file_res.relative_path)

        final_context = "\n".join(sections)
        if len(final_context) > max_chars:
            final_context = final_context[:max_chars]
        estimated_tokens = len(final_context) // 4

        return CompactContextResponse(
            context_text=final_context,
            estimated_tokens=estimated_tokens,
            referenced_files=sorted(list(referenced_files)),
            project_summary=summary,
        )
