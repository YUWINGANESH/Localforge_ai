"""Concurrency guards for single-agent turns and parallel swarm worker execution."""
import asyncio

# Single-agent lock used for non-swarm /api/assistant and /api/agent/run turns
# when running locally or protecting the main workspace from overlapping edits.
active_task_lock = asyncio.Lock()


class SwarmConcurrencyManager:
    """Bounded concurrency manager allowing parallel API-backed swarm workers."""

    def __init__(self, max_concurrent_workers: int = 4):
        self._max_workers = max(1, max_concurrent_workers)
        self._semaphore = asyncio.Semaphore(self._max_workers)
        self._active_swarms: set[str] = set()

    def configure(self, max_concurrent_workers: int) -> None:
        target = max(1, max_concurrent_workers)
        if target != self._max_workers:
            self._max_workers = target
            self._semaphore = asyncio.Semaphore(target)

    def register_swarm(self, swarm_id: str) -> None:
        self._active_swarms.add(swarm_id)

    def unregister_swarm(self, swarm_id: str) -> None:
        self._active_swarms.discard(swarm_id)

    @property
    def active_swarm_count(self) -> int:
        return len(self._active_swarms)

    @property
    def semaphore(self) -> asyncio.Semaphore:
        return self._semaphore


swarm_concurrency = SwarmConcurrencyManager()
