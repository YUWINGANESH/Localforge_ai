"""Turn-based worker phase state machine for SwarmCoordinator (R1)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class WorkerPhase(StrEnum):
    """Execution lifecycle phases for a swarm worker."""

    EXPLORE = "EXPLORE"
    EDIT = "EDIT"
    VERIFY = "VERIFY"
    FIX = "FIX"
    DONE = "DONE"
    ABORTED = "ABORTED"


@dataclass(frozen=True)
class TurnOutcome:
    """Aggregated outcome of all tool calls executed in a single LLM turn."""

    has_mutation: bool = False
    has_check: bool = False
    check_failed: bool = False
    has_board_post: bool = False
    novel_read_units: int = 0
    all_failed_identical: bool = False
    has_wait_only: bool = False


@dataclass(frozen=True)
class PhaseStepResult:
    """Result returned after evaluating one turn in WorkerPhaseTracker."""

    previous_phase: WorkerPhase
    new_phase: WorkerPhase
    phase_changed: bool
    nudge_message: str = ""
    abort_reason: str = ""


@dataclass
class WorkerPhaseTracker:
    """Tracks per-turn worker phase transitions, read-turn budgets, and stall/loop guards."""

    role: str = "Worker"
    explore_read_turn_budget: int = 6
    fix_explore_turns: int = 4
    verify_read_turn_budget: int = 10
    phase: WorkerPhase = field(init=False)
    read_turns_in_phase: int = 0
    no_progress_turns: int = 0
    warning_count: int = 0
    consecutive_identical_failed_sigs: int = 0
    last_failed_turn_sigs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        role_low = (self.role or "").lower()
        if "verif" in role_low or "review" in role_low:
            self.phase = WorkerPhase.VERIFY
        else:
            self.phase = WorkerPhase.EXPLORE

    def _current_read_budget(self) -> int:
        if self.phase == WorkerPhase.FIX:
            return max(1, self.fix_explore_turns)
        if self.phase == WorkerPhase.VERIFY:
            return max(1, self.verify_read_turn_budget)
        return max(1, self.explore_read_turn_budget)

    def record_turn(
        self,
        outcome: TurnOutcome,
        *,
        failed_sigs: tuple[str, ...] = (),
    ) -> PhaseStepResult:
        """Evaluate a completed turn and return transition, nudge, or abort guidance."""
        prev_phase = self.phase
        if prev_phase in {WorkerPhase.DONE, WorkerPhase.ABORTED}:
            return PhaseStepResult(previous_phase=prev_phase, new_phase=prev_phase, phase_changed=False)

        nudge_message = ""
        abort_reason = ""

        # Track consecutive identical failing turns (signature loop detector).
        if outcome.all_failed_identical:
            self.consecutive_identical_failed_sigs += 1
            if failed_sigs:
                self.last_failed_turn_sigs = failed_sigs
        elif failed_sigs:
            if failed_sigs == self.last_failed_turn_sigs:
                self.consecutive_identical_failed_sigs += 1
            else:
                self.consecutive_identical_failed_sigs = 1
                self.last_failed_turn_sigs = failed_sigs
        else:
            self.consecutive_identical_failed_sigs = 0
            self.last_failed_turn_sigs = ()

        if outcome.has_check:
            self.phase = WorkerPhase.FIX if outcome.check_failed else WorkerPhase.VERIFY
            self.no_progress_turns = 0
            self.warning_count = 0
            self.read_turns_in_phase = 0
        elif outcome.has_mutation:
            self.phase = WorkerPhase.EDIT
            self.no_progress_turns = 0
            self.warning_count = 0
            self.read_turns_in_phase = 0
        elif outcome.has_board_post:
            self.no_progress_turns = 0
            self.warning_count = 0
        elif outcome.novel_read_units > 0:
            self.no_progress_turns = 0
            self.warning_count = 0
            self.read_turns_in_phase += 1
            # Phase budgets guide planning. Fresh evidence never consumes stall warnings.
            if self.read_turns_in_phase == self._current_read_budget() + 1:
                nudge_message = (
                    f"{self.phase.value} checkpoint: summarize the evidence and move to edits "
                    "or verification when ready. Continue targeted reads if needed."
                )
        elif outcome.has_wait_only:
            pass
        else:
            # Zero novel reads, zero mutations, zero checks, zero board posts -> no-progress turn.
            self.no_progress_turns += 1
            self.warning_count += 1
            nudge_message = (
                "No new information gained (re-read cached content / repeated query). "
                "Use `start_line=N` / `read_symbol`, edit target files, or post status on the board."
            )

        if self.consecutive_identical_failed_sigs >= 3:
            abort_reason = (
                f"Aborted after {self.consecutive_identical_failed_sigs} consecutive turns "
                "repeating identical failing tool signatures."
            )
            self.phase = WorkerPhase.ABORTED
        elif self.warning_count >= 3:
            abort_reason = (
                f"Aborted after {self.warning_count} warnings across separate turns without progress "
                f"in phase {self.phase.value}."
            )
            self.phase = WorkerPhase.ABORTED

        return PhaseStepResult(
            previous_phase=prev_phase,
            new_phase=self.phase,
            phase_changed=self.phase != prev_phase,
            nudge_message=nudge_message,
            abort_reason=abort_reason,
        )

    def mark_done(self) -> tuple[WorkerPhase, WorkerPhase]:
        """Transition worker tracker to DONE."""
        prev = self.phase
        self.phase = WorkerPhase.DONE
        return prev, self.phase

    def mark_aborted(self) -> tuple[WorkerPhase, WorkerPhase]:
        """Transition worker tracker to ABORTED."""
        prev = self.phase
        self.phase = WorkerPhase.ABORTED
        return prev, self.phase

    def reset_on_wakeup(self) -> None:
        """Reset stall/warning counters when revived by a coordinator @mention wakeup."""
        self.no_progress_turns = 0
        self.warning_count = 0
        self.consecutive_identical_failed_sigs = 0
        self.last_failed_turn_sigs = ()
        self.read_turns_in_phase = 0
        if self.phase in {WorkerPhase.DONE, WorkerPhase.ABORTED}:
            role_low = (self.role or "").lower()
            self.phase = WorkerPhase.VERIFY if ("verif" in role_low or "review" in role_low) else WorkerPhase.EXPLORE
