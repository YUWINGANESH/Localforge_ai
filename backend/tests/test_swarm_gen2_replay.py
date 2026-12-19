"""Deterministic Gen2 replayed swarm verification (and opt-in @pytest.mark.live smoke test)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from app.config.settings import Settings
from app.database.sqlite_store import SQLiteStore
from app.llm.base import StreamDelta, TokenUsage
from app.llm.router import LLMRouter
from app.memory.session_manager import SessionManager
from app.security.approval_manager import ApprovalManager
from app.swarm import SwarmBoard, SwarmCoordinator

logger = logging.getLogger(__name__)

_ENV_SETTINGS = Settings()
HAS_LIVE_API_KEY = bool(
    _ENV_SETTINGS.deepseek_api_key.strip()
    or _ENV_SETTINGS.openrouter_api_key.strip()
    or _ENV_SETTINGS.gemini_api_key.strip()
)


def _parse_sse(chunks: list[str]) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for raw in "".join(chunks).strip().split("\n\n"):
        if not raw.strip():
            continue
        ev_type = ""
        payload: dict[str, Any] = {}
        for line in raw.splitlines():
            if line.startswith("event:"):
                ev_type = line[6:].strip()
            elif line.startswith("data:"):
                payload = json.loads(line[5:].strip())
        if ev_type:
            events.append((ev_type, payload))
    return events


class _Gen2ReplayRouter(LLMRouter):
    """Deterministic scripted router reproducing swarm_e82e9f769d patterns end-to-end."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.worker_steps: dict[str, int] = {}
        self.search_observations: list[str] = []
        self.create_existing_observations: list[str] = []
        self.kill_blocked_observations: list[str] = []
        self.land_observations: list[str] = []
        self.pytest_observations: list[str] = []

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=100, output_tokens=30, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            if tools is None:
                yield StreamDelta(
                    text=(
                        "## What Was Built\n"
                        "- Updated `backend/app/services/existing_report.py` and `backend/app/data/big_fixture.txt`.\n"
                        "- Verified `pytest` on `backend/tests`.\n\n"
                        "## How to Run This Project\n"
                        "- Run `pytest backend/tests -q`."
                    ),
                    usage=usage,
                )
                return

            self.coord_step += 1
            if self.coord_step == 1:
                # 1) Set title/steps, run narrow pre-land pytest (fails before fix lands), and spawn 2 branch workers
                yield StreamDelta(
                    tool_calls=[
                        {"id": "c_title", "type": "function", "function": {"name": "swarm_title", "arguments": {"title": "Gen2 Replay Verification"}}},
                        {
                            "id": "c_steps",
                            "type": "function",
                            "function": {
                                "name": "update_steps",
                                "arguments": {
                                    "steps": [
                                        {"title": "Implement logic & fixture updates", "status": "in_progress"},
                                        {"title": "Land worker diffs", "status": "pending"},
                                        {"title": "Run verification suite", "status": "pending"},
                                    ]
                                },
                            },
                        },
                        {
                            "id": "c_prechk",
                            "type": "function",
                            "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests/test_ledger.py"}},
                        },
                        {
                            "id": "c_add1",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {
                                    "name": "fixlogic",
                                    "role": "Logic Engineer",
                                    "brief": "Lookup MICRO_TX_THRESHOLD_PAISE, update existing_report.py, clean probe files.",
                                    "workspace": "branch",
                                },
                            },
                        },
                        {
                            "id": "c_add2",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {
                                    "name": "datafix",
                                    "role": "Data Engineer",
                                    "brief": "Append record to big_fixture.txt.",
                                    "workspace": "branch",
                                },
                            },
                        },
                        {"id": "c_wait1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 15}}},
                    ],
                    usage=usage,
                )
                return

            if self.coord_step == 2:
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") == "run_checks":
                        self.pytest_observations.append(str(m.get("content") or ""))
                yield StreamDelta(
                    tool_calls=[
                        {"id": "c_wait2", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return

            if self.coord_step == 3:
                # Attempt premature swarm_kill on unlanded [done] worker fixlogic -> must be blocked!
                yield StreamDelta(
                    tool_calls=[
                        {"id": "c_kill_premature", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "fixlogic"}}},
                    ],
                    usage=usage,
                )
                return

            if self.coord_step == 4:
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") == "swarm_kill":
                        self.kill_blocked_observations.append(str(m.get("content") or ""))
                # Now land both workers cleanly (auto mode, zero stall on _tmp_ deletion)
                yield StreamDelta(
                    tool_calls=[
                        {"id": "c_land1", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "fixlogic"}}},
                        {"id": "c_land2", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "datafix"}}},
                        {
                            "id": "c_steps2",
                            "type": "function",
                            "function": {
                                "name": "update_steps",
                                "arguments": {
                                    "steps": [
                                        {"title": "Implement logic & fixture updates", "status": "done"},
                                        {"title": "Land worker diffs", "status": "done"},
                                        {"title": "Run verification suite", "status": "in_progress"},
                                    ]
                                },
                            },
                        },
                    ],
                    usage=usage,
                )
                return

            if self.coord_step == 5:
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") == "swarm_land":
                        self.land_observations.append(str(m.get("content") or ""))
                # Run broader pytest on backend/tests (must pass AND reconcile earlier narrow test_ledger.py fail!)
                yield StreamDelta(
                    tool_calls=[
                        {"id": "c_postchk", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests"}}},
                        {"id": "c_kill1", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "fixlogic"}}},
                        {"id": "c_kill2", "type": "function", "function": {"name": "swarm_kill", "arguments": {"name": "datafix"}}},
                        {
                            "id": "c_steps3",
                            "type": "function",
                            "function": {
                                "name": "update_steps",
                                "arguments": {
                                    "steps": [
                                        {"title": "Implement logic & fixture updates", "status": "done"},
                                        {"title": "Land worker diffs", "status": "done"},
                                        {"title": "Run verification suite", "status": "done"},
                                    ]
                                },
                            },
                        },
                    ],
                    usage=usage,
                )
                return

            for m in messages:
                if m.get("role") == "tool" and m.get("name") == "run_checks":
                    self.pytest_observations.append(str(m.get("content") or ""))
            yield StreamDelta(
                text=(
                    "## What Was Built\n"
                    "- Fixed `backend/app/services/existing_report.py` using `MICRO_TX_THRESHOLD_PAISE`.\n"
                    "- Updated `backend/app/data/big_fixture.txt` cleanly.\n"
                    "- Removed temporary `_tmp_existing_probe.py` without approval stalls.\n\n"
                    "## How to Run This Project\n"
                    "- Run `pytest backend/tests -q`."
                ),
                usage=usage,
            )
            return

        if "You are 'fixlogic'" in sys_msg:
            step = self.worker_steps.get("fixlogic", 0) + 1
            self.worker_steps["fixlogic"] = step
            if step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "fl_sym", "type": "function", "function": {"name": "search_code", "arguments": {"query": "MICRO_TX_THRESHOLD_PAISE", "search_type": "symbol"}}},
                        {"id": "fl_files", "type": "function", "function": {"name": "search_files", "arguments": {"pattern": "board.md"}}},
                    ],
                    usage=usage,
                )
                return
            if step == 2:
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") in {"search_code", "search_files"}:
                        self.search_observations.append(str(m.get("content") or ""))
                # Call create_file on an EXISTING file + create and delete temp probes
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "fl_create_existing",
                            "type": "function",
                            "function": {
                                "name": "create_file",
                                "arguments": {
                                    "path": "backend/app/services/existing_report.py",
                                    "content": "REPORT_VERSION = 'v2_fixed'\n",
                                },
                            },
                        },
                        {
                            "id": "fl_tmp_create",
                            "type": "function",
                            "function": {
                                "name": "create_file",
                                "arguments": {"path": "backend/_tmp_probe_check.py", "content": "print('probe')\n"},
                            },
                        },
                    ],
                    usage=usage,
                )
                return
            if step == 3:
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") == "create_file":
                        self.create_existing_observations.append(str(m.get("content") or ""))
                yield StreamDelta(
                    tool_calls=[
                        {"id": "fl_del_tmp1", "type": "function", "function": {"name": "delete_file", "arguments": {"path": "backend/_tmp_probe_check.py"}}},
                        {"id": "fl_del_tmp2", "type": "function", "function": {"name": "delete_file", "arguments": {"path": "backend/_tmp_existing_probe.py"}}},
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(
                tool_calls=[{"id": "fl_done", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] Updated existing_report.py and removed temp probes"}}}],
                usage=usage,
            )
            return

        if "You are 'datafix'" in sys_msg:
            step = self.worker_steps.get("datafix", 0) + 1
            self.worker_steps["datafix"] = step
            if step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "df_read1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "backend/app/services/ledger.py"}}},
                        {"id": "df_read2", "type": "function", "function": {"name": "read_file", "arguments": {"path": "backend/app/data/big_fixture.txt", "start_line": 1, "end_line": 20}}},
                    ],
                    usage=usage,
                )
                return
            if step == 2:
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "df_append",
                            "type": "function",
                            "function": {"name": "append_file", "arguments": {"path": "backend/app/data/big_fixture.txt", "content": "FINAL_FIXTURE_MARKER=OK\n"}},
                        }
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(
                tool_calls=[{"id": "df_done", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] Appended marker to big_fixture.txt"}}}],
                usage=usage,
            )


@pytest.mark.asyncio
async def test_replayed_swarm_gen2_end_to_end_verification(tmp_path: Path):
    # Setup mini-repo mirroring swarm_e82e9f769d failure scenarios
    (tmp_path / "backend" / "app" / "services").mkdir(parents=True)
    (tmp_path / "backend" / "app" / "data").mkdir(parents=True)
    (tmp_path / "backend" / "tests").mkdir(parents=True)

    # 1. Stale .localforge directory that MUST be excluded from all search/scan tools
    stale_lf = tmp_path / ".localforge" / "swarms" / "old_run" / "worker"
    stale_lf.mkdir(parents=True)
    (stale_lf / "board.md").write_text("stale board\n", encoding="utf-8")
    (stale_lf / "decoy.py").write_text("MICRO_TX_THRESHOLD_PAISE = 999_999\n", encoding="utf-8")

    # 2. Target Python module with uppercase constant
    (tmp_path / "backend" / "app" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "backend" / "app" / "services" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "backend" / "app" / "services" / "ledger.py").write_text(
        "MICRO_TX_THRESHOLD_PAISE = 20_000\n\n"
        "def classify_tx(amount_paise: int) -> str:\n"
        "    return 'micro' if amount_paise < MICRO_TX_THRESHOLD_PAISE else 'standard'\n",
        encoding="utf-8",
    )

    # 3. Pre-existing file overwritten via create_file
    (tmp_path / "backend" / "app" / "services" / "existing_report.py").write_text(
        "REPORT_VERSION = 'v1_broken'\n",
        encoding="utf-8",
    )

    # 4. Pre-existing temp probe file deleted by worker and landed in auto mode without approval stall
    (tmp_path / "backend" / "_tmp_existing_probe.py").write_text("print('stale probe')\n", encoding="utf-8")

    # 5. Large file > 265 KB
    big_content = "".join(f"ROW_{i:04d}={'x' * 75}\n" for i in range(3300))  # ~280 KB
    (tmp_path / "backend" / "app" / "data" / "big_fixture.txt").write_text(big_content, encoding="utf-8")

    # 6. Real pytest test file that fails pre-land ('v1_broken') and passes post-land ('v2_fixed')
    (tmp_path / "backend" / "tests" / "test_ledger.py").write_text(
        "import sys\n"
        "from pathlib import Path\n\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
        "from app.services.existing_report import REPORT_VERSION\n"
        "from app.services.ledger import MICRO_TX_THRESHOLD_PAISE, classify_tx\n\n"
        "def test_ledger_and_report():\n"
        "    assert MICRO_TX_THRESHOLD_PAISE == 20_000\n"
        "    assert classify_tx(500) == 'micro'\n"
        "    assert REPORT_VERSION == 'v2_fixed'\n",
        encoding="utf-8",
    )

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "gen2_replay.db")
    router = _Gen2ReplayRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="auto",
        max_coordinator_steps=10,
        max_worker_steps=10,
    )

    raw_events = [ev async for ev in coord.run_stream("Replay Gen2 fixes", session_id="s_g2", swarm_id="sw_g2")]
    events = _parse_sse(raw_events)
    ev_names = [n for n, _ in events]

    # Zero approval_required stalls (especially on _tmp_ probe deletion in auto mode)
    approval_events = [d for n, d in events if n == "approval_required"]
    assert approval_events == [], f"Unexpected approval stalls: {approval_events}"

    assert "done" in ev_names
    assert any(n == "swarm_status" and d.get("status") == "completed" for n, d in events)

    # C1 assertions: symbol search found MICRO_TX_THRESHOLD_PAISE and excluded .localforge
    joined_search = "\n".join(router.search_observations)
    assert "backend/app/services/ledger.py" in joined_search
    assert ".localforge" not in joined_search
    assert "999_999" not in joined_search

    # C4 assertion: create_file on existing file succeeded seamlessly
    assert any("Successfully" in obs for obs in router.create_existing_observations)

    # C6 assertion: premature swarm_kill on unlanded [done] worker was blocked
    assert router.kill_blocked_observations
    assert "swarm_land" in router.kill_blocked_observations[0]

    # C5 + C4 landing assertions in main workspace
    assert (tmp_path / "backend" / "app" / "services" / "existing_report.py").read_text(encoding="utf-8") == "REPORT_VERSION = 'v2_fixed'\n"
    assert not (tmp_path / "backend" / "_tmp_existing_probe.py").exists()
    assert not (tmp_path / "backend" / "_tmp_probe_check.py").exists()

    landed_big = (tmp_path / "backend" / "app" / "data" / "big_fixture.txt").read_text(encoding="utf-8")
    assert len(landed_big) > 265_000
    assert landed_big.endswith("FINAL_FIXTURE_MARKER=OK\n")

    # C6 hierarchical check reconciliation + accurate step statuses
    sw = store.get_swarm("sw_g2")
    assert sw is not None
    assert sw["status"] == "completed"
    assert all(s["status"] == "done" for s in sw["steps"])
    assert any("1 passed" in obs for obs in router.pytest_observations)

    logger.info(
        "Gen2 Replay Summary: events=%d, approvals=%d, landed_big_bytes=%d, steps=%s",
        len(events),
        len(approval_events),
        len(landed_big),
        sw["steps"],
    )
    store.close()


@pytest.mark.live
@pytest.mark.skipif(not HAS_LIVE_API_KEY, reason="No live cloud LLM API key configured in environment/.env")
@pytest.mark.asyncio
async def test_live_swarm_gen2_smoke(tmp_path: Path):
    """Opt-in live LLM smoke verification exercising SwarmCoordinator end-to-end."""
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("from app import VALUE\n\ndef test_val():\n    assert VALUE == 2\n", encoding="utf-8")

    provider = (
        "deepseek"
        if _ENV_SETTINGS.deepseek_api_key.strip()
        else ("openrouter" if _ENV_SETTINGS.openrouter_api_key.strip() else "gemini")
    )
    model = (
        "deepseek-reasoner"
        if provider == "deepseek"
        else ("deepseek/deepseek-chat-v3-0324" if provider == "openrouter" else "gemini-2.5-flash")
    )
    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider=provider,
        active_model=model,
        deepseek_api_key=_ENV_SETTINGS.deepseek_api_key,
        openrouter_api_key=_ENV_SETTINGS.openrouter_api_key,
        gemini_api_key=_ENV_SETTINGS.gemini_api_key,
    )
    router = LLMRouter(settings=settings)
    store = SQLiteStore(tmp_path / "live_gen2.db")
    try:
        coord = SwarmCoordinator(
            workspace_root=tmp_path,
            llm_router=router,
            settings=settings,
            store=store,
            board=SwarmBoard(store),
            approval_manager=ApprovalManager(),
            session_manager=SessionManager(store=store),
            approval_mode="auto",
            max_coordinator_steps=12,
            max_worker_steps=12,
        )
        events = _parse_sse([
            ev async for ev in coord.run_stream(
                "Update VALUE in app.py from 1 to 2 so test_app.py passes, then run pytest.",
                session_id="live_gen2",
                swarm_id="sw_live_g2",
            )
        ])
        assert any(n == "done" and d.get("status") == "completed" for n, d in events)
        assert "2" in (tmp_path / "app.py").read_text(encoding="utf-8")
    finally:
        await router.aclose()
        store.close()
