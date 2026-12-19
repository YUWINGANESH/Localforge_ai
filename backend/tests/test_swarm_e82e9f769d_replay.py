"""Deterministic replay tests reproducing the 5 failure patterns from swarm_e82e9f769d."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.config.settings import Settings
from app.database.sqlite_store import SQLiteStore
from app.llm.base import StreamDelta, TokenUsage
from app.llm.router import LLMRouter
from app.memory.session_manager import SessionManager
from app.security.approval_manager import ApprovalManager
from app.swarm import SwarmBoard, SwarmCoordinator


def _build_1685_line_deepdive() -> str:
    """Create a realistic 1,685-line Python analytics module modeled after deepdive.py."""
    lines = [
        '"""Deep Dive time-range analytics engine."""',
        "from __future__ import annotations",
        "",
        "from typing import Any",
        "",
        "MICRO_TX_THRESHOLD_PAISE = 10_000",
        "",
    ]
    # Pad up to line ~640 with 30 helper functions so target functions fit well inside max_symbols=80
    for i in range(1, 31):
        lines.append(f"def _helper_{i:03d}(val: int) -> int:")
        lines.append(f'    """Helper {i}."""')
        lines.append(f"    step_val = val + {i}")
        for _ in range(16):
            lines.append("    step_val += 1")
        lines.append("    return step_val")
        lines.append("")
    # Line ~640+: target functions with 3 deliberate bugs
    lines.extend([
        "def build_by_counterparty(rows: list[dict[str, Any]]) -> dict[str, int]:",
        "    totals: dict[str, int] = {}",
        "    for r in rows:",
        "        cp = (r.get('counterparty') or '').strip()",
        "        if not cp:",
        "            continue  # BUG 1: drops blank counterparty instead of 'Uncategorised'",
        "        totals[cp] = totals.get(cp, 0) + int(r['outflow_paise'])",
        "    return totals",
        "",
        "",
        "def build_methodology_notes(notes: list[str]) -> str | list[str]:",
        "    return notes  # BUG 2: returns list[str] instead of joined str",
        "",
        "",
        "def slice_by_category(cats: list[dict[str, Any]], top_n: int = 10) -> list[dict[str, Any]]:",
        "    return cats  # BUG 3: forgets [:top_n] slicing",
        "",
    ])
    while len(lines) < 1685:
        lines.append(f"# padding analytics line {len(lines) + 1}")
    return "\n".join(lines[:1685]) + "\n"


def _seed_e82e9f769d_workspace(root: Path) -> None:
    (root / "backend" / "app" / "services").mkdir(parents=True)
    (root / "backend" / "tests").mkdir(parents=True)
    (root / "frontend" / "src" / "components" / "layout").mkdir(parents=True)
    (root / "frontend" / "src" / "components" / "ui").mkdir(parents=True)

    # Large 1,685-line backend module
    (root / "backend" / "app" / "__init__.py").write_text("", encoding="utf-8")
    (root / "backend" / "app" / "services" / "__init__.py").write_text("", encoding="utf-8")
    (root / "backend" / "app" / "services" / "deepdive.py").write_text(_build_1685_line_deepdive(), encoding="utf-8")

    # 3 real pytest tests mirroring fixlogic's 3 failures
    (root / "backend" / "tests" / "test_deepdive.py").write_text(
        "import sys\n"
        "from pathlib import Path\n\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
        "from app.services.deepdive import build_by_counterparty, build_methodology_notes, slice_by_category\n\n"
        "def test_deep_dive_breakdown_invariants():\n"
        "    rows = [{'counterparty': 'Coffee', 'outflow_paise': 100}, {'counterparty': '', 'outflow_paise': 50}]\n"
        "    res = build_by_counterparty(rows)\n"
        "    assert sum(res.values()) == 150\n\n"
        "def test_deep_dive_reasoning_sanity():\n"
        "    notes = build_methodology_notes(['Deterministic SQL', 'Exact paise'])\n"
        "    assert isinstance(notes, str) and len(notes) > 0\n\n"
        "def test_deep_dive_accepts_valid_top_n_and_baseline_days():\n"
        "    cats = [{'name': f'c{i}'} for i in range(14)]\n"
        "    assert len(slice_by_category(cats, top_n=5)) <= 5\n",
        encoding="utf-8",
    )

    # 6 frontend files for ui-classic parallel Turn-1/2 read pattern
    (root / "frontend" / "src" / "index.css").write_text(
        "\n".join(f"/* token line {i} */" for i in range(1, 320)) + "\n",
        encoding="utf-8",
    )
    (root / "frontend" / "src" / "App.tsx").write_text("export function App() { return null; }\n", encoding="utf-8")
    (root / "frontend" / "src" / "components" / "layout" / "TopNav.tsx").write_text(
        "export type ActiveTab = 'overview' | 'deepdive';\nexport function TopNav() { return null; }\n",
        encoding="utf-8",
    )
    for comp in ("Card.tsx", "Badge.tsx", "Amount.tsx"):
        (root / "frontend" / "src" / "components" / "ui" / comp).write_text(
            f"export function {comp.replace('.tsx', '')}() {{ return null; }}\n",
            encoding="utf-8",
        )

    # Stale .localforge/swarms/<id>/<worker> snapshots that MUST be ignored
    stale = root / ".localforge" / "swarms" / "swarm_e82e9f769d" / "old-worker" / "backend" / "app" / "services"
    stale.mkdir(parents=True)
    (stale / "deepdive.py").write_text("MICRO_TX_THRESHOLD_PAISE = 999999\n# decoy build_by_counterparty\n", encoding="utf-8")
    (stale / "board.md").write_text("# stale board\n", encoding="utf-8")


class _E82e9f769dReplayRouter(LLMRouter):
    """Scripts all 5 swarm_e82e9f769d scenarios end-to-end."""

    # Original fixlogic turns through the first abort, grouped as sent by the model.
    FIXLOGIC_TURNS = (
        [
            ("run_checks", {"tool": "pytest", "target": "backend"}),
            ("list_files", {"directory": "backend"}),
        ],
        [
            ("read_file", {"path": "backend/app/services/deepdive.py"}),
            ("search_files", {"pattern": "API_CONTRACT.md"}),
        ],
        [
            ("search_code", {"query": "by_counterparty", "search_type": "text"}),
            ("search_code", {"query": "methodology_notes", "search_type": "text"}),
        ],
        [
            ("search_code", {"query": "methodology_notes", "search_type": "text"}),
            ("read_file", {"path": "backend/app/services/deepdive.py", "start_line": 640, "end_line": 800}),
        ],
        [
            ("read_file", {"path": "backend/app/services/deepdive.py", "start_line": 645, "end_line": 760}),
        ],
        [
            ("read_file", {"path": "backend/app/services/deepdive.py", "start_line": 1620, "end_line": 1685}),
        ],
    )

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.worker_steps: dict[str, int] = {}
        self.ui_stub_obs = ""
        self.deepdive_outline_obs = ""
        self.deepdive_symbol_obs: list[str] = []
        self.localforge_search_obs: list[str] = []
        self.reserve_blocked_obs = ""
        self.incomplete_land_blocked_obs = ""

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=60, output_tokens=20, cost_usd=0.0001)

        # --- COORDINATOR ---
        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            if tools is None:
                yield StreamDelta(
                    text="## What Was Built\n- Fixed deepdive.py and UI.\n\n## How to Run This Project\n- pytest backend/tests",
                    usage=usage,
                )
                return
            self.coord_step += 1

            # Collect observations for assertions
            for m in messages:
                if m.get("role") == "tool":
                    content = str(m.get("content") or "")
                    if m.get("name") == "swarm_add" and "LANDING RESERVE ACTIVE" in content:
                        self.reserve_blocked_obs = content
                    if m.get("name") == "swarm_land" and "blocked_by_guard" in content:
                        self.incomplete_land_blocked_obs = content

            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "t1", "type": "function", "function": {"name": "swarm_title", "arguments": {"title": "E82E9F769D Replay"}}},
                        {
                            "id": "s1",
                            "type": "function",
                            "function": {
                                "name": "update_steps",
                                "arguments": {
                                    "steps": [
                                        {"title": "UI classic updates", "status": "in_progress"},
                                        {"title": "Fix 3 deepdive backend tests", "status": "in_progress"},
                                        {"title": "Land and verify", "status": "pending"},
                                    ]
                                },
                            },
                        },
                        {
                            "id": "a1",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {"name": "ui-classic", "role": "UI Engineer", "brief": "Read 6 UI files and update frontend/src/App.tsx", "workspace": "branch"},
                            },
                        },
                        {
                            "id": "a2",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {"name": "fixlogic", "role": "Backend Logic Fixer", "brief": "Fix 3 failing tests in backend/app/services/deepdive.py", "workspace": "branch"},
                            },
                        },
                        {
                            "id": "a3",
                            "type": "function",
                            "function": {
                                "name": "swarm_add",
                                "arguments": {"name": "stale-worker", "role": "Stale Fixer", "brief": "Touch deepdive.py then stall", "workspace": "branch"},
                            },
                        },
                        {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 15}}},
                    ],
                    usage=usage,
                )
                return

            if self.coord_step in {2, 3}:
                yield StreamDelta(
                    tool_calls=[{"id": f"w_{self.coord_step}", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}}],
                    usage=usage,
                )
                return

            if self.coord_step == 4:
                # Land fixlogic ([done]), then attempt landing stale-worker ([incomplete]) on same file -> MUST be blocked!
                yield StreamDelta(
                    tool_calls=[
                        {"id": "l1", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "fixlogic"}}},
                        {"id": "l_bad", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "stale-worker"}}},
                    ],
                    usage=usage,
                )
                return

            if self.coord_step == 5:
                # Step 5 of 14 -> steps_remaining = 10 == reserve -> swarm_add MUST be blocked!
                # Also leave ui-classic ([done]) unlanded so Post-Swarm Finalizer auto-lands it & runs checks!
                yield StreamDelta(
                    tool_calls=[
                        {"id": "late_add", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "late-w", "role": "Dev", "brief": "Late worker", "workspace": "branch"}}},
                    ],
                    usage=usage,
                )
                return

            # Exit normally via prose -> triggers Post-Swarm Finalizer (auto-lands ui-classic, runs checks, updates steps)
            yield StreamDelta(text="Coordinator wrapping up cleanly.", usage=usage)
            return

        # --- WORKER 1: ui-classic (Scenario 1 & 2: 6 files in 2 parallel turns + duplicate-range stub) ---
        if "You are 'ui-classic'" in sys_msg:
            s = self.worker_steps.get("ui-classic", 0) + 1
            self.worker_steps["ui-classic"] = s
            for m in messages:
                if m.get("role") == "tool" and "Already read frontend/src/index.css" in str(m.get("content") or ""):
                    self.ui_stub_obs = str(m.get("content") or "")
            if s == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "u1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "frontend/src/index.css"}}},
                        {"id": "u2", "type": "function", "function": {"name": "read_file", "arguments": {"path": "frontend/src/App.tsx"}}},
                        {"id": "u3", "type": "function", "function": {"name": "read_file", "arguments": {"path": "frontend/src/components/layout/TopNav.tsx"}}},
                    ],
                    usage=usage,
                )
                return
            if s == 2:
                # Re-reads index.css lines 1-120 (covered by Turn 1!) + reads remaining 3 UI files in parallel
                yield StreamDelta(
                    tool_calls=[
                        {"id": "u4", "type": "function", "function": {"name": "read_file", "arguments": {"path": "frontend/src/index.css", "start_line": 1, "end_line": 120}}},
                        {"id": "u5", "type": "function", "function": {"name": "read_file", "arguments": {"path": "frontend/src/components/ui/Card.tsx"}}},
                        {"id": "u6", "type": "function", "function": {"name": "read_file", "arguments": {"path": "frontend/src/components/ui/Badge.tsx"}}},
                        {"id": "u7", "type": "function", "function": {"name": "read_file", "arguments": {"path": "frontend/src/components/ui/Amount.tsx"}}},
                    ],
                    usage=usage,
                )
                return
            if s == 3:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "u8", "type": "function", "function": {"name": "write_file", "arguments": {"path": "frontend/src/App.tsx", "content": "export function App() { return 'classic'; }\n"}}},
                        {"id": "u_tmp", "type": "function", "function": {"name": "create_file", "arguments": {"path": "frontend/_tmp_ui_probe.txt", "content": "scratch\n"}}},
                        {"id": "u_probe", "type": "function", "function": {"name": "create_file", "arguments": {"path": "frontend/_probe_notes.json", "content": "{}\n"}}},
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(
                tool_calls=[{"id": "u_done", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] updated App.tsx"}}}],
                usage=usage,
            )
            return

        # --- WORKER 2: fixlogic (Scenario 2, 3, 4: outline + read_symbol + .localforge isolation + 3-test fix cycle) ---
        if "You are 'fixlogic'" in sys_msg:
            s = self.worker_steps.get("fixlogic", 0) + 1
            self.worker_steps["fixlogic"] = s
            for m in messages:
                if m.get("role") == "tool":
                    c = str(m.get("content") or "")
                    if m.get("name") == "read_file_outline":
                        self.deepdive_outline_obs = c
                    elif m.get("name") == "read_symbol":
                        self.deepdive_symbol_obs.append(c)
                    elif m.get("name") in {"search_code", "search_files", "list_files"} and c not in self.localforge_search_obs:
                        self.localforge_search_obs.append(c)

            if s <= len(self.FIXLOGIC_TURNS):
                yield StreamDelta(
                    tool_calls=[
                        {"id": f"trace_{s}_{n}", "type": "function", "function": {"name": tool, "arguments": args}}
                        for n, (tool, args) in enumerate(self.FIXLOGIC_TURNS[s - 1])
                    ],
                    usage=usage,
                )
                return

            s -= len(self.FIXLOGIC_TURNS)
            if s == 1:
                # Scenario 3: search_code, search_files, list_files(".localforge") must NEVER return .localforge snapshots
                yield StreamDelta(
                    tool_calls=[
                        {"id": "fl_sc", "type": "function", "function": {"name": "search_code", "arguments": {"query": "build_by_counterparty"}}},
                        {"id": "fl_sf", "type": "function", "function": {"name": "search_files", "arguments": {"pattern": "board.md"}}},
                        {"id": "fl_lf", "type": "function", "function": {"name": "list_files", "arguments": {"directory": ".localforge"}}},
                        {"id": "fl_chk0", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests/test_deepdive.py"}}},
                    ],
                    usage=usage,
                )
                return
            if s == 2:
                # Scenario 2: Navigate 1,685-line deepdive.py via outline + read_symbol (zero blind paging!)
                yield StreamDelta(
                    tool_calls=[
                        {"id": "fl_out", "type": "function", "function": {"name": "read_file_outline", "arguments": {"path": "backend/app/services/deepdive.py"}}},
                        {"id": "fl_sym", "type": "function", "function": {"name": "read_symbol", "arguments": {"path": "backend/app/services/deepdive.py", "symbol": "build_by_counterparty"}}},
                    ],
                    usage=usage,
                )
                return
            if s == 3:
                # Fix bug 1 + re-run pytest (still fails on bugs 2 & 3 -> VERIFY->FIX cycle #1)
                yield StreamDelta(
                    tool_calls=[
                        {
                            "id": "fl_ed1",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": {
                                    "path": "backend/app/services/deepdive.py",
                                    "target": "        if not cp:\n            continue  # BUG 1: drops blank counterparty instead of 'Uncategorised'",
                                    "replacement": "        if not cp:\n            cp = 'Uncategorised'",
                                },
                            },
                        },
                        {"id": "fl_chk1", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests/test_deepdive.py"}}},
                    ],
                    usage=usage,
                )
                return
            if s == 4:
                # Read symbol for bug 2 + fix bug 2 + re-run pytest (fails on bug 3 -> cycle #2)
                yield StreamDelta(
                    tool_calls=[
                        {"id": "fl_sym2", "type": "function", "function": {"name": "read_symbol", "arguments": {"path": "backend/app/services/deepdive.py", "symbol": "build_methodology_notes"}}},
                        {
                            "id": "fl_ed2",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": {
                                    "path": "backend/app/services/deepdive.py",
                                    "target": "    return notes  # BUG 2: returns list[str] instead of joined str",
                                    "replacement": "    return ' '.join(notes)",
                                },
                            },
                        },
                        {"id": "fl_chk2", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests/test_deepdive.py"}}},
                    ],
                    usage=usage,
                )
                return
            if s == 5:
                # Read symbol for bug 3 + fix bug 3 + re-run pytest (passes!)
                yield StreamDelta(
                    tool_calls=[
                        {"id": "fl_sym3", "type": "function", "function": {"name": "read_symbol", "arguments": {"path": "backend/app/services/deepdive.py", "symbol": "slice_by_category"}}},
                        {
                            "id": "fl_ed3",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": {
                                    "path": "backend/app/services/deepdive.py",
                                    "target": "    return cats  # BUG 3: forgets [:top_n] slicing",
                                    "replacement": "    return cats[:top_n]",
                                },
                            },
                        },
                        {"id": "fl_chk3", "type": "function", "function": {"name": "run_checks", "arguments": {"tool": "pytest", "target": "backend/tests/test_deepdive.py"}}},
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(
                tool_calls=[{"id": "fl_done", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] 3 passed in test_deepdive.py"}}}],
                usage=usage,
            )
            return

        # --- WORKER 3: stale-worker (writes conflicting edit to deepdive.py then stalls -> [incomplete]) ---
        s = self.worker_steps.get("stale-worker", 0) + 1
        self.worker_steps["stale-worker"] = s
        if s == 1:
            yield StreamDelta(
                tool_calls=[
                    {"id": "sw_w", "type": "function", "function": {"name": "write_file", "arguments": {"path": "backend/app/services/deepdive.py", "content": "# stale overwrite\n"}}},
                ],
                usage=usage,
            )
            return
        yield StreamDelta(
            tool_calls=[{"id": f"sw_bad_{s}", "type": "function", "function": {"name": "edit_file", "arguments": {"path": "nonexistent.py", "target": "a", "replacement": "b"}}}],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_swarm_e82e9f769d_full_replay(tmp_path: Path):
    _seed_e82e9f769d_workspace(tmp_path)
    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider="deepseek",
        active_model="deepseek-chat",
        swarm_read_file_lines=400,
        swarm_coord_landing_reserve_steps=10,
    )
    store = SQLiteStore(tmp_path / "replay_e82e.db")
    router = _E82e9f769dReplayRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=SwarmBoard(store),
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="auto",
        max_coordinator_steps=14,
        max_worker_steps=14,
    )

    raw_events = [ev async for ev in coord.run_stream("Replay swarm_e82e9f769d", session_id="s_e82e", swarm_id="sw_e82e")]
    assert any("event: done" in e for e in raw_events)

    # 1. Parallel reads across 2 turns (6 files) succeeded without abort; covered re-read returned concise stub
    assert "Already read frontend/src/index.css lines 1-319 in step 1" in router.ui_stub_obs
    ui_logs = store.get_swarm_logs("sw_e82e", member_name="ui-classic")
    assert not any(e["event_type"] == "loop_abort" for e in ui_logs)

    # 2. 1,685-line deepdive.py navigated via outline + read_symbol
    assert "[SYMBOL OUTLINE]" in router.deepdive_outline_obs
    assert "build_by_counterparty" in router.deepdive_outline_obs
    assert any("Symbol 'build_by_counterparty'" in s for s in router.deepdive_symbol_obs)

    # 3. .localforge/swarms/ clutter excluded from search_code, search_files, and list_files(".localforge")
    joined_search = "\n".join(router.localforge_search_obs)
    assert "999999" not in joined_search
    assert "old-worker" not in joined_search
    assert "ignored by workspace policy" in joined_search

    # 4. fixlogic completed 3-test fix cycle without false read-only or check-failure aborts
    fix_logs = store.get_swarm_logs("sw_e82e", member_name="fixlogic")
    assert not any(e["event_type"] == "loop_abort" for e in fix_logs)
    board_msgs = store.read_swarm_board("sw_e82e")
    assert any(m["sender"] == "fixlogic" and m["is_done"] for m in board_msgs)

    # 5. Landing reserve blocked late swarm_add; incomplete-over-done guard blocked stale-worker;
    #    Finalizer auto-landed ui-classic, rejected _tmp_/_probe_ scratch files, ran post-land pytest, and reconciled steps!
    assert "LANDING RESERVE ACTIVE" in router.reserve_blocked_obs
    assert "blocked_by_guard" in router.incomplete_land_blocked_obs
    assert (tmp_path / "frontend" / "src" / "App.tsx").read_text(encoding="utf-8") == "export function App() { return 'classic'; }\n"
    assert not (tmp_path / "frontend" / "_tmp_ui_probe.txt").exists()
    assert not (tmp_path / "frontend" / "_probe_notes.json").exists()
    assert "cp = 'Uncategorised'" in (tmp_path / "backend" / "app" / "services" / "deepdive.py").read_text(encoding="utf-8")

    sw = store.get_swarm("sw_e82e")
    assert sw is not None
    assert sw["status"] == "completed"
    assert all(s["status"] == "done" for s in sw["steps"])
    store.close()
