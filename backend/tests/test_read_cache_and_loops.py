"""Unit and integration tests for ToolRegistry read caching, swarm read-only loop guards, and context warnings."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.config.settings import Settings
from app.database.sqlite_store import SQLiteStore
from app.llm.base import StreamDelta, TokenUsage
from app.llm.router import LLMRouter
from app.memory.session_manager import SessionManager
from app.schemas.approval import FileOperationResult, OperationType
from app.security.approval_manager import ApprovalManager
from app.swarm import SwarmBoard, SwarmCoordinator
from app.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_tool_registry_caches_all_read_tools_and_annotates_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "requirements.txt").write_text("fastapi==0.115.0\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    registry = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")

    read_calls = 0
    orig_read = registry.file_reader.read_file

    def spy_read(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return orig_read(*args, **kwargs)

    scan_calls = 0
    orig_scan = registry.scanner.scan

    def spy_scan(*args, **kwargs):
        nonlocal scan_calls
        scan_calls += 1
        return orig_scan(*args, **kwargs)

    search_calls = 0
    orig_search = registry.search_engine.search

    def spy_search(*args, **kwargs):
        nonlocal search_calls
        search_calls += 1
        return orig_search(*args, **kwargs)

    monkeypatch.setattr(registry.file_reader, "read_file", spy_read)
    monkeypatch.setattr(registry.scanner, "scan", spy_scan)
    monkeypatch.setattr(registry.search_engine, "search", spy_search)

    r1 = await registry.execute_tool("read_file", {"path": "app.py"})
    r2 = await registry.execute_tool("read_file", {"file_path": "./app.py"})
    assert r1.success and "[cached]" not in r1.output
    assert r2.success and r2.output.startswith("[cached]\n")
    assert "def greet():" in r2.output
    assert read_calls == 1

    l1 = await registry.execute_tool("list_files", {})
    l2 = await registry.execute_tool("list_files", {"directory": "."})
    assert l1.success and "[cached]" not in l1.output
    assert l2.success and l2.output.startswith("[cached]\n")
    assert "app.py" in l2.output

    sf1 = await registry.execute_tool("search_files", {"pattern": "app"})
    sf2 = await registry.execute_tool("search_files", {"pattern": "app"})
    assert sf1.success and "[cached]" not in sf1.output
    assert sf2.success and sf2.output.startswith("[cached]\n")

    sc1 = await registry.execute_tool("search_code", {"query": "greet"})
    sc2 = await registry.execute_tool("search_code", {"query": "greet", "search_type": "text"})
    assert sc1.success and "[cached]" not in sc1.output
    assert sc2.success and sc2.output.startswith("[cached]\n")
    assert search_calls == 2  # 1 for search_files + 1 for search_code

    ip1 = await registry.execute_tool("inspect_project", {})
    ip2 = await registry.execute_tool("inspect_project", {})
    assert ip1.success and "[cached]" not in ip1.output
    assert ip2.success and ip2.output.startswith("[cached]\n")

    dd1 = await registry.execute_tool("detect_dependencies", {})
    dd2 = await registry.execute_tool("detect_dependencies", {})
    assert dd1.success and "[cached]" not in dd1.output
    assert dd2.success and dd2.output.startswith("[cached]\n")
    assert scan_calls == 2  # 1 for inspect_project + 1 for detect_dependencies


@pytest.mark.asyncio
async def test_tool_registry_shared_cache_and_invalidation_on_mutations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y = 2\n", encoding="utf-8")

    shared_cache: dict[str, str] = {}
    reg1 = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo", read_cache=shared_cache)
    reg2 = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo", read_cache=shared_cache)

    await reg1.execute_tool("read_file", {"path": "a.py"})
    await reg1.execute_tool("read_file", {"path": "b.py"})
    await reg1.execute_tool("list_files", {"directory": "."})

    # Second registry shares the cache
    hit_a = await reg2.execute_tool("read_file", {"path": "a.py"})
    hit_b = await reg2.execute_tool("read_file", {"path": "b.py"})
    hit_list = await reg2.execute_tool("list_files", {"directory": "."})
    assert hit_a.output.startswith("[cached]\n")
    assert hit_b.output.startswith("[cached]\n")
    assert hit_list.output.startswith("[cached]\n")

    # edit_file on a.py invalidates a.py and list_files, but keeps unrelated b.py cached
    edit_res = await reg1.execute_tool("edit_file", {"path": "a.py", "target": "x = 1", "replacement": "x = 42"})
    assert edit_res.success
    after_edit_a = await reg2.execute_tool("read_file", {"path": "a.py"})
    after_edit_b = await reg2.execute_tool("read_file", {"path": "b.py"})
    after_edit_list = await reg2.execute_tool("list_files", {"directory": "."})
    assert not after_edit_a.output.startswith("[cached]\n")
    assert "x = 42" in after_edit_a.output
    assert after_edit_b.output.startswith("[cached]\n")
    assert not after_edit_list.output.startswith("[cached]\n")

    # create_file / append_file / write_file / delete_file invalidate cache
    assert (await reg1.execute_tool("create_file", {"path": "c.py", "content": "z = 3\n"})).success
    assert not (await reg2.execute_tool("list_files", {})).output.startswith("[cached]\n")

    await reg2.execute_tool("read_file", {"path": "c.py"})
    assert (await reg1.execute_tool("append_file", {"path": "c.py", "content": "w = 4\n"})).success
    c_read = await reg2.execute_tool("read_file", {"path": "c.py"})
    assert not c_read.output.startswith("[cached]\n")
    assert "w = 4" in c_read.output

    assert (await reg1.execute_tool("write_file", {"path": "c.py", "content": "z = 99\n"})).success
    c_read2 = await reg2.execute_tool("read_file", {"path": "c.py"})
    assert not c_read2.output.startswith("[cached]\n")
    assert "z = 99" in c_read2.output

    assert (await reg1.execute_tool("delete_file", {"path": "c.py"})).success
    assert not (await reg2.execute_tool("list_files", {})).output.startswith("[cached]\n")

    # Execution/install tools clear the full cache
    for exec_tool, exec_args in [
        ("run_python_file", {"path": "a.py"}),
        ("run_tests", {"test_path": "tests"}),
        ("run_checks", {"tool": "ruff", "target": "a.py"}),
        ("install_dependencies", {"packages": "pytest", "manager": "pip"}),
    ]:
        await reg2.execute_tool("read_file", {"path": "b.py"})
        assert (await reg2.execute_tool("read_file", {"path": "b.py"})).output.startswith("[cached]\n")
        monkeypatch.setattr(
            reg1.command_runner,
            "propose_command",
            AsyncMock(
                return_value=(
                    FileOperationResult(
                        success=True,
                        operation=OperationType.EXECUTE_COMMAND,
                        file_path=".",
                        relative_path=".",
                        message="ok",
                    ),
                    None,
                )
            ),
        )
        if exec_tool == "install_dependencies":
            monkeypatch.setattr("importlib.util.find_spec", lambda _name: None)
        await reg1.execute_tool(exec_tool, exec_args)
        assert not (await reg2.execute_tool("read_file", {"path": "b.py"})).output.startswith("[cached]\n")


class _SharedCacheAndLandRouter(LLMRouter):
    """Tests shared read_cache across inherit workers, isolation for branch workers, and invalidation on swarm_land."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.steps: dict[str, int] = {}
        self.reader2_first_obs = ""
        self.reader2_post_land_obs = ""

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=30, output_tokens=10, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "a1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "reader-1", "role": "Reader", "brief": "Read base.txt", "workspace": "inherit"}}},
                        {"id": "a2", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "writer", "role": "Writer", "brief": "Update base.txt", "workspace": "branch"}}},
                        {"id": "w1", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 2:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "w2", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 5}}},
                        {"id": "a3", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "reader-2", "role": "Reader", "brief": "Read base.txt", "workspace": "inherit"}}},
                        {"id": "w3", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            if self.coord_step == 3:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "l1", "type": "function", "function": {"name": "swarm_land", "arguments": {"name": "writer"}}},
                        {"id": "p1", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@reader-2 re-read base.txt now"}}},
                        {"id": "w4", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(text="Verified cache sharing and land invalidation.", usage=usage)
            return

        if "You are 'reader-1'" in sys_msg:
            s = self.steps.get("reader-1", 0) + 1
            self.steps["reader-1"] = s
            if s == 1:
                yield StreamDelta(tool_calls=[{"id": "r1_1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "base.txt"}}}], usage=usage)
                return
            yield StreamDelta(tool_calls=[{"id": "r1_2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] read base.txt"}}}], usage=usage)
            return

        if "You are 'writer'" in sys_msg:
            s = self.steps.get("writer", 0) + 1
            self.steps["writer"] = s
            if s == 1:
                yield StreamDelta(tool_calls=[{"id": "wr_1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "base.txt"}}}], usage=usage)
                return
            if s == 2:
                yield StreamDelta(tool_calls=[{"id": "wr_2", "type": "function", "function": {"name": "write_file", "arguments": {"path": "base.txt", "content": "updated-by-writer"}}}], usage=usage)
                return
            yield StreamDelta(tool_calls=[{"id": "wr_3", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] updated base.txt"}}}], usage=usage)
            return

        if "You are 'reader-2'" in sys_msg:
            s = self.steps.get("reader-2", 0) + 1
            self.steps["reader-2"] = s
            if s == 1:
                yield StreamDelta(tool_calls=[{"id": "r2_1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "base.txt"}}}], usage=usage)
                return
            if s == 2:
                self.reader2_first_obs = str(messages[-1].get("content") or "")
                yield StreamDelta(tool_calls=[{"id": "r2_2", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] initial read"}}}], usage=usage)
                return
            if s == 3:
                yield StreamDelta(tool_calls=[{"id": "r2_3", "type": "function", "function": {"name": "read_file", "arguments": {"path": "base.txt"}}}], usage=usage)
                return
            self.reader2_post_land_obs = str(messages[-1].get("content") or "")
            yield StreamDelta(tool_calls=[{"id": "r2_4", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] post-land read"}}}], usage=usage)


@pytest.mark.asyncio
async def test_swarm_inherit_workers_share_cache_and_swarm_land_invalidates(tmp_path: Path):
    (tmp_path / "base.txt").write_text("initial-content", encoding="utf-8")
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "swarm_cache.db")
    board = SwarmBoard(store)
    router = _SharedCacheAndLandRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=6,
    )

    events = [ev async for ev in coord.run_stream("Test shared cache", session_id="s_sc", swarm_id="sw_sc")]
    assert any("event: done" in e for e in events)
    assert router.reader2_first_obs.startswith("[cached]\n")
    assert "initial-content" in router.reader2_first_obs
    assert not router.reader2_post_land_obs.startswith("[cached]\n")
    assert "updated-by-writer" in router.reader2_post_land_obs
    store.close()


class _ReadOnlyLoopRouter(LLMRouter):
    """Drives either repeated identical read_file or 8 distinct read_file calls."""

    def __init__(self, settings: Settings, *, mode: str):
        super().__init__(settings=settings)
        self.mode = mode
        self.coord_step = 0
        self.worker_step = 0
        self.worker_histories: list[list[dict]] = []

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        usage = TokenUsage(input_tokens=40, output_tokens=15, cost_usd=0.0001)

        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "c1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "reader", "role": "Engineer", "brief": "Update target.txt", "workspace": "inherit"}}},
                        {"id": "c2", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=usage,
                )
                return
            yield StreamDelta(text="Handled read-only loop.", usage=usage)
            return

        self.worker_step += 1
        self.worker_histories.append([dict(m) for m in messages])

        if self.mode == "repeat_then_edit":
            if self.worker_step in {1, 2, 3}:
                # Step 1: reads file; Step 2: receives duplicate-range cache-hit stub (ok=True); Step 3: LOOP DETECTED (ok=False)
                yield StreamDelta(tool_calls=[{"id": f"r_{self.worker_step}", "type": "function", "function": {"name": "read_file", "arguments": {"path": "f1.txt"}}}], usage=usage)
                return
            if self.worker_step == 4:
                yield StreamDelta(tool_calls=[{"id": "w_edit", "type": "function", "function": {"name": "write_file", "arguments": {"path": "f1.txt", "content": "edited"}}}], usage=usage)
                return
            if self.worker_step == 5:
                # Allowed after edit
                yield StreamDelta(tool_calls=[{"id": "r_after", "type": "function", "function": {"name": "read_file", "arguments": {"path": "f1.txt"}}}], usage=usage)
                return
            yield StreamDelta(tool_calls=[{"id": "d1", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] edited and re-read"}}}], usage=usage)
            return

        if self.worker_step == 10:
            yield StreamDelta(tool_calls=[{"id": "done", "type": "function", "function": {
                "name": "post_message", "arguments": {"content": "@coordinator [done] reviewed nine files"}
            }}], usage=usage)
            return
        yield StreamDelta(
            tool_calls=[{"id": f"d_{self.worker_step}", "type": "function", "function": {"name": "read_file", "arguments": {"path": f"f{self.worker_step}.txt"}}}],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_swarm_blocks_second_identical_readonly_call_and_allows_after_edit(tmp_path: Path):
    (tmp_path / "f1.txt").write_text("before", encoding="utf-8")
    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "ro_repeat.db")
    board = SwarmBoard(store)
    router = _ReadOnlyLoopRouter(settings, mode="repeat_then_edit")
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=4,
        max_worker_steps=12,
    )

    events = [ev async for ev in coord.run_stream("Test repeat read guard", session_id="s_ro1", swarm_id="sw_ro1")]
    assert any("event: done" in e for e in events)
    logs = store.get_swarm_logs("sw_ro1", member_name="reader")
    tool_results = [e for e in logs if e["event_type"] == "tool_result"]
    # Step 1: full read; Step 2: concise duplicate-range stub; Step 3: LOOP DETECTED; Step 4: write_file; Step 5: re-read
    assert tool_results[0]["payload"]["success"] is True
    assert "before" in tool_results[0]["payload"]["output"]
    assert tool_results[1]["payload"]["success"] is True
    assert "Already read f1.txt lines" in tool_results[1]["payload"]["output"]
    assert tool_results[2]["payload"]["success"] is False
    assert "LOOP DETECTED" in tool_results[2]["payload"]["output"]
    assert tool_results[3]["payload"]["tool"] == "write_file" and tool_results[3]["payload"]["success"] is True
    assert tool_results[4]["payload"]["tool"] == "read_file" and tool_results[4]["payload"]["success"] is True
    assert "edited" in tool_results[4]["payload"]["output"]
    store.close()


@pytest.mark.asyncio
async def test_swarm_allows_nine_distinct_read_turns(tmp_path: Path):
    for i in range(1, 11):
        (tmp_path / f"f{i}.txt").write_text(f"file {i}", encoding="utf-8")

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "ro_eight.db")
    board = SwarmBoard(store)
    router = _ReadOnlyLoopRouter(settings, mode="nine_distinct_read_turns")
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=4,
        max_worker_steps=20,
    )

    events = [ev async for ev in coord.run_stream("Test read-turn checkpoint", session_id="s_ro8", swarm_id="sw_ro8")]
    assert any("event: done" in e for e in events)
    assert router.worker_step == 10
    logs = store.get_swarm_logs("sw_ro8", member_name="reader")
    assert not any(e["event_type"] == "loop_abort" for e in logs)
    assert any(m["sender"] == "reader" and m["is_done"] for m in store.read_swarm_board("sw_ro8"))
    store.close()


class _ContextWarningSwarmRouter(LLMRouter):
    """Emits high input_tokens on worker and coordinator steps to test context_warning SSE events."""

    def __init__(self, settings: Settings):
        super().__init__(settings=settings)
        self.coord_step = 0
        self.worker_step = 0

    async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
        sys_msg = str(messages[0].get("content") or "")
        if "Coordinator of a LocalForge-AI 3.0" in sys_msg:
            self.coord_step += 1
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[
                        {"id": "cw1", "type": "function", "function": {"name": "swarm_add", "arguments": {"name": "w1", "role": "Worker", "brief": "Do work", "workspace": "inherit"}}},
                        {"id": "cw2", "type": "function", "function": {"name": "swarm_wait", "arguments": {"require_done": True, "timeout": 10}}},
                    ],
                    usage=TokenUsage(input_tokens=100, output_tokens=20, cost_usd=0.0),
                )
                return
            yield StreamDelta(
                text="Coordinator finished.",
                usage=TokenUsage(input_tokens=920, output_tokens=20, cost_usd=0.0),
            )
            return

        self.worker_step += 1
        if self.worker_step == 1:
            # 80% -> warning
            yield StreamDelta(
                tool_calls=[{"id": "ww1", "type": "function", "function": {"name": "list_files", "arguments": {}}}],
                usage=TokenUsage(input_tokens=800, output_tokens=10, cost_usd=0.0),
            )
            return
        if self.worker_step == 2:
            # 82% -> still warning, should NOT emit duplicate warning
            yield StreamDelta(
                tool_calls=[{"id": "ww2", "type": "function", "function": {"name": "create_file", "arguments": {"path": "out.txt", "content": "ok"}}}],
                usage=TokenUsage(input_tokens=820, output_tokens=10, cost_usd=0.0),
            )
            return
        # 95% -> escalates to critical
        yield StreamDelta(
            tool_calls=[{"id": "ww3", "type": "function", "function": {"name": "post_message", "arguments": {"content": "@coordinator [done] done"}}}],
            usage=TokenUsage(input_tokens=950, output_tokens=10, cost_usd=0.0),
        )


@pytest.mark.asyncio
async def test_swarm_emits_context_warning_for_worker_and_coordinator(tmp_path: Path):
    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider="ollama",
        active_model="llama3.2",
        context_window=1000,
    )
    store = SQLiteStore(tmp_path / "ctx_warn.db")
    board = SwarmBoard(store)
    router = _ContextWarningSwarmRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=4,
    )

    raw_events = [ev async for ev in coord.run_stream("Test context warning", session_id="s_cw", swarm_id="sw_cw")]
    cw_events = []
    for raw in raw_events:
        if raw.startswith("event: context_warning\n"):
            cw_events.append(json.loads(raw.split("data: ", 1)[1]))

    assert len(cw_events) == 3
    worker_warns = [e for e in cw_events if e["source"] == "swarm:w1"]
    coord_warns = [e for e in cw_events if e["source"] == "swarm:coordinator"]
    assert [w["level"] for w in worker_warns] == ["warning", "critical"]
    assert worker_warns[0]["usage_pct"] == 80.0
    assert worker_warns[1]["usage_pct"] == 95.0
    assert len(coord_warns) == 1
    assert coord_warns[0]["level"] == "critical"
    assert coord_warns[0]["usage_pct"] == 92.0
    store.close()


@pytest.mark.asyncio
async def test_read_file_pages_large_files_and_tsc_targets_frontend_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    big_file = tmp_path / "big.py"
    big_file.write_text("\n".join(f"line_{i} = {i}" for i in range(1, 301)) + "\n", encoding="utf-8")

    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend" / "tsconfig.json").write_text('{"compilerOptions": {"strict": true}}\n', encoding="utf-8")

    registry = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")
    r1 = await registry.execute_tool("read_file", {"path": "big.py"})
    assert r1.success
    assert "Lines 1-250 of 300" in r1.output
    assert "start_line=251, end_line=500" in r1.output
    assert "line_250 = 250" in r1.output
    assert "line_251 = 251" not in r1.output

    r2 = await registry.execute_tool("read_file", {"path": "big.py", "start_line": 251, "end_line": 300})
    assert r2.success
    assert "Lines 251-300 of 300" in r2.output
    assert "line_251 = 251" in r2.output

    seen_cmds: list[str] = []

    async def fake_propose(command, description=None, operation_type=OperationType.EXECUTE_COMMAND, require_approval=True):
        seen_cmds.append(command)
        return (
            FileOperationResult(
                success=True,
                operation=operation_type,
                file_path="",
                relative_path=command,
                message="ok",
            ),
            None,
        )

    monkeypatch.setattr(registry.command_runner, "propose_command", fake_propose)
    tsc_res = await registry.execute_tool("run_checks", {"tool": "tsc", "target": "frontend"})
    assert tsc_res.success
    assert seen_cmds and "frontend/tsconfig.json" in seen_cmds[0] and "--no-install" in seen_cmds[0]


@pytest.mark.asyncio
async def test_coordinator_blocks_duplicate_reads_and_caps_read_only_loop(tmp_path: Path):
    for i in range(1, 16):
        (tmp_path / f"mod_{i}.py").write_text(f"VAL = {i}\n", encoding="utf-8")

    class _CoordReadLooperRouter(LLMRouter):
        def __init__(self, settings: Settings):
            super().__init__(settings=settings)
            self.coord_step = 0
            self.coord_histories: list[list[dict]] = []

        async def stream_events(self, messages, *, tools=None, model=None, provider=None, usage_scope="global", **kwargs):
            self.coord_step += 1
            self.coord_histories.append([dict(m) for m in messages])
            usage = TokenUsage(input_tokens=40, output_tokens=15, cost_usd=0.0)
            if self.coord_step == 1:
                yield StreamDelta(
                    tool_calls=[{"id": "cr_1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "mod_1.py"}}}],
                    usage=usage,
                )
                return
            if self.coord_step == 2:
                # Duplicate read_file of mod_1.py must be blocked with ALREADY READ
                yield StreamDelta(
                    tool_calls=[{"id": "cr_2", "type": "function", "function": {"name": "read_file", "arguments": {"path": "mod_1.py"}}}],
                    usage=usage,
                )
                return
            if self.coord_step <= 14:
                yield StreamDelta(
                    tool_calls=[{"id": f"cr_{self.coord_step}", "type": "function", "function": {"name": "read_file", "arguments": {"path": f"mod_{self.coord_step}.py"}}}],
                    usage=usage,
                )
                return
            yield StreamDelta(text="Stopped reading and replied.", usage=usage)

    settings = Settings(workspace_root=str(tmp_path), active_provider="deepseek", active_model="deepseek-chat")
    store = SQLiteStore(tmp_path / "coord_ro.db")
    board = SwarmBoard(store)
    router = _CoordReadLooperRouter(settings)
    coord = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=ApprovalManager(),
        session_manager=SessionManager(store=store),
        approval_mode="turbo",
        max_coordinator_steps=23,  # 13 exploration turns, then 10 reserved for landing
    )

    events = [ev async for ev in coord.run_stream("Test coord read loop", session_id="s_cro", swarm_id="sw_cro")]
    assert any("event: done" in e for e in events)

    logs = store.get_swarm_logs("sw_cro", member_name="coordinator")
    results = [e["payload"] for e in logs if e["event_type"] == "tool_result"]
    assert "LANDING RESERVE ACTIVE" in results[-1]["output"]
    assert results[0]["success"] is True
    assert results[1]["success"] is False and "ALREADY READ" in results[1]["output"]
    assert any((not r["success"]) and "COORDINATOR READ CAP REACHED" in r["output"] for r in results)
    assert any(
        m.get("role") == "user" and "STOP reading files directly" in str(m.get("content") or "")
        for m in router.coord_histories[8]
    )
    store.close()
