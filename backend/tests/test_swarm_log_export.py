"""Unit and API tests for untruncated swarm log/board queries and /api/swarm/{swarm_id}/logs/export."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.database.sqlite_store import SQLiteStore, get_sqlite_store
from app.main import app


def _seed_rich_swarm(store: SQLiteStore, swarm_id: str = "sw_export_1", *, total_logs: int = 240, total_board: int = 210) -> None:
    """Populate a realistic swarm with >200 board messages, >200 logs, steps, and an idle member."""
    store.create_swarm(
        swarm_id=swarm_id,
        session_id="sess_export",
        title="Full Export Swarm",
        goal="Build and verify the export pipeline",
        workspace_root="c:/dev2",
        coordinator_model="deepseek:deepseek-chat",
        status="completed",
    )
    store.update_swarm(
        swarm_id,
        steps=[
            {"title": "Design schema", "status": "done"},
            {"title": "Implement API", "status": "done"},
            {"title": "Verify archive", "status": "in_progress"},
        ],
    )
    store.upsert_swarm_member(
        swarm_id,
        "coordinator",
        role="Coordinator",
        model="deepseek-chat",
        provider="deepseek",
        status="waiting",
        workspace_mode="inherit",
        workspace_path="c:/dev2",
        tokens_in=1500,
        tokens_out=450,
        cost_usd=0.0012,
    )
    store.upsert_swarm_member(
        swarm_id,
        "worker-alpha",
        role="Implementer",
        model="deepseek-chat",
        provider="deepseek",
        status="waiting",
        workspace_mode="branch",
        workspace_path="c:/dev2/.localforge/swarms/worker-alpha",
        brief="Implement endpoint and tests",
        tokens_in=3200,
        tokens_out=900,
        cost_usd=0.0025,
    )
    store.upsert_swarm_member(
        swarm_id,
        "idle-reviewer",
        role="Reviewer",
        model="deepseek-chat",
        provider="deepseek",
        status="waiting",
        workspace_mode="inherit",
        workspace_path="c:/dev2",
        brief="Standby reviewer with zero logs",
    )

    for seq_idx in range(1, total_board + 1):
        is_done = seq_idx == total_board
        sender = "worker-alpha" if seq_idx % 2 == 0 else "coordinator"
        mentions = ["coordinator"] if sender == "worker-alpha" else ["worker-alpha"]
        content = f"@coordinator [done] Finished item {seq_idx}" if is_done else f"Board message #{seq_idx}"
        store.append_swarm_board_message(
            msg_id=f"msg-{seq_idx}",
            swarm_id=swarm_id,
            sender=sender,
            mentions=mentions,
            refs=[seq_idx - 1] if seq_idx > 1 else [],
            content=content,
            reply_to_seq=seq_idx - 1 if seq_idx > 1 else None,
            is_done=is_done,
        )

    for idx in range(total_logs):
        if idx % 3 == 0:
            store.append_swarm_log(
                swarm_id,
                "coordinator",
                "thinking",
                {"step": idx + 1, "text": f"Coordinating step {idx + 1}"},
            )
        elif idx % 3 == 1:
            store.append_swarm_log(
                swarm_id,
                "worker-alpha",
                "tool_call",
                {"step": idx + 1, "tool": "read_file", "arguments": {"path": f"file_{idx}.py"}},
            )
        else:
            store.append_swarm_log(
                swarm_id,
                "worker-alpha",
                "tool_result",
                {
                    "step": idx + 1,
                    "tool": "read_file",
                    "success": True,
                    "output": f"```python\nprint({idx})\n```",
                },
            )

    # Include a log sender not registered in swarm_members (e.g. user board post)
    store.append_swarm_log(
        swarm_id,
        "user",
        "swarm_board",
        {"seq": 1, "sender": "user", "content": "Please export everything."},
    )


def test_sqlite_store_limit_none_fetches_all_rows(tmp_path: Path):
    store = SQLiteStore(tmp_path / "store_limit.db")
    try:
        _seed_rich_swarm(store, swarm_id="sw_limit", total_logs=245, total_board=215)

        # Default limit=200 stays backward-compatible
        assert len(store.read_swarm_board("sw_limit")) == 200
        assert len(store.get_swarm_logs("sw_limit")) == 200

        # limit=None returns every single row in ascending order
        all_board = store.read_swarm_board("sw_limit", limit=None)
        assert len(all_board) == 215
        assert [m["seq"] for m in all_board] == list(range(1, 216))

        all_logs = store.get_swarm_logs("sw_limit", limit=None)
        assert len(all_logs) == 246  # 245 + 1 user log
        assert [entry["id"] for entry in all_logs] == sorted(entry["id"] for entry in all_logs)

        alpha_logs = store.get_swarm_logs("sw_limit", member_name="worker-alpha", limit=None)
        assert len(alpha_logs) == 163
        assert all(entry["member_name"] == "worker-alpha" for entry in alpha_logs)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_export_single_json_untruncated(tmp_path: Path):
    store = SQLiteStore(tmp_path / "export_json.db")
    _seed_rich_swarm(store, swarm_id="sw_json", total_logs=240, total_board=210)
    app.dependency_overrides[get_sqlite_store] = lambda: store

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            res = await client.get("/api/swarm/sw_json/logs/export")
            assert res.status_code == 200
            assert res.headers["content-type"].startswith("application/json")
            assert res.headers["content-disposition"] == 'attachment; filename="swarm_sw_json_logs.json"'

            data = res.json()
            assert {"exported_at", "swarm", "members", "board", "logs", "logs_by_member"}.issubset(data.keys())
            assert data["swarm"]["swarm_id"] == "sw_json"
            assert len(data["members"]) == 3
            assert len(data["board"]) == 210
            assert len(data["logs"]) == 241
            assert len(data["logs_by_member"]["coordinator"]) == 80
            assert len(data["logs_by_member"]["worker-alpha"]) == 160
            assert data["logs_by_member"]["idle-reviewer"] == []
            assert len(data["logs_by_member"]["user"]) == 1
    finally:
        app.dependency_overrides.clear()
        store.close()


@pytest.mark.asyncio
async def test_export_single_markdown(tmp_path: Path):
    store = SQLiteStore(tmp_path / "export_md.db")
    _seed_rich_swarm(store, swarm_id="sw_md", total_logs=225, total_board=12)
    app.dependency_overrides[get_sqlite_store] = lambda: store

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            res = await client.get("/api/swarm/sw_md/logs/export?mode=single&format=markdown")
            assert res.status_code == 200
            assert res.headers["content-type"].startswith("text/markdown")
            assert res.headers["content-disposition"] == 'attachment; filename="swarm_sw_md_logs.md"'

            md = res.text
            assert "# Swarm Export: Full Export Swarm" in md
            assert "## Swarm Overview" in md
            assert "## Member Roster & Usage" in md
            assert "## Board Transcript" in md
            assert "## Chronological Tool & Thinking Logs" in md
            assert "## Logs by Member" in md
            assert "Total log events: **226**" in md
            assert "worker-alpha" in md
            assert "idle-reviewer" in md
            assert "Coordinating step 1" in md
            assert "````text" in md  # Safe fence around nested ```python output
    finally:
        app.dependency_overrides.clear()
        store.close()


@pytest.mark.asyncio
async def test_export_split_zip_contents_and_member_filter(tmp_path: Path):
    store = SQLiteStore(tmp_path / "export_zip.db")
    _seed_rich_swarm(store, swarm_id="sw_zip", total_logs=230, total_board=205)
    app.dependency_overrides[get_sqlite_store] = lambda: store

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            res = await client.get("/api/swarm/sw_zip/logs/export?mode=split")
            assert res.status_code == 200
            assert res.headers["content-type"] == "application/zip"
            assert res.headers["content-disposition"] == 'attachment; filename="swarm_sw_zip_logs.zip"'

            with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
                names = set(zf.namelist())
                expected = {
                    "swarm.json",
                    "board.json",
                    "board.md",
                    "README.txt",
                    "members/coordinator.json",
                    "members/coordinator.md",
                    "members/worker-alpha.json",
                    "members/worker-alpha.md",
                    "members/idle-reviewer.json",
                    "members/idle-reviewer.md",
                    "members/user.json",
                    "members/user.md",
                }
                assert expected.issubset(names)

                swarm_doc = json.loads(zf.read("swarm.json"))
                assert swarm_doc["swarm"]["swarm_id"] == "sw_zip"
                assert len(swarm_doc["steps"]) == 3
                assert len(swarm_doc["members"]) == 3

                board_doc = json.loads(zf.read("board.json"))
                assert board_doc["message_count"] == 205
                assert len(board_doc["messages"]) == 205

                board_md = zf.read("board.md").decode("utf-8")
                assert "#205" in board_md

                readme_txt = zf.read("README.txt").decode("utf-8")
                assert "members/worker-alpha.json" in readme_txt
                assert "members/idle-reviewer.md" in readme_txt

                alpha_doc = json.loads(zf.read("members/worker-alpha.json"))
                assert alpha_doc["member"] == "worker-alpha"
                assert alpha_doc["log_count"] == 153
                assert len(alpha_doc["logs"]) == 153

                idle_md = zf.read("members/idle-reviewer.md").decode("utf-8")
                assert "No log events recorded for this member" in idle_md

            # Filtered split ZIP: only requested member under members/
            filtered_res = await client.get("/api/swarm/sw_zip/logs/export?mode=split&format=markdown&member=worker-alpha")
            assert filtered_res.status_code == 200
            with zipfile.ZipFile(io.BytesIO(filtered_res.content)) as zf:
                member_files = sorted(n for n in zf.namelist() if n.startswith("members/"))
                assert member_files == ["members/worker-alpha.json", "members/worker-alpha.md"]
                assert "swarm.json" in zf.namelist()
                assert "board.json" in zf.namelist()
                assert "board.md" in zf.namelist()
                assert "README.txt" in zf.namelist()
    finally:
        app.dependency_overrides.clear()
        store.close()


@pytest.mark.asyncio
async def test_export_member_filter_and_error_responses(tmp_path: Path):
    store = SQLiteStore(tmp_path / "export_errors.db")
    _seed_rich_swarm(store, swarm_id="sw:safe 1", total_logs=10, total_board=3)
    app.dependency_overrides[get_sqlite_store] = lambda: store

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Filtered single JSON + sanitized filename
            res = await client.get("/api/swarm/sw:safe 1/logs/export?mode=single&format=json&member=coordinator")
            assert res.status_code == 200
            assert res.headers["content-disposition"] == 'attachment; filename="swarm_sw_safe_1_logs.json"'
            data = res.json()
            assert list(data["logs_by_member"].keys()) == ["coordinator"]
            assert all(entry["member_name"] == "coordinator" for entry in data["logs"])

            # Filter to member with 0 logs
            idle_res = await client.get("/api/swarm/sw:safe 1/logs/export?member=idle-reviewer")
            assert idle_res.status_code == 200
            idle_data = idle_res.json()
            assert idle_data["logs"] == []
            assert idle_data["logs_by_member"] == {"idle-reviewer": []}

            # Unknown swarm -> 404
            missing = await client.get("/api/swarm/does_not_exist/logs/export")
            assert missing.status_code == 404

            # Invalid mode / format / filter -> 422
            bad_mode = await client.get("/api/swarm/sw:safe 1/logs/export?mode=tarball")
            assert bad_mode.status_code == 422

            bad_format = await client.get("/api/swarm/sw:safe 1/logs/export?format=xml")
            assert bad_format.status_code == 422

            bad_filter = await client.get("/api/swarm/sw:safe 1/logs/export?filter=bogus")
            assert bad_filter.status_code == 422
    finally:
        app.dependency_overrides.clear()
        store.close()


def test_log_filter_raw_mode_preserves_all_entries():
    from app.swarm.log_filter import filter_swarm_logs

    sample = [
        {"id": 1, "member_name": "coord", "event_type": "thinking", "payload": {"step": 1, "text": "hmm"}},
        {"id": 2, "member_name": "w1", "event_type": "tool_call", "payload": {"step": 1, "tool": "read_file", "arguments": {"path": "a.py"}}},
        {"id": 3, "member_name": "w1", "event_type": "tool_result", "payload": {"step": 1, "tool": "read_file", "success": True, "output": "ok"}},
    ]
    kept, stats = filter_swarm_logs(sample, mode="raw")
    assert kept == sample
    assert stats == {"total_logs": 3, "kept_logs": 3, "excluded_logs": 0}


def test_log_filter_important_rules_two_pass_and_summarization():
    from app.swarm.log_filter import (
        HIGH_SIGNAL_TOOLS,
        KEEP_EVENT_TYPES,
        ROUTINE_READ_TOOLS,
        filter_swarm_logs,
    )

    large_content = "\n".join(f"line_{i} = {i}" for i in range(60))
    assert len(large_content) > 400
    small_content = "x = 1\ny = 2\n"

    logs = [
        # Excluded noise
        {"id": 1, "member_name": "coord", "event_type": "thinking", "payload": {"step": 1, "text": "planning"}},
        {"id": 2, "member_name": "w1", "event_type": "thought", "payload": {"step": 1, "thought": "thinking"}},
        # Routine successful read -> excluded
        {"id": 3, "member_name": "w1", "event_type": "tool_call", "payload": {"step": 2, "tool": "read_file", "arguments": {"path": "a.py"}}},
        {"id": 4, "member_name": "w1", "event_type": "tool_result", "payload": {"step": 2, "tool": "read_file", "success": True, "output": "file body"}},
        # Failed routine read -> 2-pass pairing keeps BOTH call and result
        {"id": 5, "member_name": "w1", "event_type": "tool_call", "payload": {"step": 3, "tool": "read_file", "arguments": {"path": "missing.py"}}},
        {"id": 6, "member_name": "w1", "event_type": "tool_result", "payload": {"step": 3, "tool": "read_file", "success": False, "output": "File not found"}},
        # Routine read with special keywords -> keeps BOTH call and result
        {"id": 7, "member_name": "w1", "event_type": "tool_call", "payload": {"step": 4, "tool": "read_file", "arguments": {"path": "a.py"}}},
        {"id": 8, "member_name": "w1", "event_type": "tool_result", "payload": {"step": 4, "tool": "read_file", "success": True, "output": "[cached] Already read a.py lines 1-250"}},
        {"id": 9, "member_name": "w1", "event_type": "tool_call", "payload": {"iteration": 5, "tool": "search_code", "arguments": {"query": "foo"}}},
        {"id": 10, "member_name": "w1", "event_type": "tool_result", "payload": {"iteration": 5, "tool": "search_code", "success": True, "output": "LOOP DETECTED: repeated search"}},
        {"id": 11, "member_name": "coord", "event_type": "tool_call", "payload": {"step": 6, "tool": "swarm_status", "arguments": {}}},
        {"id": 12, "member_name": "coord", "event_type": "tool_result", "payload": {"step": 6, "tool": "swarm_status", "success": True, "output": "LANDING RESERVE active"}},
        # Oversized create_file + edit_file summarization + small write preserved verbatim
        {"id": 13, "member_name": "w1", "event_type": "tool_call", "payload": {"step": 7, "tool": "create_file", "arguments": {"path": "big.py", "content": large_content}}},
        {"id": 14, "member_name": "w1", "event_type": "tool_result", "payload": {"step": 7, "tool": "create_file", "success": True, "output": "Created big.py"}},
        {"id": 15, "member_name": "w1", "event_type": "tool_call", "payload": {"step": 8, "tool": "edit_file", "arguments": {"path": "big.py", "target": large_content, "replacement": large_content}}},
        {"id": 16, "member_name": "w1", "event_type": "tool_call", "payload": {"step": 9, "tool": "write_file", "arguments": {"path": "small.py", "content": small_content}}},
    ]

    next_id = 17
    # Add one of each lifecycle event type
    for ev in sorted(KEEP_EVENT_TYPES):
        logs.append({"id": next_id, "member_name": "coord", "event_type": ev, "payload": {"step": next_id, "text": f"ev:{ev}"}})
        next_id += 1

    # Add one successful call+result for every routine read tool (all should be excluded)
    for r_tool in sorted(ROUTINE_READ_TOOLS):
        logs.append({"id": next_id, "member_name": "w2", "event_type": "tool_call", "payload": {"step": next_id, "tool": r_tool, "arguments": {}}})
        logs.append({"id": next_id + 1, "member_name": "w2", "event_type": "tool_result", "payload": {"step": next_id, "tool": r_tool, "success": True, "output": "routine ok"}})
        next_id += 2

    # Add one call+result for every high-signal tool (all should be kept)
    for hs_tool in sorted(HIGH_SIGNAL_TOOLS):
        logs.append({"id": next_id, "member_name": "w2", "event_type": "tool_call", "payload": {"step": next_id, "tool": hs_tool, "arguments": {}}})
        logs.append({"id": next_id + 1, "member_name": "w2", "event_type": "tool_result", "payload": {"step": next_id, "tool": hs_tool, "success": True, "output": "hs ok"}})
        next_id += 2

    kept, stats = filter_swarm_logs(logs, mode="important")
    kept_ids = {item["id"] for item in kept}

    assert stats["total_logs"] == len(logs)
    assert stats["kept_logs"] == len(kept)
    assert stats["excluded_logs"] == len(logs) - len(kept)

    # Thinking and routine successful reads excluded
    assert 1 not in kept_ids
    assert 2 not in kept_ids
    assert 3 not in kept_ids
    assert 4 not in kept_ids

    # Paired failed/keyword reads kept
    for req_id in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):
        assert req_id in kept_ids

    # Check summarization without mutating input
    assert logs[12]["payload"]["arguments"]["content"] == large_content
    create_entry = next(item for item in kept if item["id"] == 13)
    summarized_content = create_entry["payload"]["arguments"]["content"]
    assert summarized_content.startswith(f"[omitted {len(large_content)} chars, 60 lines]")
    assert large_content[:160] in summarized_content

    edit_entry = next(item for item in kept if item["id"] == 15)
    assert edit_entry["payload"]["arguments"]["target"].startswith(f"[omitted {len(large_content)} chars, 60 lines]")
    assert edit_entry["payload"]["arguments"]["replacement"].startswith(f"[omitted {len(large_content)} chars, 60 lines]")

    small_entry = next(item for item in kept if item["id"] == 16)
    assert small_entry["payload"]["arguments"]["content"] == small_content

    # All KEEP_EVENT_TYPES kept
    kept_event_types = {item["event_type"] for item in kept}
    assert KEEP_EVENT_TYPES.issubset(kept_event_types)

    # Every routine tool with normal success was excluded (w2 had only routine & high-signal tools)
    w2_kept_tools = {
        item["payload"]["tool"]
        for item in kept
        if item["member_name"] == "w2"
    }
    assert w2_kept_tools == set(HIGH_SIGNAL_TOOLS)


@pytest.mark.asyncio
async def test_export_important_only_json_markdown_and_split_zip(tmp_path: Path):
    store = SQLiteStore(tmp_path / "export_important.db")
    swarm_id = "sw_imp_1"
    store.create_swarm(
        swarm_id=swarm_id,
        session_id="sess_imp",
        title="Important Filter Swarm",
        goal="Verify important-only export across all formats",
        workspace_root="c:/dev2",
        coordinator_model="deepseek:deepseek-chat",
        status="completed",
    )
    store.upsert_swarm_member(
        swarm_id, "coordinator", role="Coordinator", model="deepseek-chat", provider="deepseek",
        status="waiting", workspace_mode="inherit", workspace_path="c:/dev2",
    )
    store.upsert_swarm_member(
        swarm_id, "worker-alpha", role="Implementer", model="deepseek-chat", provider="deepseek",
        status="waiting", workspace_mode="branch", workspace_path="c:/dev2/.localforge/swarms/worker-alpha",
    )
    store.append_swarm_board_message(
        msg_id="b1", swarm_id=swarm_id, sender="worker-alpha", mentions=["coordinator"],
        refs=[], content="@coordinator [done] Fixed tests", is_done=True,
    )

    huge_code = "\n".join(f"def fn_{i}(): return {i}" for i in range(40))
    # 1. Thinking noise (excluded)
    store.append_swarm_log(swarm_id, "coordinator", "thinking", {"step": 1, "text": "verbose internal thought"})
    # 2. Routine successful read (excluded)
    store.append_swarm_log(swarm_id, "worker-alpha", "tool_call", {"step": 1, "tool": "read_file", "arguments": {"path": "ok.py"}})
    store.append_swarm_log(swarm_id, "worker-alpha", "tool_result", {"step": 1, "tool": "read_file", "success": True, "output": "ok contents"})
    # 3. Failed routine read (both call & result kept)
    store.append_swarm_log(swarm_id, "worker-alpha", "tool_call", {"step": 2, "tool": "read_file", "arguments": {"path": "missing.py"}})
    store.append_swarm_log(swarm_id, "worker-alpha", "tool_result", {"step": 2, "tool": "read_file", "success": False, "output": "No such file"})
    # 4. Large write (kept & summarized)
    store.append_swarm_log(swarm_id, "worker-alpha", "tool_call", {"step": 3, "tool": "create_file", "arguments": {"path": "mod.py", "content": huge_code}})
    store.append_swarm_log(swarm_id, "worker-alpha", "tool_result", {"step": 3, "tool": "create_file", "success": True, "output": "Created mod.py"})
    # 5. Lifecycle guard event (kept)
    store.append_swarm_log(swarm_id, "coordinator", "phase_transition", {"step": 4, "from": "EXPLORE", "to": "EDIT"})
    store.append_swarm_log(swarm_id, "worker-alpha", "loop_abort", {"step": 5, "text": "Aborted loop"})

    app.dependency_overrides[get_sqlite_store] = lambda: store
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Default raw mode remains completely untouched (9 logs)
            raw_res = await client.get(f"/api/swarm/{swarm_id}/logs/export")
            assert raw_res.status_code == 200
            assert raw_res.headers["content-disposition"] == f'attachment; filename="swarm_{swarm_id}_logs.json"'
            raw_data = raw_res.json()
            assert "filter" not in raw_data
            assert len(raw_data["logs"]) == 9
            assert raw_data["logs"][5]["payload"]["arguments"]["content"] == huge_code

            # filter=important single JSON
            imp_res = await client.get(f"/api/swarm/{swarm_id}/logs/export?filter=important")
            assert imp_res.status_code == 200
            assert imp_res.headers["content-disposition"] == f'attachment; filename="swarm_{swarm_id}_important_logs.json"'
            imp_data = imp_res.json()
            assert imp_data["filter"] == "important"
            assert imp_data["filter_stats"] == {"total_logs": 9, "kept_logs": 6, "excluded_logs": 3}
            assert len(imp_data["board"]) == 1
            assert len(imp_data["logs"]) == 6
            assert all(entry["event_type"] != "thinking" for entry in imp_data["logs"])
            # Successful ok.py read_file was excluded; failed missing.py read_file call+result were kept
            read_paths = [
                entry["payload"]["arguments"]["path"]
                for entry in imp_data["logs"]
                if entry["event_type"] == "tool_call" and entry["payload"].get("tool") == "read_file"
            ]
            assert read_paths == ["missing.py"]
            create_call = next(
                entry for entry in imp_data["logs"]
                if entry["event_type"] == "tool_call" and entry["payload"].get("tool") == "create_file"
            )
            assert create_call["payload"]["arguments"]["content"].startswith(f"[omitted {len(huge_code)} chars, 40 lines]")

            # important_only=true single Markdown
            md_res = await client.get(f"/api/swarm/{swarm_id}/logs/export?mode=single&format=markdown&important_only=true")
            assert md_res.status_code == 200
            assert md_res.headers["content-disposition"] == f'attachment; filename="swarm_{swarm_id}_important_logs.md"'
            md_text = md_res.text
            assert "- **Filter:** important (kept 6 of 9 log events)" in md_text
            assert "verbose internal thought" not in md_text
            assert "ok contents" not in md_text
            assert "No such file" in md_text
            assert "Aborted loop" in md_text

            # filter=important split ZIP
            zip_res = await client.get(f"/api/swarm/{swarm_id}/logs/export?mode=split&filter=important")
            assert zip_res.status_code == 200
            assert zip_res.headers["content-disposition"] == f'attachment; filename="swarm_{swarm_id}_important_logs.zip"'
            with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
                swarm_doc = json.loads(zf.read("swarm.json"))
                assert swarm_doc["filter"] == "important"
                assert swarm_doc["filter_stats"] == {"total_logs": 9, "kept_logs": 6, "excluded_logs": 3}
                readme_txt = zf.read("README.txt").decode("utf-8")
                assert "Filter opt: important (kept 6 of 9 log events; excluded 3)" in readme_txt
                board_doc = json.loads(zf.read("board.json"))
                assert board_doc["message_count"] == 1
                alpha_doc = json.loads(zf.read("members/worker-alpha.json"))
                assert alpha_doc["filter"] == "important"
                assert alpha_doc["log_count"] == 5
                coord_doc = json.loads(zf.read("members/coordinator.json"))
                assert coord_doc["log_count"] == 1

            # Member filter + important_only
            member_res = await client.get(f"/api/swarm/{swarm_id}/logs/export?member=worker-alpha&important_only=true")
            assert member_res.status_code == 200
            member_data = member_res.json()
            assert member_data["member"] == "worker-alpha"
            assert member_data["filter"] == "important"
            assert member_data["filter_stats"] == {"total_logs": 7, "kept_logs": 5, "excluded_logs": 2}
    finally:
        app.dependency_overrides.clear()
        store.close()
