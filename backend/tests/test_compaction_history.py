"""Unit tests for worker message compaction, tool-pair integrity, and anti-amnesia checkpoints."""
from __future__ import annotations

import json

from app.orchestrator.tool_helpers import append_tool_turn_to_history, compact_worker_messages


def _tool_call(call_id: str, name: str, args: dict | str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": args if isinstance(args, str) else json.dumps(args),
        },
    }


def _tool_msg(call_id: str, name: str, content: str) -> dict:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "tool_name": name,
        "content": content,
    }


def _assert_valid_tool_pairing(messages: list[dict]) -> None:
    """Assert every tool message follows a matching assistant.tool_calls turn and no tool_calls are orphaned."""
    pending_ids: list[str] = []
    saw_assistant_for_unkeyed = False
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant":
            assert not pending_ids, f"Unanswered tool_calls {pending_ids} before assistant at index {idx}"
            tool_calls = msg.get("tool_calls") or []
            pending_ids = [str(tc.get("id") or "") for tc in tool_calls if tc.get("id")]
            saw_assistant_for_unkeyed = bool(tool_calls) and not pending_ids
        elif role == "tool":
            assert idx > 0, "Orphan tool message at index 0"
            prev_role = messages[idx - 1].get("role")
            assert prev_role == "tool" or (prev_role == "assistant" and messages[idx - 1].get("tool_calls")), (
                f"Orphan tool message at index {idx} preceded by role={prev_role}"
            )
            tc_id = str(msg.get("tool_call_id") or "")
            if tc_id and pending_ids:
                assert tc_id in pending_ids, f"Unexpected tool_call_id={tc_id} at index {idx}"
                pending_ids.remove(tc_id)
            elif saw_assistant_for_unkeyed:
                pass
            else:
                raise AssertionError(f"Tool message at index {idx} has no open assistant tool_calls")
        else:
            assert not pending_ids, f"Unanswered tool_calls {pending_ids} before role={role} at index {idx}"
            saw_assistant_for_unkeyed = False


def test_compaction_threshold_preserves_initial_prompt_and_tail():
    """Verify compaction is a no-op <= max_messages and preserves system+brief and recent tail above it."""
    msgs: list[dict] = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Initial worker brief"},
    ]
    for i in range(12):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [_tool_call(f"c{i}", "read_file", {"path": f"f{i}.py"})]})
        msgs.append(_tool_msg(f"c{i}", "read_file", f"File: f{i}.py (Lines 1-10 of 10)\npass"))

    assert len(msgs) == 26
    assert compact_worker_messages(msgs, max_messages=26, keep_tail=12) is msgs

    # Adding one more turn pushes len(msgs) to 28 > 26 and triggers compaction.
    msgs.append({"role": "assistant", "content": "", "tool_calls": [_tool_call("c12", "read_file", {"path": "f12.py"})]})
    msgs.append(_tool_msg("c12", "read_file", "File: f12.py (Lines 1-10 of 10)\npass"))

    compacted = compact_worker_messages(msgs, max_messages=26, keep_tail=12)
    assert len(compacted) < len(msgs)
    assert compacted[0] == {"role": "system", "content": "System prompt"}
    assert compacted[1] == {"role": "user", "content": "Initial worker brief"}
    assert compacted[-12:] == msgs[-12:]
    _assert_valid_tool_pairing(compacted)


def test_compaction_never_orphans_tools_when_keep_tail_lands_mid_turn():
    """Verify keep_tail landing inside a multi-tool turn backs up to the assistant message."""
    msgs: list[dict] = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Brief"},
    ]
    # 10 single-call turns -> indices 2..21
    for i in range(10):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [_tool_call(f"pre_{i}", "read_file", {"path": f"pre_{i}.py"})]})
        msgs.append(_tool_msg(f"pre_{i}", "read_file", "ok"))

    # Multi-tool turn at indices 22..26 (1 assistant + 4 tool results)
    multi_calls = [_tool_call(f"m_{k}", "read_file", {"path": f"m_{k}.py"}) for k in range(4)]
    msgs.append({"role": "assistant", "content": "Reading batch", "tool_calls": multi_calls})
    for k in range(4):
        msgs.append(_tool_msg(f"m_{k}", "read_file", f"content {k}"))

    # One trailing turn at indices 27..28
    msgs.append({"role": "assistant", "content": "", "tool_calls": [_tool_call("last", "edit_file", {"path": "app.py"})]})
    msgs.append(_tool_msg("last", "edit_file", "Successfully applied edit to 'app.py'."))

    # len(msgs) == 29; keep_tail=4 puts target_cut=25 (right in the middle of m_0..m_3 tools).
    compacted = compact_worker_messages(msgs, max_messages=20, keep_tail=4)
    _assert_valid_tool_pairing(compacted)
    # The entire multi-tool turn (indices 22..26) plus trailing turn (27..28) must be preserved in tail.
    assert compacted[-7:] == msgs[22:]

    # Also test unkeyed tool_calls (no id field) and edge keep_tail=0 without IndexError.
    unkeyed = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Brief"},
    ]
    for i in range(12):
        unkeyed.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"u{i}a.py"})}},
                {"type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"u{i}b.py"})}},
            ],
        })
        unkeyed.append({"role": "tool", "name": "read_file", "content": "ok"})
        unkeyed.append({"role": "tool", "name": "read_file", "content": "ok"})

    compacted_unkeyed = compact_worker_messages(unkeyed, max_messages=20, keep_tail=2)
    _assert_valid_tool_pairing(compacted_unkeyed)

    compacted_zero_tail = compact_worker_messages(msgs, max_messages=20, keep_tail=0)
    _assert_valid_tool_pairing(compacted_zero_tail)


def test_compaction_summary_preserves_reads_writes_status_checks_and_anti_repeat():
    """Verify checkpoint deduplicates reads/writes, tracks pass/fail outcomes, and keeps latest checks."""
    msgs: list[dict] = [
        {"role": "system", "content": "You are worker"},
        {"role": "user", "content": "Build deepdive service"},
    ]

    # Turn 1: Repeated read_file calls (including backslash + ./ variants) and a missing read
    append_tool_turn_to_history(
        msgs,
        text="",
        thinking_parts=[],
        valid_calls=[
            _tool_call("r1", "read_file", {"path": "backend/app/api/routes.py", "start_line": 1, "end_line": 250}),
            _tool_call("r2", "read_file", {"path": r".\backend\app\api\routes.py", "start_line": 251, "end_line": 500}),
            _tool_call("r3", "read_file", {"path": "backend/app/missing.py"}),
        ],
        tool_observations=[
            ("r1", "read_file", "File: backend/app/api/routes.py (Lines 1-250 of 400)\n..."),
            ("r2", "read_file", "File: backend/app/api/routes.py (Lines 251-400 of 400)\n..."),
            ("r3", "read_file", "File not found: backend/app/missing.py"),
        ],
        deferred_errors=[],
    )

    # Turn 2: create_file + append_file chunked writes (succeeded)
    append_tool_turn_to_history(
        msgs,
        text="",
        thinking_parts=[],
        valid_calls=[_tool_call("w1", "create_file", {"path": "backend/app/services/deepdive.py", "content": "a"})],
        tool_observations=[("w1", "create_file", "Successfully created 'backend/app/services/deepdive.py'.")],
        deferred_errors=[],
    )
    append_tool_turn_to_history(
        msgs,
        text="",
        thinking_parts=[],
        valid_calls=[_tool_call("w2", "append_file", {"path": "backend/app/services/deepdive.py", "content": "b"})],
        tool_observations=[("w2", "append_file", "Successfully appended 10 chars to 'backend/app/services/deepdive.py' (total 11 chars, 2 lines).")],
        deferred_errors=[],
    )

    # Turn 3: edit_file failed first, then succeeded later; write_file failed and remained failed
    append_tool_turn_to_history(
        msgs,
        text="",
        thinking_parts=[],
        valid_calls=[
            _tool_call("e1", "edit_file", {"path": "backend/app/api/routes.py", "target": "x", "replacement": "y"}),
            _tool_call("w3", "create_file", {"path": "backend/app/schemas.py", "content": "x"}),
        ],
        tool_observations=[
            ("e1", "edit_file", "Target snippet not found in 'backend/app/api/routes.py'."),
            ("w3", "create_file", "File 'backend/app/schemas.py' already exists. Use write_file or edit_file instead."),
        ],
        deferred_errors=[],
    )
    append_tool_turn_to_history(
        msgs,
        text="",
        thinking_parts=[],
        valid_calls=[_tool_call("e2", "edit_file", {"path": "backend/app/api/routes.py", "target": "z", "replacement": "w"})],
        tool_observations=[("e2", "edit_file", "Successfully applied edit to 'backend/app/api/routes.py'.")],
        deferred_errors=[],
    )

    # Turn 4 & 5: checks run — earlier pytest fail overwritten by later pytest pass; run_python_file fail kept
    append_tool_turn_to_history(
        msgs,
        text="",
        thinking_parts=[],
        valid_calls=[
            _tool_call("chk1", "run_checks", {"tool": "pytest", "target": "backend/tests/test_deepdive.py"}),
            _tool_call("py1", "run_python_file", {"path": "_probe.py"}),
        ],
        tool_observations=[
            ("chk1", "run_checks", "Command completed (exit code 1, 0.4s):\nFAILED test_deepdive.py::test_x\n1 failed, 2 passed in 0.4s"),
            ("py1", "run_python_file", "Command completed (exit code 1, 0.1s):\nTraceback (most recent call last):\n  File \"_probe.py\", line 1\nModuleNotFoundError: No module named 'app'"),
        ],
        deferred_errors=[],
    )
    append_tool_turn_to_history(
        msgs,
        text="",
        thinking_parts=[],
        valid_calls=[
            _tool_call("chk2", "run_checks", {"tool": "pytest", "target": "backend/tests/test_deepdive.py"}),
            _tool_call("chk3", "run_checks", {"tool": "ruff", "target": "backend/app"}),
        ],
        tool_observations=[
            ("chk2", "run_checks", "Command completed (exit code 0, 0.5s):\n3 passed in 0.50s"),
            ("chk3", "run_checks", "Command completed (exit code 0, 0.2s):\nAll checks passed!"),
        ],
        deferred_errors=[],
    )

    # Tail turns (enough to exceed max_messages)
    for k in range(6):
        append_tool_turn_to_history(
            msgs,
            text="",
            thinking_parts=[],
            valid_calls=[_tool_call(f"tail_{k}", "read_file", {"path": f"tail_{k}.py"})],
            tool_observations=[(f"tail_{k}", "read_file", "ok")],
            deferred_errors=[],
        )

    compacted = compact_worker_messages(msgs, max_messages=24, keep_tail=12)
    _assert_valid_tool_pairing(compacted)

    checkpoint = compacted[3]["content"]
    assert compacted[3]["role"] == "user"
    assert "COMPACTED WORKER PROGRESS CHECKPOINT" in checkpoint

    # Deduplicated read paths
    assert checkpoint.count("backend/app/api/routes.py") <= 2  # once in read, once in created/edited
    read_line = next(line for line in checkpoint.splitlines() if line.startswith("Files already read:"))
    assert read_line.count("backend/app/api/routes.py") == 1
    assert "backend/app/missing.py (not found)" in read_line

    # Deduplicated created/edited paths with succeeded/failed outcomes
    write_line = next(line for line in checkpoint.splitlines() if line.startswith("Files created/edited:"))
    assert "backend/app/services/deepdive.py (create_file+append_file: succeeded)" in write_line
    assert "backend/app/api/routes.py (edit_file: succeeded)" in write_line
    assert "backend/app/schemas.py (create_file: failed)" in write_line

    # Latest check outcomes (old pytest failure replaced by latest pass)
    checks_line = next(line for line in checkpoint.splitlines() if line.startswith("Checks run (latest):"))
    assert "run_checks(pytest, backend/tests/test_deepdive.py) -> PASS: 3 passed in 0.50s" in checks_line
    assert "1 failed" not in checks_line
    assert "run_checks(ruff, backend/app) -> PASS: All checks passed!" in checks_line
    assert "run_python_file(_probe.py) -> FAIL (exit code 1): ModuleNotFoundError: No module named 'app'" in checks_line

    # Anti-repeat reminder
    assert "Do NOT re-read, recreate, or duplicate files listed above" in checkpoint


def test_multi_round_compaction_carries_forward_state_and_bounds_size():
    """Verify repeated compaction across 70+ turns retains round-1 files without blowing up size."""
    msgs: list[dict] = [
        {"role": "system", "content": "Worker system"},
        {"role": "user", "content": "Initial task"},
    ]

    for turn in range(60):
        if turn == 0:
            msgs.append({"role": "user", "content": "BOARD MESSAGE #4 from @coordinator: stick to deepdive.py"})
        calls = [
            _tool_call(f"r_{turn}", "read_file", {"path": f"src/mod_{turn}.py"}),
            _tool_call(f"w_{turn}", "write_file", {"path": f"out/gen_{turn}.py", "content": "x"}),
        ]
        obs = [
            (f"r_{turn}", "read_file", "ok"),
            (f"w_{turn}", "write_file", f"Successfully wrote 'out/gen_{turn}.py'."),
        ]
        if turn == 1:
            calls.append(_tool_call("chk_early", "run_checks", {"tool": "py_compile", "target": "out/gen_0.py"}))
            obs.append(("chk_early", "run_checks", "Command completed (exit code 0, 0.1s):\nok"))
        append_tool_turn_to_history(msgs, text="", thinking_parts=[], valid_calls=calls, tool_observations=obs, deferred_errors=[])
        msgs = compact_worker_messages(msgs, max_messages=26, keep_tail=12)

    _assert_valid_tool_pairing(msgs)
    assert len(msgs) <= 26

    checkpoints = [m["content"] for m in msgs if isinstance(m.get("content"), str) and "COMPACTED WORKER PROGRESS CHECKPOINT" in m["content"]]
    assert len(checkpoints) == 1
    cp = checkpoints[0]

    # Size must remain tightly bounded even after 60 turns
    assert len(cp) < 4500
    # Carried-forward check and board wakeup from round 1 must still be present, plus recent files
    assert "BOARD MESSAGE #4" in cp
    assert "run_checks(py_compile, out/gen_0.py) -> PASS" in cp
    assert "out/gen_45.py (write_file: succeeded)" in cp
    assert "src/mod_45.py" in cp


def test_compaction_coordinator_caller_and_user_tail_bridge():
    """Verify coordinator call pattern (max_messages=28, keep_tail=14) and user-start tail bridge."""
    # 1. Coordinator pattern with swarm_add + board wakeups in dropped middle
    msgs: list[dict] = [
        {"role": "system", "content": "Coordinator system"},
        {"role": "user", "content": "Coordinate swarm"},
    ]
    for i in range(15):
        if i == 2:
            msgs.append({"role": "user", "content": "BOARD MESSAGE #10 from @worker-0: done"})
        append_tool_turn_to_history(
            msgs,
            text="",
            thinking_parts=[],
            valid_calls=[_tool_call(f"sa_{i}", "swarm_add", {"name": f"worker-{i}", "brief": "do work"})],
            tool_observations=[(f"sa_{i}", "swarm_add", f"Spawned worker-{i}")],
            deferred_errors=[],
        )

    compacted = compact_worker_messages(msgs, max_messages=28, keep_tail=14)
    _assert_valid_tool_pairing(compacted)
    assert len(compacted) < len(msgs)
    cp = compacted[3]["content"]
    assert "swarm_add(worker-0)" in cp
    assert "BOARD MESSAGE #10" in cp

    # 2. Fallback to user-cut boundary inserts assistant ack before user-start tail
    user_heavy: list[dict] = [
        {"role": "system", "content": "Worker system"},
        {"role": "user", "content": "Brief"},
    ]
    for j in range(20):
        user_heavy.append({"role": "user", "content": f"BOARD MESSAGE #{j + 1}: ping {j}"})
    append_tool_turn_to_history(
        user_heavy,
        text="",
        thinking_parts=[],
        valid_calls=[_tool_call("t1", "read_file", {"path": "final.py"})],
        tool_observations=[("t1", "read_file", "ok")],
        deferred_errors=[],
    )
    user_heavy.extend([{"role": "user", "content": f"Followup {k}"} for k in range(6)])

    compacted_user_tail = compact_worker_messages(user_heavy, max_messages=22, keep_tail=12)
    _assert_valid_tool_pairing(compacted_user_tail)
    assert len(compacted_user_tail) < len(user_heavy)
    assert compacted_user_tail[3]["role"] == "user"
    assert compacted_user_tail[4]["role"] == "assistant"
    assert compacted_user_tail[5]["role"] == "user"
