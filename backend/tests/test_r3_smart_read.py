"""Regression tests for R3 (AST/TS outline, read_symbol, read_files, dual-key cache) and R6 (CommandRunner tail)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config.settings import Settings
from app.context.outline import extract_file_outline, format_outline, resolve_symbol_range
from app.execution.command_runner import MAX_OUTPUT_CHARS, CommandRunner
from app.security.approval_manager import ApprovalManager
from app.tools.registry import CACHED_READ_TOOLS, ToolRegistry


def test_settings_r3_r4_defaults():
    s = Settings()
    assert s.swarm_read_file_lines == 400
    assert s.swarm_coord_landing_reserve_steps == 10


def test_outline_python_ast_and_syntax_fallback(tmp_path: Path):
    py_file = tmp_path / "service.py"
    py_file.write_text(
        "__all__ = ['exported_cfg', 'Service']\n"
        "MAX_RETRIES = 3\n"
        "DEFAULT_LIMIT: int = 50\n"
        "line_251 = 251\n"
        "exported_cfg = {'ok': True}\n\n"
        "class Service:\n"
        "    def __init__(self, name: str) -> None:\n"
        "        self.name = name\n\n"
        "    async def fetch(self, item_id: int) -> str:\n"
        "        return f'{self.name}:{item_id}'\n\n"
        "def helper(x: int) -> int:\n"
        "    return x + 1\n",
        encoding="utf-8",
    )

    symbols = extract_file_outline(py_file)
    names = [s.name for s in symbols]
    assert "MAX_RETRIES" in names
    assert "DEFAULT_LIMIT" in names
    assert "exported_cfg" in names
    assert "line_251" not in names  # lowercase non-exported var must NOT clutter outline
    assert "Service" in names
    assert "Service.__init__" in names
    assert "Service.fetch" in names
    assert "helper" in names

    assert resolve_symbol_range(py_file, "Service.fetch") == (11, 12)
    assert resolve_symbol_range(py_file, "fetch") == (11, 12)
    assert resolve_symbol_range(py_file, "helper") == (14, 15)

    # SyntaxError fallback
    broken = tmp_path / "broken.py"
    broken.write_text(
        "TOP_CONST = 10\n"
        "class Broken:\n"
        "    def method_a(self):\n"
        "        return 1\n"
        "def bad_syntax(:\n"
        "    pass\n",
        encoding="utf-8",
    )
    fallback_syms = extract_file_outline(broken)
    fallback_names = [s.name for s in fallback_syms]
    assert "TOP_CONST" in fallback_names
    assert "Broken" in fallback_names
    assert "Broken.method_a" in fallback_names


def test_outline_ts_tsx_extraction(tmp_path: Path):
    ts_file = tmp_path / "DeepDiveView.tsx"
    ts_file.write_text(
        "export const DEFAULT_RANGE = '30d';\n\n"
        "export interface DeepDiveProps {\n"
        "  accountId: string;\n"
        "  limit?: number;\n"
        "}\n\n"
        "export type ViewTab = 'summary' | 'categories';\n\n"
        "export enum SortOrder {\n"
        "  ASC = 'asc',\n"
        "  DESC = 'desc',\n"
        "}\n\n"
        "export const formatCurrency = (val: number) => {\n"
        "  return `$${val.toFixed(2)}`;\n"
        "};\n\n"
        "export class MetricsStore {\n"
        "  public async loadMetrics(id: string) {\n"
        "    return { id };\n"
        "  }\n"
        "}\n\n"
        "export default function DeepDiveView(\n"
        "  props: DeepDiveProps\n"
        ") {\n"
        "  return null;\n"
        "}\n",
        encoding="utf-8",
    )

    symbols = extract_file_outline(ts_file)
    by_name = {s.name: s for s in symbols}
    assert "DEFAULT_RANGE" in by_name
    assert by_name["DeepDiveProps"].start_line == 3 and by_name["DeepDiveProps"].end_line == 6
    assert "ViewTab" in by_name
    assert by_name["SortOrder"].start_line == 10 and by_name["SortOrder"].end_line == 13
    assert by_name["formatCurrency"].start_line == 15 and by_name["formatCurrency"].end_line == 17
    assert by_name["MetricsStore"].start_line == 19 and by_name["MetricsStore"].end_line == 23
    assert by_name["MetricsStore.loadMetrics"].start_line == 20 and by_name["MetricsStore.loadMetrics"].end_line == 22
    assert by_name["DeepDiveView"].start_line == 25 and by_name["DeepDiveView"].end_line == 29

    formatted = format_outline("DeepDiveView.tsx", 29, symbols)
    assert "[SYMBOL OUTLINE]" in formatted
    assert "L25-29:" in formatted


def test_ollama_tool_schemas_emit_array_and_new_read_tools(tmp_path: Path):
    assert {"read_file_outline", "read_symbol", "read_files"} <= CACHED_READ_TOOLS
    registry = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")
    assert registry.read_file_window_lines == 250

    schemas = {s["function"]["name"]: s["function"] for s in registry.get_ollama_tools()}
    assert "read_file_outline" in schemas
    assert "read_symbol" in schemas
    assert "read_files" in schemas

    read_files_props = schemas["read_files"]["parameters"]["properties"]
    assert read_files_props["paths"]["type"] == "array"
    assert read_files_props["paths"]["items"]["type"] == "string"

    read_sym_props = schemas["read_symbol"]["parameters"]["properties"]
    assert read_sym_props["context_lines"]["type"] == "integer"


@pytest.mark.asyncio
async def test_read_file_auto_outline_and_dual_key_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    lines = [f"# padding {i}" for i in range(1, 271)]
    lines.extend([
        "def target_bottom_fn(val: int) -> int:",
        "    return val * 2",
        "",
        "class BottomWorker:",
        "    def run(self) -> str:",
        "        return 'done'",
    ])
    (tmp_path / "big_mod.py").write_text("\n".join(lines) + "\n", encoding="utf-8")

    registry = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")

    read_calls = 0
    orig_read = registry.file_reader.read_file

    def spy_read(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(registry.file_reader, "read_file", spy_read)

    # Unbounded read_file on >250 line module appends [SYMBOL OUTLINE]
    r1 = await registry.execute_tool("read_file", {"path": "big_mod.py"})
    assert r1.success is True
    assert "Lines 1-250 of 276" in r1.output
    assert "[SYMBOL OUTLINE]" in r1.output
    assert "L271-272: def target_bottom_fn(val: int) -> int" in r1.output
    assert "L274-276: class BottomWorker" in r1.output
    calls_after_first = read_calls

    # Explicit start_line=1, end_line=250 hits the dual-populated read_cache
    r2 = await registry.execute_tool("read_file", {"path": "big_mod.py", "start_line": 1, "end_line": 250})
    assert r2.success is True
    assert r2.output.startswith("[cached]\n")
    assert read_calls == calls_after_first

    # Configurable swarm window (400 lines) reads all 276 lines in 1 call
    swarm_reg = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo", read_file_window_lines=400)
    r_swarm = await swarm_reg.execute_tool("read_file", {"path": "big_mod.py"})
    assert r_swarm.success is True
    assert "Lines 1-276 of 276" in r_swarm.output
    assert "[SYMBOL OUTLINE]" in r_swarm.output


@pytest.mark.asyncio
async def test_read_file_outline_read_symbol_and_read_files_batch(tmp_path: Path):
    (tmp_path / "alpha.py").write_text(
        "ALPHA_CONST = 42\n\n"
        "class Alpha:\n"
        "    def compute(self, x: int) -> int:\n"
        "        return x + ALPHA_CONST\n",
        encoding="utf-8",
    )
    (tmp_path / "beta.ts").write_text(
        "export interface BetaCfg {\n"
        "  enabled: boolean;\n"
        "}\n\n"
        "export function runBeta(cfg: BetaCfg) {\n"
        "  return cfg.enabled;\n"
        "}\n",
        encoding="utf-8",
    )
    # 300-line file for batch fallback test
    big_lines = [f"ITEM_{i} = {i}" for i in range(1, 301)]
    (tmp_path / "big_data.py").write_text("\n".join(big_lines) + "\n", encoding="utf-8")

    registry = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")

    out_res = await registry.execute_tool("read_file_outline", {"path": "alpha.py"})
    assert out_res.success is True
    assert "class Alpha" in out_res.output
    assert "def compute(self, x: int) -> int" in out_res.output
    assert "ALPHA_CONST" in out_res.output

    sym_res = await registry.execute_tool(
        "read_symbol",
        {"path": "alpha.py", "symbol": "Alpha.compute", "context_lines": 1},
    )
    assert sym_res.success is True
    assert "return x + ALPHA_CONST" in sym_res.output

    sym_ts = await registry.execute_tool(
        "read_symbol",
        {"path": "beta.ts", "symbol": "runBeta", "context_lines": 0},
    )
    assert sym_ts.success is True
    assert "export function runBeta" in sym_ts.output

    missing_sym = await registry.execute_tool("read_symbol", {"path": "alpha.py", "symbol": "nonexistent"})
    assert missing_sym.success is False
    assert "read_file_outline" in (missing_sym.error or "")

    # Batch read with stringified array fallback & mixed dict/str items
    batch_res = await registry.execute_tool(
        "read_files",
        {"paths": json.dumps(["alpha.py", {"path": "beta.ts", "start_line": 5, "end_line": 7}, "big_data.py"])},
    )
    assert batch_res.success is True
    assert "=== File: alpha.py" in batch_res.output
    assert "=== File: beta.ts (Lines 5-7" in batch_res.output
    assert "=== File: big_data.py (Lines 1-120 of 300)" in batch_res.output
    assert "[SYMBOL OUTLINE]" in batch_res.output

    # Caching and mutation invalidation for new tools
    cached_out = await registry.execute_tool("read_file_outline", {"path": "alpha.py"})
    assert cached_out.output.startswith("[cached]\n")
    await registry.execute_tool(
        "edit_file",
        {"path": "alpha.py", "target": "ALPHA_CONST = 42", "replacement": "ALPHA_CONST = 99"},
    )
    after_edit_out = await registry.execute_tool("read_file_outline", {"path": "alpha.py"})
    assert not after_edit_out.output.startswith("[cached]\n")
    assert "99" in after_edit_out.output


@pytest.mark.asyncio
async def test_read_files_enforces_char_cap_and_max_8_files(tmp_path: Path):
    paths = []
    for i in range(10):
        p = tmp_path / f"f{i}.txt"
        p.write_text(f"FILE_{i}_" + ("x" * 2400) + "\n", encoding="utf-8")
        paths.append(f"f{i}.txt")

    registry = ToolRegistry(tmp_path, ApprovalManager(), approval_mode="turbo")
    res = await registry.execute_tool("read_files", {"paths": paths})
    assert res.success is True
    assert len(res.output) <= 14_300
    assert "Batch char cap" in res.output
    # f8.txt and f9.txt are past MAX_BATCH_READ_FILES=8
    assert "FILE_8_" not in res.output
    assert "FILE_9_" not in res.output


@pytest.mark.asyncio
async def test_command_runner_preserves_head_and_tail_traceback_on_large_output(tmp_path: Path):
    script = tmp_path / "noisy_pytest.py"
    script.write_text(
        "print('HEADER_START_SESSION_INFO')\n"
        "for i in range(400):\n"
        "    print(f'collecting item {i:04d}: ' + ('x' * 50))\n"
        "print('FAILED tests/test_deepdive.py::test_summary - AssertionError: expected 42 got 0')\n"
        "print('=== 1 failed, 50 passed in 1.23s ===')\n",
        encoding="utf-8",
    )
    runner = CommandRunner(workspace_root=tmp_path)
    py_exe = runner.get_python_executable()
    res = await runner.execute_direct(f'"{py_exe}" "{script.name}"')

    assert MAX_OUTPUT_CHARS == 12000
    assert res.success is True
    assert "HEADER_START_SESSION_INFO" in res.stdout
    assert "Output truncated" in res.stdout
    assert "FAILED tests/test_deepdive.py::test_summary - AssertionError: expected 42 got 0" in res.stdout
    assert "=== 1 failed, 50 passed in 1.23s ===" in res.stdout
