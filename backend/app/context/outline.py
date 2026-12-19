"""Deterministic AST and regex symbol outline extractor for Python and TS/JS files."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_UPPER_CONST_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_PY_DEF_FALLBACK_RE = re.compile(r"^(\s*)(async\s+def|def|class)\s+([A-Za-z_]\w*)(.*)$")
_PY_CONST_FALLBACK_RE = re.compile(r"^([A-Z][A-Z0-9_]*)\s*(?::[^=\n]+)?=")

_TS_EXTS = frozenset({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"})
_PY_EXTS = frozenset({".py", ".pyi"})

_TS_DECL_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?"
    r"(function\*?|class|interface|type|enum)\s+([A-Za-z_$][\w$]*)"
)
_TS_ARROW_RE = re.compile(
    r"^\s*(?:export\s+)?(const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=\n]+?)?=\s*"
    r"(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>"
)
_TS_FN_EXPR_RE = re.compile(
    r"^\s*(?:export\s+)?(const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=\n]+?)?=\s*"
    r"(?:async\s+)?function\b"
)
_TS_EXPORT_CONST_RE = re.compile(
    r"^\s*export\s+const\s+([A-Z][A-Z0-9_]*)\b"
)
_TS_CLASS_METHOD_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|static|readonly|override|async|get|set)\s+)*"
    r"([A-Za-z_$][\w$]*)\s*(?:<[^>{}\n]*>)?\s*\([^;\n]*\)\s*(?::[^{;\n]+)?\{"
)
_TS_CONTROL_KEYWORDS = frozenset({
    "if", "for", "while", "switch", "catch", "else", "do", "try", "finally", "return", "new",
})


@dataclass(frozen=True)
class SymbolEntry:
    """A top-level or class-scoped symbol extracted from a source file."""

    kind: str
    name: str
    signature: str
    start_line: int
    end_line: int


def _truncate_sig(sig: str, max_len: int = 100) -> str:
    compact = re.sub(r"\s+", " ", sig.strip())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def _unparse_safe(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _format_py_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args_parts: list[str] = []
    pos_args = list(node.args.posonlyargs) + list(node.args.args)
    for arg in pos_args:
        if arg.annotation is not None:
            args_parts.append(f"{arg.arg}: {_unparse_safe(arg.annotation)}")
        else:
            args_parts.append(arg.arg)
    if node.args.vararg is not None:
        args_parts.append(f"*{node.args.vararg.arg}")
    for arg in node.args.kwonlyargs:
        if arg.annotation is not None:
            args_parts.append(f"{arg.arg}: {_unparse_safe(arg.annotation)}")
        else:
            args_parts.append(arg.arg)
    if node.args.kwarg is not None:
        args_parts.append(f"**{node.args.kwarg.arg}")

    args_str = ", ".join(args_parts)
    if len(args_str) > 60:
        args_str = args_str[:57].rstrip() + "..."
    ret = f" -> {_unparse_safe(node.returns)}" if node.returns is not None else ""
    return _truncate_sig(f"{prefix} {node.name}({args_str}){ret}")


def _extract_dunder_all(tree: ast.Module) -> set[str]:
    exported: set[str] = set()
    for node in tree.body:
        target_names: list[str] = []
        value_node: ast.AST | None = None
        if isinstance(node, ast.Assign):
            target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_names = [node.target.id]
            value_node = node.value
        if "__all__" in target_names and isinstance(value_node, (ast.List, ast.Tuple, ast.Set)):
            for elt in value_node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    exported.add(elt.value)
    return exported


def _extract_python_ast(text: str, max_symbols: int) -> list[SymbolEntry]:
    tree = ast.parse(text)
    exported = _extract_dunder_all(tree)
    symbols: list[SymbolEntry] = []

    for node in tree.body:
        if len(symbols) >= max_symbols:
            break
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(_unparse_safe(b) for b in node.bases if _unparse_safe(b))
            sig = _truncate_sig(f"class {node.name}({bases})" if bases else f"class {node.name}")
            symbols.append(
                SymbolEntry(
                    kind="class",
                    name=node.name,
                    signature=sig,
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                )
            )
            for item in node.body:
                if len(symbols) >= max_symbols:
                    break
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.append(
                        SymbolEntry(
                            kind="method",
                            name=f"{node.name}.{item.name}",
                            signature=_format_py_func_sig(item),
                            start_line=item.lineno,
                            end_line=item.end_lineno or item.lineno,
                        )
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(
                SymbolEntry(
                    kind="function",
                    name=node.name,
                    signature=_format_py_func_sig(node),
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                )
            )
        elif isinstance(node, ast.Assign):
            val_preview = _unparse_safe(node.value)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    name = target.id
                    if _UPPER_CONST_RE.match(name) or (name in exported and name != "__all__"):
                        sig = _truncate_sig(f"{name} = {val_preview}" if val_preview else name)
                        symbols.append(
                            SymbolEntry(
                                kind="constant",
                                name=name,
                                signature=sig,
                                start_line=node.lineno,
                                end_line=node.end_lineno or node.lineno,
                            )
                        )
                        if len(symbols) >= max_symbols:
                            break
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            if _UPPER_CONST_RE.match(name) or (name in exported and name != "__all__"):
                ann = _unparse_safe(node.annotation)
                val_preview = _unparse_safe(node.value)
                sig_raw = f"{name}: {ann}" if ann else name
                if val_preview:
                    sig_raw += f" = {val_preview}"
                symbols.append(
                    SymbolEntry(
                        kind="constant",
                        name=name,
                        signature=_truncate_sig(sig_raw),
                        start_line=node.lineno,
                        end_line=node.end_lineno or node.lineno,
                    )
                )

    return symbols


def _extract_python_regex_fallback(text: str, max_symbols: int) -> list[SymbolEntry]:
    lines = text.splitlines()
    raw_entries: list[tuple[str, str, str, int, int]] = []  # (kind, name, sig, line_no, indent)
    current_class: tuple[str, int] | None = None

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m_def = _PY_DEF_FALLBACK_RE.match(line)
        if m_def:
            indent = len(m_def.group(1))
            kw = re.sub(r"\s+", " ", m_def.group(2))
            name = m_def.group(3)
            rest = m_def.group(4).rstrip(":").strip()
            if kw == "class":
                current_class = (name, indent)
                raw_entries.append(("class", name, _truncate_sig(f"class {name}{rest}"), idx, indent))
            elif current_class is not None and indent > current_class[1]:
                raw_entries.append(("method", f"{current_class[0]}.{name}", _truncate_sig(f"{kw} {name}{rest}"), idx, indent))
            else:
                if indent == 0:
                    current_class = None
                raw_entries.append(("function", name, _truncate_sig(f"{kw} {name}{rest}"), idx, indent))
            continue

        if not line[0].isspace():
            current_class = None
            m_const = _PY_CONST_FALLBACK_RE.match(line)
            if m_const:
                name = m_const.group(1)
                raw_entries.append(("constant", name, _truncate_sig(stripped), idx, 0))

    total_lines = len(lines)
    symbols: list[SymbolEntry] = []
    for i, (kind, name, sig, start_line, indent) in enumerate(raw_entries):
        if len(symbols) >= max_symbols:
            break
        if kind == "constant":
            end_line = start_line
        else:
            end_line = total_lines
            for j in range(i + 1, len(raw_entries)):
                if raw_entries[j][4] <= indent:
                    end_line = max(start_line, raw_entries[j][3] - 1)
                    break
            # Trim trailing blank/comment lines
            while end_line > start_line and not lines[end_line - 1].strip():
                end_line -= 1
        symbols.append(SymbolEntry(kind=kind, name=name, signature=sig, start_line=start_line, end_line=end_line))
    return symbols


def _count_braces_outside_literals(line: str, in_block_comment: bool) -> tuple[int, int, bool]:
    """Count net '{' and '}' outside quotes/comments and track multiline /* ... */ state."""
    opens = 0
    closes = 0
    i = 0
    n = len(line)
    in_quote: str | None = None

    while i < n:
        ch = line[i]
        nxt = line[i + 1] if i + 1 < n else ""
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            break
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
            i += 1
            continue
        if ch == "{":
            opens += 1
        elif ch == "}":
            closes += 1
        i += 1
    return opens, closes, in_block_comment


def _extract_ts_js_outline(text: str, max_symbols: int) -> list[SymbolEntry]:
    lines = text.splitlines()
    symbols: list[SymbolEntry] = []
    depth = 0
    in_block_comment = False

    # Stack of pending blocks: [kind, name, sig, start_line, target_exit_depth, is_class, has_opened]
    open_blocks: list[list[Any]] = []
    active_class: tuple[str, int] | None = None  # (class_name, class_body_depth)

    for idx, line in enumerate(lines, start=1):
        was_in_comment = in_block_comment
        opens, closes, in_block_comment = _count_braces_outside_literals(line, in_block_comment)
        depth_before = depth

        if not was_in_comment:
            stripped = line.strip()
            if stripped and not stripped.startswith(("//", "/*", "*")):
                matched_entry: tuple[str, str, str, bool] | None = None  # (kind, name, sig, is_class)

                m_decl = _TS_DECL_RE.match(line)
                if m_decl:
                    kw_raw = m_decl.group(1)
                    kw = kw_raw.rstrip("*")
                    name = m_decl.group(2)
                    sig_clean = re.sub(r"\s*\{\s*$", "", stripped)
                    matched_entry = (kw, name, _truncate_sig(sig_clean), kw == "class")
                else:
                    m_arrow = _TS_ARROW_RE.match(line) or _TS_FN_EXPR_RE.match(line)
                    if m_arrow:
                        name = m_arrow.group(2)
                        sig_clean = re.sub(r"\s*\{\s*$", "", stripped)
                        matched_entry = ("function", name, _truncate_sig(sig_clean), False)
                    elif depth_before == 0:
                        m_const = _TS_EXPORT_CONST_RE.match(line)
                        if m_const:
                            name = m_const.group(1)
                            matched_entry = ("constant", name, _truncate_sig(stripped), False)
                    elif active_class is not None and depth_before == active_class[1]:
                        m_meth = _TS_CLASS_METHOD_RE.match(line)
                        if m_meth:
                            meth_name = m_meth.group(1)
                            if meth_name not in _TS_CONTROL_KEYWORDS:
                                sig_clean = re.sub(r"\s*\{\s*$", "", stripped)
                                matched_entry = (
                                    "method",
                                    f"{active_class[0]}.{meth_name}",
                                    _truncate_sig(sig_clean),
                                    False,
                                )

                if matched_entry is not None and len(symbols) < max_symbols:
                    kind, name, sig, is_class = matched_entry
                    if opens > closes:
                        open_blocks.append([kind, name, sig, idx, depth_before, is_class, True])
                        if is_class:
                            active_class = (name, depth_before + 1)
                    elif (opens == closes and opens > 0) or (kind in ("type", "interface", "constant") and ";" in line) or ("=>" in line and opens == 0 and ";" in line):
                        symbols.append(SymbolEntry(kind=kind, name=name, signature=sig, start_line=idx, end_line=idx))
                    elif kind in ("type", "constant") and "=" in line and not line.rstrip().endswith(("=", "|", "&", "{", "(")):
                        symbols.append(SymbolEntry(kind=kind, name=name, signature=sig, start_line=idx, end_line=idx))
                    else:
                        open_blocks.append([kind, name, sig, idx, depth_before, is_class, False])
                        if is_class:
                            active_class = (name, depth_before + 1)

        depth = max(0, depth_before + opens - closes)

        for blk in open_blocks:
            if not blk[6] and opens > 0:
                blk[6] = True

        while open_blocks:
            top = open_blocks[-1]
            kind, name, sig, s_line, target_depth, is_class, has_opened = top
            should_close = False
            if has_opened:
                if depth <= target_depth and closes > 0:
                    should_close = True
            elif idx > s_line and kind == "type" and ";" in line:
                should_close = True
            if not should_close:
                break
            open_blocks.pop()
            if is_class and active_class is not None and active_class[0] == name:
                active_class = None
            if len(symbols) < max_symbols:
                symbols.append(SymbolEntry(kind=kind, name=name, signature=sig, start_line=s_line, end_line=idx))

    total_lines = len(lines)
    while open_blocks and len(symbols) < max_symbols:
        kind, name, sig, s_line, _target_depth, _is_class, _has_opened = open_blocks.pop()
        symbols.append(SymbolEntry(kind=kind, name=name, signature=sig, start_line=s_line, end_line=total_lines))

    symbols.sort(key=lambda s: (s.start_line, s.end_line))
    return symbols[:max_symbols]


def extract_file_outline(
    path: Path,
    text: str | None = None,
    max_symbols: int = 80,
) -> list[SymbolEntry]:
    """Extract classes, functions, methods, interfaces/types, and exported/uppercase constants."""
    if max_symbols <= 0:
        return []
    if text is None:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []

    ext = path.suffix.lower()
    if ext in _PY_EXTS:
        try:
            return _extract_python_ast(text, max_symbols)
        except SyntaxError:
            return _extract_python_regex_fallback(text, max_symbols)
    if ext in _TS_EXTS:
        return _extract_ts_js_outline(text, max_symbols)
    return []


def format_outline(rel_path: str, total_lines: int, symbols: list[SymbolEntry]) -> str:
    """Format extracted symbol entries as a compact line-numbered map."""
    if not symbols:
        return ""
    lines = [f"[SYMBOL OUTLINE] ({rel_path}, {total_lines} lines)"]
    for s in symbols:
        span = f"L{s.start_line}" if s.start_line == s.end_line else f"L{s.start_line}-{s.end_line}"
        lines.append(f"{span}: {s.signature}")
    return "\n".join(lines)


def resolve_symbol_range(
    path: Path,
    symbol: str,
    text: str | None = None,
) -> tuple[int, int] | None:
    """Find exact (start_line, end_line) for a symbol name (supports Class.method or bare method)."""
    clean = str(symbol or "").strip()
    clean = re.sub(
        r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:def|class|function|const|let|var|type|interface|enum)\s+",
        "",
        clean,
    ).strip()
    if not clean:
        return None

    entries = extract_file_outline(path, text=text, max_symbols=500)
    if not entries:
        return None

    for entry in entries:
        if entry.name == clean:
            return (entry.start_line, entry.end_line)

    clean_low = clean.lower()
    for entry in entries:
        if entry.name.lower() == clean_low:
            return (entry.start_line, entry.end_line)

    for entry in entries:
        if entry.name.endswith(f".{clean}"):
            return (entry.start_line, entry.end_line)

    for entry in entries:
        if entry.name.lower().endswith(f".{clean_low}"):
            return (entry.start_line, entry.end_line)

    return None
