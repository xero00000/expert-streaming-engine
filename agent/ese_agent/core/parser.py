"""Robust reasoning (`<think>`) and fallback XML/JSON tool-call parser for local GGUF models."""

from __future__ import annotations

import json
import re
from typing import Any

from ese_agent.ese.client import ToolCall


_THINK_PAIR_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_XML_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_FENCED_TOOL_CALL_RE = re.compile(r"```(?:tool_call|json_tool)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_QWEN_FUNC_RE = re.compile(
    r"<function=([A-Za-z0-9_.-]+)>(.*?)</function>",
    re.DOTALL | re.IGNORECASE,
)
_QWEN_PARAM_RE = re.compile(
    r"<parameter=([A-Za-z0-9_.-]+)>(.*?)</parameter>",
    re.DOTALL | re.IGNORECASE,
)


def split_reasoning_and_content(content: str, explicit_reasoning: str = "") -> tuple[str, str]:
    """Extract inline `<think>...</think>` reasoning blocks and return `(reasoning, clean_content)`."""
    chunks: list[str] = []
    if explicit_reasoning and explicit_reasoning.strip():
        chunks.append(explicit_reasoning.strip())
    for m in _THINK_PAIR_RE.finditer(content or ""):
        body = m.group(1).strip()
        if body:
            chunks.append(body)
    clean = _THINK_PAIR_RE.sub("", content or "").strip()
    if "<think>" in clean and "</think>" not in clean:
        head, tail = clean.split("<think>", 1)
        if tail.strip():
            chunks.append(tail.strip())
        clean = head.strip()
    return "\n\n".join(chunks), clean


def _coerce_arg_value(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s in ("true", "false", "null") or s.startswith("{") or s.startswith("["):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except ValueError:
            pass
    return s


def parse_fallback_tool_calls(
    text: str,
    known_tools: set[str] | None = None,
) -> tuple[list[ToolCall], str]:
    """Parse XML or fenced JSON tool calls emitted in plain text by local GGUF models.

    Returns `(tool_calls, remaining_text)`.
    """
    if not text:
        return [], ""

    calls: list[ToolCall] = []
    remaining = text
    seq = 0

    def _accept(name: str, args: dict[str, Any], raw: str) -> None:
        nonlocal seq
        if known_tools is not None and name not in known_tools:
            return
        seq += 1
        calls.append(
            ToolCall(
                id=f"fallback_call_{seq}",
                name=name,
                arguments=args,
                raw_arguments=raw,
            )
        )

    # 1. <tool_call>...</tool_call> (JSON body OR nested <function=...>)
    for m in list(_XML_TOOL_CALL_RE.finditer(remaining)):
        inner = m.group(1).strip()
        matched_this = False
        if inner.startswith("{"):
            try:
                obj = json.loads(inner)
                if isinstance(obj, dict) and obj.get("name"):
                    args = obj.get("arguments") or obj.get("parameters") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {"_raw": args}
                    if isinstance(args, dict):
                        _accept(str(obj["name"]), args, inner)
                        matched_this = True
            except json.JSONDecodeError:
                pass
        if not matched_this:
            for fm in _QWEN_FUNC_RE.finditer(inner):
                fname = fm.group(1).strip()
                params: dict[str, Any] = {}
                for pm in _QWEN_PARAM_RE.finditer(fm.group(2)):
                    params[pm.group(1).strip()] = _coerce_arg_value(pm.group(2))
                _accept(fname, params, fm.group(0))
                matched_this = True
        if matched_this:
            remaining = remaining.replace(m.group(0), "", 1)

    # 2. Bare <function=name><parameter=k>v</parameter></function>
    if not calls:
        for fm in list(_QWEN_FUNC_RE.finditer(remaining)):
            fname = fm.group(1).strip()
            params = {}
            for pm in _QWEN_PARAM_RE.finditer(fm.group(2)):
                params[pm.group(1).strip()] = _coerce_arg_value(pm.group(2))
            _accept(fname, params, fm.group(0))
            remaining = remaining.replace(fm.group(0), "", 1)

    # 3. Fenced ```tool_call {"name": ..., "arguments": ...} ```
    if not calls:
        for fm in list(_FENCED_TOOL_CALL_RE.finditer(remaining)):
            inner = fm.group(1).strip()
            try:
                obj = json.loads(inner)
                if isinstance(obj, dict) and obj.get("name"):
                    args = obj.get("arguments") or obj.get("parameters") or {}
                    if isinstance(args, dict):
                        _accept(str(obj["name"]), args, inner)
                        remaining = remaining.replace(fm.group(0), "", 1)
            except json.JSONDecodeError:
                pass

    return calls, remaining.strip()
