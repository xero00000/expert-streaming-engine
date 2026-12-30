"""Safe optional web_fetch tool respecting `--offline`."""

from __future__ import annotations

import html
import re
from urllib.parse import urlparse

import httpx

from ese_agent.tools.registry import ToolDef, ToolExecutionResult, ToolRegistry


_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style|noscript)[^>]*>.*?</(?:script|style|noscript)>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def _html_to_text(raw: str) -> str:
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw)
    cleaned = _TAG_RE.sub("\n", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [ln.strip() for ln in cleaned.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return _MULTI_NL_RE.sub("\n\n", text)


def register_web_tools(registry: ToolRegistry, *, offline: bool = False) -> None:
    async def web_fetch(url: str, max_chars: int = 12000) -> ToolExecutionResult:
        if offline:
            return ToolExecutionResult("web_fetch", False, "Network access disabled (`--offline`).", blocked=True)
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return ToolExecutionResult("web_fetch", False, f"Unsupported URL scheme: {parsed.scheme}")
        async with httpx.AsyncClient(follow_redirects=True, timeout=15.0) as client:
            resp = await client.get(url, headers={"User-Agent": "ese-agent/2.17"})
            ctype = (resp.headers.get("content-type") or "").lower()
            text = resp.text
            if "html" in ctype:
                text = _html_to_text(text)
            if len(text) > max_chars:
                text = text[:max_chars] + "\n... [truncated]"
            return ToolExecutionResult(
                "web_fetch",
                resp.status_code < 400,
                f"HTTP {resp.status_code} ({url})\n{text}",
            )

    registry.register(
        ToolDef(
            name="web_fetch",
            description="Fetch a public HTTP/HTTPS document and return plain text (blocked when --offline).",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 12000},
                },
                "required": ["url"],
            },
            handler=web_fetch,
            permission="net",
        )
    )
