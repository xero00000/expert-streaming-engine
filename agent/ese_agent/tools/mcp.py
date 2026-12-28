"""Lightweight stdio JSON-RPC 2.0 MCP client reading `.ese-agent/mcp.json`."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ese_agent.tools.registry import ToolDef, ToolExecutionResult, ToolRegistry


@dataclass
class MCPServerConfig:
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


class MCPStdioClient:
    """Minimal newline-delimited JSON-RPC 2.0 client over stdio."""

    def __init__(self, cfg: MCPServerConfig) -> None:
        self.cfg = cfg
        self._proc: asyncio.subprocess.Process | None = None
        self._req_id = 0
        self._lock = asyncio.Lock()

    async def start(self, timeout: float = 8.0) -> list[dict[str, Any]]:
        env = {**os.environ, **self.cfg.env}
        self._proc = await asyncio.create_subprocess_exec(
            self.cfg.command,
            *self.cfg.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
        )
        await self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "ese-agent", "version": "2.14.0"},
            },
            timeout=timeout,
        )
        await self._notify("notifications/initialized", {})
        tools_res = await self._request("tools/list", {}, timeout=timeout)
        tools = tools_res.get("tools") if isinstance(tools_res, dict) else []
        return [t for t in (tools or []) if isinstance(t, dict)]

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        timeout: float = 30.0,
    ) -> str:
        res = await self._request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
            timeout=timeout,
        )
        if isinstance(res, dict) and isinstance(res.get("content"), list):
            parts = [
                str(item.get("text") or json.dumps(item))
                for item in res["content"]
                if isinstance(item, dict)
            ]
            return "\n".join(parts)
        return json.dumps(res)

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        if not self._proc or not self._proc.stdin:
            return
        msg = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        self._proc.stdin.write(msg.encode("utf-8"))
        await self._proc.stdin.drain()

    async def _request(self, method: str, params: dict[str, Any], timeout: float) -> Any:
        if not self._proc or not self._proc.stdin or not self._proc.stdout:
            raise RuntimeError(f"MCP server `{self.cfg.name}` not running")
        async with self._lock:
            self._req_id += 1
            rid = self._req_id
            payload = json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n"
            self._proc.stdin.write(payload.encode("utf-8"))
            await self._proc.stdin.drain()
            while True:
                line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=timeout)
                if not line:
                    raise EOFError(f"MCP server `{self.cfg.name}` closed stdout")
                try:
                    resp = json.loads(line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                if resp.get("id") == rid:
                    if "error" in resp:
                        raise RuntimeError(str(resp["error"]))
                    return resp.get("result")

    async def close(self) -> None:
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                self._proc.kill()
        self._proc = None


class MCPManager:
    """Discovers `.ese-agent/mcp.json` and `~/.ese-agent/mcp.json` and registers MCP tools."""

    def __init__(self, repo_root: Path, global_dir: Path | None = None) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.global_dir = global_dir or (Path.home() / ".ese-agent")
        self.clients: dict[str, MCPStdioClient] = {}

    def discover_configs(self) -> list[MCPServerConfig]:
        configs: dict[str, MCPServerConfig] = {}
        for path in (self.global_dir / "mcp.json", self.repo_root / ".ese-agent" / "mcp.json"):
            if not path.is_file():
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            servers = raw.get("mcpServers") or raw.get("servers") or {}
            if not isinstance(servers, dict):
                continue
            for name, spec in servers.items():
                if not isinstance(spec, dict) or not spec.get("command"):
                    continue
                configs[name] = MCPServerConfig(
                    name=name,
                    command=str(spec["command"]),
                    args=[str(a) for a in (spec.get("args") or [])],
                    env={str(k): str(v) for k, v in (spec.get("env") or {}).items()},
                )
        return list(configs.values())

    async def load_into_registry(self, registry: ToolRegistry) -> list[str]:
        registered: list[str] = []
        for cfg in self.discover_configs():
            client = MCPStdioClient(cfg)
            try:
                tools = await client.start()
            except Exception:
                await client.close()
                continue
            self.clients[cfg.name] = client
            for t in tools:
                tname = str(t.get("name") or "")
                if not tname:
                    continue
                full_name = f"mcp_{cfg.name}_{tname}"

                async def _call(_client: MCPStdioClient = client, _tn: str = tname, **kwargs: Any) -> ToolExecutionResult:
                    out = await _client.call_tool(_tn, kwargs)
                    return ToolExecutionResult(f"mcp_{_client.cfg.name}_{_tn}", True, out)

                registry.register(
                    ToolDef(
                        name=full_name,
                        description=str(t.get("description") or f"MCP tool {cfg.name}:{tname}"),
                        parameters=t.get("inputSchema") or {"type": "object", "properties": {}},
                        handler=_call,
                        permission="exec",
                    )
                )
                registered.append(full_name)
        return registered

    async def close_all(self) -> None:
        for client in list(self.clients.values()):
            await client.close()
        self.clients.clear()
