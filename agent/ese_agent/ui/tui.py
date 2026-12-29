"""In-flow `rich` + `prompt_toolkit` TUI built for native terminals and xterm.js PTY drawers."""

from __future__ import annotations

import asyncio
import shlex
import subprocess
from pathlib import Path
from typing import Any, Iterable

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from ese_agent.config import AgentConfig
from ese_agent.core.agent import AgentLoop
from ese_agent.ese.client import ESEClient, StreamChunk, auto_launch_ese_server
from ese_agent.ese.slot_pool import SlotPool
from ese_agent.ese.telemetry import TelemetryPoller, format_bytes_short
from ese_agent.ese.thought_collapse import CollapseConfig, ThoughtCollapseEngine
from ese_agent.harness.evolve import EvolveConfig, HarnessEvolver
from ese_agent.harness.surface import HARNESS_COMPONENTS, HarnessEdit
from ese_agent.memory.rlvr_export import export_rlvr_jsonl
from ese_agent.swarm.coordinator import SwarmCoordinator
from ese_agent.tools.registry import ToolExecutionResult
from ese_agent.tools.shell import terminate_process_tree
from ese_agent.tools.verify import run_verifier
from ese_agent.ui.boot import play_boot_sequence
from ese_agent.ui.swarm_view import SwarmDashboard
from ese_agent.ui.theme import THEMES, ThemePalette, get_theme


SLASH_COMMANDS: dict[str, str] = {
    "/swarm": "Run single-task parallel DAG swarm: /swarm <goal>",
    "/race": "Run competitive worktree race: /race [N] <goal>",
    "/think": "Run ESE parallel thought collapse: /think [N] <prompt>",
    "/harness": "Inspect or rollback Harness² components: /harness [show|edit <comp> <text>|history|diff <id>|rollback <id>]",
    "/evolve": "Harness² recursive self-improvement: /evolve [--k N] [--mode parallel|sequential] <task>",
    "/ese": "Inspect or launch ESE runtime: /ese [status|slots|metrics|lora|launch <gguf>]",
    "/hibernate": "Save KV/SSM cache & unload weights to free 100% VRAM: /hibernate [name]",
    "/wake": "Reload weights & restore saved KV/SSM cache: /wake [snapshot_id]",
    "/train": "Hibernate -> run GPU training/eval cmd -> wake & feed results: /train <cmd>",
    "/learn": "Manage learned rules & RLVR export: /learn [status|add <rule>|export-rlvr [path]]",
    "/memory": "Inspect memory tiers: /memory [list|search <q>|reflexes|forget <id|title>]",
    "/undo": "Rollback recent file edit checkpoints: /undo [steps]",
    "/diff": "Show workspace git diff",
    "/verify": "Run project verifier or custom command: /verify [cmd]",
    "/model": "Show or switch active model ID: /model [id]",
    "/mode": "Switch permission tier: /mode [safe|auto-edit|yolo]",
    "/compact": "Compact older conversation turns to free context",
    "/resume": "Resume a previous session: /resume [session_id]",
    "/fork": "Fork current session branch: /fork [title]",
    "/theme": "Switch TUI theme: /theme [emerald|cyber|amber|minimal]",
    "/clear": "Start a fresh session in the same workspace",
    "/help": "Show slash commands and key shortcuts",
    "/quit": "Exit ESE Agent",
}


class ESECompleter(Completer):
    """Autocompletes `/slash` commands and `@file` paths inside the workspace."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self._file_cache: list[str] = []
        self._cache_loaded = False

    def _ensure_files(self) -> list[str]:
        if not self._cache_loaded:
            self._cache_loaded = True
            ignore = {".git", ".ese-agent", "__pycache__", "node_modules", "target", "build", ".venv"}
            out: list[str] = []
            for p in self.repo_root.rglob("*"):
                if any(part in ignore for part in p.parts):
                    continue
                if p.is_file():
                    try:
                        out.append(str(p.relative_to(self.repo_root)))
                    except ValueError:
                        continue
                if len(out) >= 500:
                    break
            self._file_cache = sorted(out)
        return self._file_cache

    def get_completions(self, document: Any, complete_event: Any) -> Iterable[Completion]:
        text = document.text_before_cursor
        if text.startswith("/") and " " not in text:
            for cmd, desc in SLASH_COMMANDS.items():
                if cmd.startswith(text):
                    yield Completion(cmd, start_position=-len(text), display_meta=desc)
            return

        # @file completion on last token
        word = document.get_word_before_cursor(WORD=True)
        if word.startswith("@"):
            needle = word[1:].lower()
            for rel in self._ensure_files():
                if not needle or needle in rel.lower():
                    yield Completion(f"@{rel}", start_position=-len(word), display_meta="file")


def expand_at_file_mentions(text: str, repo_root: Path, max_files: int = 4) -> str:
    """Inline small `@path/to/file` references cleanly into the user prompt."""
    tokens = text.split()
    attached: list[str] = []
    for tok in tokens:
        if not tok.startswith("@") or len(tok) < 2:
            continue
        candidate = (repo_root / tok[1:].rstrip(",.:;)")).resolve()
        if candidate.is_file() and candidate.is_relative_to(repo_root.resolve()):
            try:
                content = candidate.read_text(encoding="utf-8", errors="replace")[:8000]
                rel = str(candidate.relative_to(repo_root.resolve()))
                attached.append(f"### Referenced file: `{rel}`\n```\n{content}\n```")
            except Exception:
                continue
        if len(attached) >= max_files:
            break
    if not attached:
        return text
    return text + "\n\n" + "\n\n".join(attached)


class InteractiveTUI:
    """In-flow interactive terminal interface for ESE Agent."""

    def __init__(
        self,
        config: AgentConfig,
        client: ESEClient,
        agent: AgentLoop,
        telemetry: TelemetryPoller,
        slot_pool: SlotPool,
        *,
        console: Console | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self.agent = agent
        self.telemetry = telemetry
        self.slot_pool = slot_pool
        self.console = console or Console()
        self.theme: ThemePalette = get_theme(config.theme)
        self._running = True
        self._server_proc: subprocess.Popen[Any] | None = None

    def _pt_style(self) -> Style:
        pal = self.theme
        return Style.from_dict(
            {
                "prompt": f"bold {pal.bright}",
                "bottom-toolbar": f"bg:{pal.toolbar_bg} fg:{pal.toolbar_fg}",
                "tb.accent": f"bold {pal.bright}",
                "tb.cyan": f"bold {pal.telemetry}",
                "tb.warn": f"bold {pal.warn}",
                "tb.err": f"bold {pal.error}",
                "tb.dim": f"{pal.muted}",
            }
        )

    def _bottom_toolbar(self) -> HTML:
        snap = self.telemetry.snapshot
        mstats = self.agent.memory.stats()
        model = snap.model_label or snap.model_id or "offline"
        if len(model) > 28:
            model = model[:25] + "..."
        status_cls = "tb.accent" if snap.online else "tb.err"
        dot = "●" if snap.online else "○"
        tps_s = f"{snap.decode_tok_s:.1f} t/s" if snap.decode_tok_s > 0 else "-- t/s"
        ese_badge = snap.ese_summary_badge()
        ese_part = f" <tb.dim>|</tb.dim> <tb.cyan>{ese_badge}</tb.cyan>" if ese_badge else ""
        lora_part = (
            f" <tb.dim>|</tb.dim> <tb.warn>LoRA:{snap.lora_adapters[0]}</tb.warn>"
            if snap.lora_adapters
            else ""
        )
        return HTML(
            f" <{status_cls}>{dot}</{status_cls}> <b>{model}</b>"
            f" <tb.dim>|</tb.dim> ctx <tb.cyan>{snap.short_ctx()}</tb.cyan>"
            f" <tb.dim>|</tb.dim> slots <tb.cyan>{snap.active_slots}/{snap.total_slots}</tb.cyan>"
            f" <tb.dim>|</tb.dim> <tb.accent>{tps_s}</tb.accent>"
            f" <tb.dim>|</tb.dim> VRAM <tb.cyan>{snap.short_vram()}</tb.cyan>"
            f"{ese_part}{lora_part}"
            f" <tb.dim>|</tb.dim> skills <tb.accent>{mstats['total_skills']}</tb.accent>"
            f" <tb.dim>|</tb.dim> mode:<tb.warn>{self.config.mode}</tb.warn>"
        )

    def _confirm_tool(self, name: str, arguments: dict[str, Any], permission: str) -> bool:
        pal = self.theme
        preview = str(arguments.get("command") or arguments.get("path") or arguments)[:120]
        self.console.print(
            f"[bold {pal.warn}]? Approve[/] [{pal.telemetry}]{name}[/] ({permission}): [{pal.text}]{preview}[/] [y/N] ",
            end="",
        )
        try:
            ans = input().strip().lower()
        except EOFError:
            return False
        return ans in ("y", "yes")

    def _render_tool_end(self, res: ToolExecutionResult) -> None:
        pal = self.theme
        badge = f"[bold {pal.bright}]OK[/]" if res.ok else f"[bold {pal.error}]FAIL[/]"
        title = f"{badge} [{pal.telemetry}]{res.tool_name}[/]"
        if res.edited_path:
            title += f" [{pal.muted}]{res.edited_path}[/]"
        if res.diff:
            renderable: Any = Syntax(res.diff[:4000], "diff", theme="monokai", word_wrap=True)
        else:
            lines = (res.output or "").splitlines()
            preview = "\n".join(lines[:14])
            if len(lines) > 14:
                preview += f"\n... ({len(lines) - 14} more lines)"
            renderable = Text(preview, style=pal.text if res.ok else pal.error)
        self.console.print(
            Panel(renderable, title=title, title_align="left", border_style=pal.muted, box=box.ROUNDED)
        )

    # ------------------------------------------------------------------
    # Slash Command Dispatcher
    # ------------------------------------------------------------------

    async def handle_slash_command(self, raw_line: str) -> bool:
        """Handle a `/command ...` input. Returns True if handled."""
        parts = raw_line.strip().split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        pal = self.theme

        if cmd in ("/quit", "/exit", "/q"):
            self._running = False
            return True

        if cmd == "/help":
            tbl = Table(box=box.SIMPLE_HEAD, expand=True)
            tbl.add_column("Command", style=f"bold {pal.bright}", width=14)
            tbl.add_column("Description", style=pal.text)
            for k, v in SLASH_COMMANDS.items():
                tbl.add_row(k, v)
            self.console.print(Panel(tbl, title=f"[bold {pal.primary}]ESE AGENT COMMANDS[/]", border_style=pal.primary))
            return True

        if cmd == "/theme":
            if arg in THEMES:
                self.config.theme = arg
                self.theme = get_theme(arg)
                self.console.print(f"[{self.theme.bright}]Theme switched to `{arg}`.[/]")
            else:
                self.console.print(f"Available themes: {', '.join(THEMES.keys())}")
            return True

        if cmd == "/mode":
            if arg in ("safe", "auto-edit", "yolo"):
                self.agent.set_mode(arg)
                self.console.print(f"[{pal.bright}]Permission mode set to `{arg}`.[/]")
            else:
                self.console.print(f"Current mode: `{self.config.mode}`. Choose: safe | auto-edit | yolo")
            return True

        if cmd == "/model":
            if arg:
                self.config.model_id = arg
                self.client.default_model = arg
                self.telemetry.snapshot.model_id = arg
                self.console.print(f"[{pal.bright}]Active model set to `{arg}`.[/]")
            else:
                models = await self.client.models()
                ids = [str(m.get("id")) for m in models if m.get("id")]
                self.console.print(
                    f"Active model: [bold {pal.telemetry}]{self.config.model_id or 'auto'}[/]\n"
                    f"Server models: {', '.join(ids) if ids else '(none reported)'}"
                )
            return True

        if cmd == "/clear":
            rec = self.agent.reset_session()
            self.console.print(f"[{pal.bright}]Started clean session `{rec.id}` (KV prefix refreshed).[/]")
            return True

        if cmd == "/compact":
            summary = await self.agent.compact()
            self.console.print(Panel(summary, title="[bold]Compacted Context[/]", border_style=pal.telemetry))
            return True

        if cmd == "/resume":
            if not arg:
                recent = self.agent.sessions.list_recent(8)
                if not recent:
                    self.console.print("No saved sessions.")
                    return True
                tbl = Table(box=box.SIMPLE)
                tbl.add_column("ID", style=f"bold {pal.telemetry}")
                tbl.add_column("Turns")
                tbl.add_column("Title")
                for s in recent:
                    tbl.add_row(s.id, str(s.turns), s.title or "(untitled)")
                self.console.print(tbl)
                return True
            rec = self.agent.resume_session(arg)
            if rec:
                self.console.print(f"[{pal.bright}]Resumed session `{rec.id}` ({rec.turns} turns): {rec.title}[/]")
            else:
                self.console.print(f"[{pal.error}]Session `{arg}` not found.[/]")
            return True

        if cmd == "/fork":
            rec = self.agent.fork_session(arg)
            self.console.print(f"[{pal.bright}]Forked session -> `{rec.id}` ({rec.title})[/]")
            return True

        if cmd == "/undo":
            steps = int(arg) if arg.isdigit() else 1
            restored = self.agent.checkpoints.undo(steps)
            if restored:
                self.console.print(f"[{pal.bright}]Rolled back:[/] {', '.join(restored)}")
            else:
                self.console.print(f"[{pal.muted}]Undo stack is empty.[/]")
            return True

        if cmd == "/diff":
            res = await self.agent.registry.execute("git_diff", {})
            if res.diff:
                self.console.print(Syntax(res.diff[:8000], "diff", theme="monokai", word_wrap=True))
            else:
                self.console.print(f"[{pal.muted}](working tree clean)[/]")
            return True

        if cmd == "/verify":
            rep = await run_verifier(self.config.repo_root, command=arg or None)
            color = pal.bright if rep.passed else pal.error
            self.console.print(
                Panel(
                    rep.output or "(no output)",
                    title=f"[bold {color}]VERIFY {'PASS' if rep.passed else 'FAIL'}[/] · {rep.command}",
                    border_style=color,
                )
            )
            return True

        if cmd == "/ese":
            await self._cmd_ese(arg)
            return True

        if cmd == "/hibernate":
            await self._cmd_hibernate(arg)
            return True

        if cmd == "/wake":
            await self._cmd_wake(arg)
            return True

        if cmd == "/train":
            await self._cmd_train(arg)
            return True

        if cmd == "/learn":
            await self._cmd_learn(arg)
            return True

        if cmd == "/memory":
            await self._cmd_memory(arg)
            return True

        if cmd == "/think":
            await self._cmd_think(arg)
            return True

        if cmd == "/harness":
            await self._cmd_harness(arg)
            return True

        if cmd == "/evolve":
            await self._cmd_evolve(arg)
            return True

        if cmd == "/swarm":
            if not arg:
                self.console.print(f"[{pal.warn}]Usage: /swarm <single unified task>[/]")
                return True
            await self._cmd_swarm(arg)
            return True

        if cmd == "/race":
            if not arg:
                self.console.print(f"[{pal.warn}]Usage: /race [N] <hard bug or task>[/]")
                return True
            await self._cmd_race(arg)
            return True

        self.console.print(f"[{pal.error}]Unknown command `{cmd}`. Type `/help`.[/]")
        return True

    async def _cmd_ese(self, arg: str) -> None:
        pal = self.theme
        sub = arg.split(None, 1)
        action = sub[0].lower() if sub else "status"
        rest = sub[1].strip() if len(sub) > 1 else ""

        if action == "status":
            snap = await self.telemetry.poll_once()
            tbl = Table(box=box.SIMPLE, show_header=False)
            tbl.add_column("Key", style=f"bold {pal.telemetry}", width=20)
            tbl.add_column("Value", style=pal.text)
            tbl.add_row("Endpoint", f"{snap.endpoint} ({'ONLINE' if snap.online else 'OFFLINE'} · {snap.latency_ms:.0f}ms)")
            if snap.telemetry_endpoint != snap.endpoint:
                tbl.add_row("Telemetry URL", snap.telemetry_endpoint)
            tbl.add_row("Model", snap.model_label or snap.model_id or "-")
            tbl.add_row("Arch / Quant / KV", f"{snap.architecture or '-'} / {snap.quantization or '-'} / {snap.kv_type or '-'}")
            tbl.add_row("Context / Slots", f"{snap.context_size:,} ({snap.short_ctx()}) · {snap.active_slots}/{snap.total_slots} active")
            tbl.add_row("Throughput", f"decode {snap.decode_tok_s:.1f} tok/s · prompt {snap.prompt_tok_s:.1f} tok/s")
            tbl.add_row("VRAM", f"{snap.gpu_name or 'CPU'} ({snap.short_vram()})")
            if snap.experts_active or snap.expert_l1_hit_pct is not None:
                tbl.add_row(
                    "Expert Cache",
                    f"L1={snap.expert_l1_hit_pct}% · L2={snap.expert_l2_hit_pct}% · L3 DIO={format_bytes_short(snap.l3_dio_bytes)} · L1 slots={snap.l1_slots}",
                )
            if snap.flash_kv_stream or snap.flash_kv_sparse:
                tbl.add_row(
                    "Flash-KV",
                    f"stream={snap.flash_kv_stream} · sparse={snap.flash_kv_sparse} · hit={snap.flash_kv_hit_pct}% · PCIe red={snap.flash_kv_pcie_reduction}x",
                )
            if snap.spec_accept_pct is not None:
                tbl.add_row("Spec / MTP Accept", f"{snap.spec_accept_pct:.1f}%")
            if snap.lora_adapters:
                tbl.add_row("Active LoRAs", ", ".join(snap.lora_adapters))
            self.console.print(Panel(tbl, title=f"[bold {pal.bright}]ESE RUNTIME TELEMETRY[/]", border_style=pal.primary))
            return

        if action == "slots":
            tbl = Table(box=box.SIMPLE_HEAD)
            tbl.add_column("Slot", style=f"bold {pal.telemetry}")
            tbl.add_column("Owner")
            tbl.add_column("Pinned")
            tbl.add_column("In Use")
            tbl.add_column("KV Hits")
            for row in self.slot_pool.status():
                tbl.add_row(
                    str(row["slot_id"]),
                    str(row["owner"]),
                    "yes" if row["pinned"] else "no",
                    "busy" if row["in_use"] else "idle",
                    str(row["kv_hits"]),
                )
            self.console.print(Panel(tbl, title="[bold]ESE SLOT POOL[/]", border_style=pal.telemetry))
            return

        if action == "metrics":
            m = await self.client.metrics()
            if not m:
                self.console.print(f"[{pal.muted}]No Prometheus metrics returned by {self.client.telemetry_base_url}/metrics[/]")
                return
            lines = [f"{k}: {v}" for k, v in sorted(m.items())[:30]]
            self.console.print(Panel("\n".join(lines), title="[bold]/metrics[/]", border_style=pal.telemetry))
            return

        if action == "lora":
            loras = await self.client.lora_adapters()
            self.console.print(f"LoRA adapters: {loras or '(none loaded)'}")
            return

        if action == "launch":
            model_path = rest or self.config.model_path
            if not model_path:
                self.console.print(f"[{pal.error}]Specify a GGUF path: /ese launch /path/to/model.gguf[/]")
                return
            self.console.print(f"[{pal.telemetry}]Launching local ESE server for {model_path}...[/]")
            try:
                proc, _ = await auto_launch_ese_server(
                    model_path,
                    repo_root=self.config.repo_root,
                    slots=max(2, self.config.concurrent_sessions),
                    slot_save_dir=self.config.slot_save_dir,
                )
                self._server_proc = proc
                self.agent.gpu_handoff.attach_managed_server(
                    proc,
                    model_path=model_path,
                    slots=max(2, self.config.concurrent_sessions),
                    slot_save_dir=self.config.slot_save_dir,
                )
                await self.telemetry.poll_once()
                self.console.print(f"[{pal.bright}]ESE server online (pid={proc.pid}; GPU handoff ready).[/]")
            except Exception as exc:
                self.console.print(f"[{pal.error}]Failed to launch ESE server: {exc}[/]")
            return

        self.console.print("Usage: /ese [status|slots|metrics|lora|launch <gguf>]")

    async def _cmd_hibernate(self, arg: str) -> None:
        pal = self.theme
        self.console.print(f"[{pal.telemetry}]Saving KV/SSM cache and unloading local weights...[/]")
        try:
            manifest = await self.agent.gpu_handoff.hibernate(
                snapshot_name=arg,
                slot_ids=[self.agent.slot_id],
                session=self.agent.session,
            )
            await self.telemetry.poll_once()
            saved_n = len(manifest.saved_slots)
            self.console.print(
                f"[bold {pal.bright}]Hibernated[/] snapshot=`{manifest.snapshot_id}` "
                f"(backend={manifest.backend}, saved_slots={saved_n}, "
                f"VRAM {manifest.vram_before_mib} -> {manifest.vram_hibernated_mib} MiB). "
                f"Run `/wake {manifest.snapshot_id}` when ready."
            )
        except Exception as exc:
            self.console.print(f"[{pal.error}]Hibernate failed: {exc}[/]")

    async def _cmd_wake(self, arg: str) -> None:
        pal = self.theme
        self.console.print(f"[{pal.telemetry}]Reloading weights and restoring saved KV/SSM cache...[/]")
        try:
            manifest, restored = await self.agent.gpu_handoff.wake(arg)
            if manifest.session_id and manifest.session_id != self.agent.session.id:
                self.agent.resume_session(manifest.session_id)
            await self.telemetry.poll_once()
            self.console.print(
                f"[bold {pal.bright}]Awake[/] snapshot=`{manifest.snapshot_id}` "
                f"(backend={manifest.backend}, restored_slots={len(restored)})."
            )
        except Exception as exc:
            self.console.print(f"[{pal.error}]Wake failed: {exc}[/]")

    async def _cmd_train(self, arg: str) -> None:
        pal = self.theme
        if not arg:
            self.console.print(f"[{pal.warn}]Usage: /train <gpu training or eval command>[/]")
            return
        res = await self.agent.gpu_handoff.run_with_handoff(
            arg,
            description="tui_train",
            slot_ids=[self.agent.slot_id],
            session=self.agent.session,
            on_status=lambda msg: self.console.print(f"[{pal.telemetry}]  ↳ {msg}[/]"),
        )
        await self.telemetry.poll_once()
        color = pal.bright if res.ok else pal.error
        self.console.print(
            Panel(
                res.format_for_teacher(),
                title=f"[bold {color}]GPU HANDOFF {'OK' if res.ok else 'FAILED'}[/] · rc={res.job_exit_code}",
                border_style=color,
            )
        )
        if res.woke:
            # Feed the structured result right into the teacher's active session so it continues immediately.
            follow_up = (
                "The GPU job launched via `/train` has finished and your weights + KV/SSM cache were restored.\n"
                f"Command: `{arg}`\n\n{res.format_for_teacher()}\n\n"
                "Briefly analyze these results and propose the next step."
            )
            await self._run_agent_turn(follow_up)

    async def _cmd_learn(self, arg: str) -> None:
        pal = self.theme
        parts = arg.split(None, 1)
        action = parts[0].lower() if parts else "status"
        rest = parts[1].strip() if len(parts) > 1 else ""

        if action == "status":
            st = self.agent.memory.stats()
            self.console.print(
                f"[bold {pal.bright}]Learning Engine:[/] {st['repo_skills']} repo skills · "
                f"{st['global_skills']} global skills · {st['reflexes']} error reflexes · "
                f"{st['episodes']} episodes · {st['verified_trajectories']}/{st['trajectories']} verified RLVR trajectories"
            )
            return

        if action == "add" and rest:
            title = rest[:40].strip()
            rec = self.agent.memory.upsert_skill(
                title=title,
                rule_text=rest,
                scope="repo",
                confidence=0.95,
                tags="manual",
                source="manual",
            )
            self.console.print(f"[{pal.bright}]Stored rule #{rec.id}:[/] {rec.rule_text}")
            return

        if action == "export-rlvr":
            dest = Path(rest) if rest else (self.config.repo_agent_dir / "rlvr_trajectories.jsonl")
            res = export_rlvr_jsonl(self.agent.memory, dest)
            self.console.print(
                f"[{pal.bright}]Exported {res['exported_count']} verified trajectories[/] -> "
                f"[{pal.telemetry}]{res['output_path']}[/] (secrets redacted: {res['redactions_applied']})"
            )
            return

        self.console.print("Usage: /learn [status|add <rule>|export-rlvr [path]]")

    async def _cmd_memory(self, arg: str) -> None:
        pal = self.theme
        parts = arg.split(None, 1)
        action = parts[0].lower() if parts else "list"
        rest = parts[1].strip() if len(parts) > 1 else ""

        if action == "list":
            skills = self.agent.memory.list_skills(limit=20)
            if not skills:
                self.console.print(f"[{pal.muted}]No learned skills stored yet.[/]")
                return
            tbl = Table(box=box.SIMPLE_HEAD, expand=True)
            tbl.add_column("ID", width=4)
            tbl.add_column("Scope", width=7)
            tbl.add_column("Conf", width=5)
            tbl.add_column("Hits", width=4)
            tbl.add_column("Title", style=f"bold {pal.telemetry}", width=24)
            tbl.add_column("Rule", ratio=1)
            for s in skills:
                tbl.add_row(str(s.id), s.scope, f"{s.confidence:.2f}", str(s.hit_count), s.title, s.rule_text)
            self.console.print(tbl)
            return

        if action == "reflexes":
            rfs = self.agent.memory.list_reflexes(limit=15)
            if not rfs:
                self.console.print(f"[{pal.muted}]No Error-to-Fix reflexes recorded yet.[/]")
                return
            for rf in rfs:
                self.console.print(
                    f"[bold {pal.warn}]#{rf.id}[/] ({rf.verified_count}x) `{rf.command_pattern}` -> {rf.fix_summary}"
                )
            return

        if action == "search" and rest:
            skills = self.agent.memory.recall_skills(rest, limit=8)
            eps = self.agent.memory.search_episodes(rest, limit=5)
            for s in skills:
                self.console.print(f"[{pal.bright}]SKILL[/] {s.title}: {s.rule_text}")
            for e in eps:
                self.console.print(f"[{pal.telemetry}]EPISODE[/] ({e.outcome}) {e.goal}")
            return

        if action == "forget" and rest:
            n = self.agent.memory.forget_skill(rest)
            self.console.print(f"Removed {n} matching skill(s).")
            return

        self.console.print("Usage: /memory [list|search <q>|reflexes|forget <id|title>]")

    async def _cmd_think(self, arg: str) -> None:
        pal = self.theme
        if not arg:
            self.console.print(f"[{pal.warn}]Usage: /think [N] <prompt>[/]")
            return
        toks = arg.split(None, 1)
        if toks[0].isdigit() and len(toks) == 2:
            n_branches = max(2, min(64, int(toks[0])))
            prompt = toks[1]
        else:
            n_branches = self.config.thought_branches
            prompt = arg

        self.console.print(
            f"[bold {pal.telemetry}]⬡ Parallel Thought Collapse[/] launching {n_branches} concurrent streams across ESE slots..."
        )
        engine = ThoughtCollapseEngine(
            self.client,
            CollapseConfig(
                model=self.config.model_id or self.client.default_model,
                n_branches=n_branches,
                top_k=self.config.thought_top_k,
                reasoning_effort=self.config.reasoning_effort,
                straggler_cutoff_frac=0.75 if n_branches >= 16 else 0.0,
            ),
            slot_pool=self.slot_pool,
        )
        res = await engine.collapse(prompt)
        header = (
            f"branches={res.n_completed}/{res.n_branches} ok · pruned={res.n_pruned} · "
            f"agg={res.aggregate_tok_s:.1f} tok/s · source={res.selected_source} · {res.total_wall_s:.2f}s"
        )
        self.console.print(
            Panel(
                Markdown(res.final_solution or "(empty)"),
                title=f"[bold {pal.bright}]THOUGHT COLLAPSE RESULT[/] · [{pal.telemetry}]{header}[/]",
                border_style=pal.primary,
            )
        )

    async def _cmd_harness(self, arg: str) -> None:
        pal = self.theme
        parts = arg.split(None, 1)
        action = parts[0].lower() if parts else "show"
        rest = parts[1].strip() if len(parts) > 1 else ""
        h = self.agent.harness

        if action == "show":
            info = h.summary()
            tbl = Table(box=box.SIMPLE_HEAD, expand=True)
            tbl.add_column("Component", style=f"bold {pal.telemetry}", width=20)
            tbl.add_column("State", style=pal.text)
            for fname, lines_n in info["files"].items():
                tbl.add_row(fname, f"{lines_n} lines")
            for dname, items in info["dirs"].items():
                tbl.add_row(f"{dname}/", ", ".join(items) if items else "(empty)")
            lessons_n = len(self.agent.reflector.state.lessons)
            self.console.print(
                Panel(
                    tbl,
                    title=f"[bold {pal.bright}]HARNESS² SURFACE[/] · hash={info['hash']} · snaps={info['snapshots']} · lessons={lessons_n}",
                    border_style=pal.primary,
                )
            )
            return

        if action == "history":
            snaps = h.history(15)
            tbl = Table(box=box.SIMPLE_HEAD, expand=True)
            tbl.add_column("Snapshot ID", style=f"bold {pal.telemetry}")
            tbl.add_column("Hash", width=16)
            tbl.add_column("Label", ratio=1)
            for s in snaps:
                tbl.add_row(s.id, s.content_hash, s.label)
            self.console.print(Panel(tbl, title="[bold]HARNESS SNAPSHOTS[/]", border_style=pal.telemetry))
            return

        if action == "diff" and rest:
            try:
                diff = h.diff_snapshot(rest)
                if diff:
                    self.console.print(Syntax(diff[:6000], "diff", theme="monokai", word_wrap=True))
                else:
                    self.console.print(f"[{pal.muted}]No differences from `{rest}`.[/]")
            except Exception as exc:
                self.console.print(f"[{pal.error}]{exc}[/]")
            return

        if action == "rollback" and rest:
            try:
                snap = h.rollback(rest)
                self.agent.reset_session()
                self.console.print(
                    f"[{pal.bright}]Rolled back harness to `{rest}`[/] (new hash={snap.content_hash}; KV prefix refreshed)."
                )
            except Exception as exc:
                self.console.print(f"[{pal.error}]{exc}[/]")
            return

        if action == "edit" and rest:
            ebits = rest.split(None, 1)
            if len(ebits) < 2:
                self.console.print(f"[{pal.warn}]Usage: /harness edit <component> <text to append>[/]")
                return
            comp, txt = ebits[0], ebits[1]
            try:
                snap, changed = h.apply_edits(
                    [HarnessEdit(component=comp, action="append", content=txt, rationale="manual edit")],
                    label=f"manual:{comp}",
                )
                self.agent.reset_session()
                self.console.print(
                    f"[{pal.bright}]Updated {', '.join(changed)}[/] (snap={snap.id if snap else '-'}, hash={h.content_hash()})."
                )
            except Exception as exc:
                self.console.print(f"[{pal.error}]{exc}[/]")
            return

        self.console.print(
            f"Valid components: {', '.join(HARNESS_COMPONENTS)}\n"
            "Usage: /harness [show|edit <component> <text>|history|diff <snap_id>|rollback <snap_id>]"
        )

    async def _cmd_evolve(self, arg: str) -> None:
        pal = self.theme
        if not arg:
            self.console.print(f"[{pal.warn}]Usage: /evolve [--k N] [--mode parallel|sequential] <task>[/]")
            return
        k = 2
        mode = "parallel"
        try:
            tokens = shlex.split(arg)
        except ValueError:
            tokens = arg.split()
        rem: list[str] = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok == "--k" and i + 1 < len(tokens) and tokens[i + 1].isdigit():
                k = max(1, min(4, int(tokens[i + 1])))
                i += 2
            elif tok == "--mode" and i + 1 < len(tokens) and tokens[i + 1] in ("parallel", "sequential"):
                mode = tokens[i + 1]
                i += 2
            elif tok.isdigit() and not rem and i == 0:
                k = max(1, min(4, int(tok)))
                i += 1
            else:
                rem.append(tok)
                i += 1
        task = " ".join(rem).strip()
        if not task:
            self.console.print(f"[{pal.warn}]Specify a task for /evolve.[/]")
            return

        self.console.print(
            f"[bold {pal.telemetry}]⬡ Harness² Evolve[/] K={k} ({2*k} candidates, mode={mode}) across ESE slots..."
        )
        evolver = HarnessEvolver(
            self.config,
            self.agent.harness,
            self.agent.reflector,
            self.client,
            self.slot_pool,
            evolve_config=EvolveConfig(
                k_per_kind=k,
                mode=mode,
                model=self.config.model_id or self.client.default_model,
            ),
        )
        outcome = await evolver.evolve(
            task, on_progress=lambda msg: self.console.print(f"  [{pal.muted}]▸ {msg}[/]")
        )
        tbl = Table(box=box.SIMPLE_HEAD, expand=True)
        tbl.add_column("Candidate", style=f"bold {pal.telemetry}")
        tbl.add_column("Kind", width=10)
        tbl.add_column("Slot", width=5)
        tbl.add_column("Verify", width=7)
        tbl.add_column("Score", justify="right", width=7)
        tbl.add_column("Time", justify="right", width=6)
        all_rows = [outcome.baseline, *outcome.candidates]
        for tr in all_rows:
            v_str = (
                f"[bold {pal.bright}]PASS[/]"
                if tr.verify_passed is True
                else (f"[bold {pal.error}]FAIL[/]" if tr.verify_passed is False else "n/a")
            )
            tbl.add_row(
                tr.candidate_id,
                tr.kind,
                f"S{tr.slot_id}" if tr.slot_id >= 0 else "-",
                v_str,
                f"{tr.score:.1f}",
                f"{tr.wall_s:.2f}s",
            )
        if outcome.adopted:
            self.agent.reset_session()
        status_col = pal.bright if outcome.adopted else pal.warn
        self.console.print(
            Panel(
                tbl,
                title=f"[bold {status_col}]HARNESS² EVOLVE[/] · {outcome.rationale}",
                border_style=status_col,
            )
        )

    async def _cmd_swarm(self, goal: str) -> None:
        pal = self.theme
        dashboard = SwarmDashboard(
            self.console,
            theme=pal,
            total_slots=self.slot_pool.total_slots,
        )
        coord = SwarmCoordinator(
            self.config.repo_root,
            self.client,
            self.slot_pool,
            model=self.config.model_id or self.client.default_model,
            memory_store=self.agent.memory,
            max_builders=self.config.swarm_max_workers,
            use_worktrees=self.config.swarm_use_worktrees,
            max_heal_rounds=self.config.swarm_max_heal_rounds,
            on_update=dashboard.update,
        )
        dashboard.start()
        try:
            outcome = await coord.run_swarm(goal)
        finally:
            dashboard.stop()
        color = pal.bright if outcome.success else pal.warn
        self.console.print(
            Panel(
                outcome.summary,
                title=f"[bold {color}]SWARM COMPLETE ({outcome.wall_s:.2f}s)[/]",
                border_style=color,
            )
        )

    async def _cmd_race(self, arg: str) -> None:
        pal = self.theme
        toks = arg.split(None, 1)
        if toks[0].isdigit() and len(toks) == 2:
            n_racers = max(2, min(8, int(toks[0])))
            goal = toks[1]
        else:
            n_racers = 3
            goal = arg
        self.console.print(
            f"[bold {pal.telemetry}]⬡ Competitive Race[/] spawning {n_racers} isolated git worktrees..."
        )
        coord = SwarmCoordinator(
            self.config.repo_root,
            self.client,
            self.slot_pool,
            model=self.config.model_id or self.client.default_model,
            memory_store=self.agent.memory,
        )
        outcome = await coord.run_race(goal, n_racers=n_racers)
        tbl = Table(box=box.SIMPLE_HEAD, expand=True)
        tbl.add_column("Racer", style=f"bold {pal.telemetry}")
        tbl.add_column("Strategy")
        tbl.add_column("Slot")
        tbl.add_column("Verify")
        tbl.add_column("Diff Lines", justify="right")
        tbl.add_column("Time", justify="right")
        for r in outcome.racers:
            tbl.add_row(
                r.racer_name,
                r.strategy,
                f"S{r.slot_id}" if r.slot_id >= 0 else "-",
                f"[bold {pal.bright}]PASS[/]" if r.passed else f"[bold {pal.error}]FAIL[/]",
                str(r.diff_lines),
                f"{r.wall_s:.2f}s",
            )
        win_txt = (
            f"Winner: {outcome.winner.racer_name} ({'merged' if outcome.merged else outcome.merge_error})"
            if outcome.winner
            else "No racer passed verification."
        )
        self.console.print(Panel(tbl, title=f"[bold {pal.bright}]RACE RESULTS[/] · {win_txt}", border_style=pal.primary))

    # ------------------------------------------------------------------
    # Main Interactive REPL
    # ------------------------------------------------------------------

    async def run(self) -> int:
        self.agent.registry.confirm_fn = self._confirm_tool
        await self.telemetry.poll_once()
        await play_boot_sequence(
            self.console,
            self.config,
            self.telemetry.snapshot,
            self.agent.memory.stats(),
        )
        self.telemetry.start(interval_s=3.0)

        self.config.history_file.parent.mkdir(parents=True, exist_ok=True)
        session: PromptSession[str] = PromptSession(
            history=FileHistory(str(self.config.history_file)),
            completer=ESECompleter(self.config.repo_root),
            complete_while_typing=True,
        )

        try:
            while self._running:
                try:
                    raw = await session.prompt_async(
                        HTML("<prompt>ese ❯ </prompt>"),
                        bottom_toolbar=self._bottom_toolbar,
                        style=self._pt_style(),
                    )
                except (EOFError, KeyboardInterrupt):
                    break

                line = raw.strip()
                if not line:
                    continue
                if line.startswith("/"):
                    await self.handle_slash_command(line)
                    continue

                expanded = expand_at_file_mentions(line, self.config.repo_root)
                streamed_any = False

                def _on_chunk(chunk: StreamChunk) -> None:
                    nonlocal streamed_any
                    if chunk.content:
                        streamed_any = True
                        self.console.print(chunk.content, end="", highlight=False, markup=False)

                try:
                    res = await self.agent.run_turn(
                        expanded,
                        on_chunk=_on_chunk,
                        on_tool_end=self._render_tool_end,
                    )
                    if streamed_any:
                        self.console.print("")
                    elif res.content:
                        self.console.print(Markdown(res.content))
                    pal = self.theme
                    meta = f"{res.completion_tokens} tok · {res.decode_tok_s:.1f} tok/s · {res.wall_s:.2f}s"
                    if res.distill_report and (res.distill_report.reflexes_added or res.distill_report.skills_added):
                        meta += f" · learned +{res.distill_report.skills_added} skill / +{res.distill_report.reflexes_added} reflex"
                    self.console.print(f"[{pal.muted}]── {meta}[/]\n")
                except Exception as exc:
                    self.console.print(f"[bold {self.theme.error}]Error:[/] {exc}")
        finally:
            await self.telemetry.stop()
            if self._server_proc is not None and self._server_proc.poll() is None:
                terminate_process_tree(self._server_proc)
        return 0
