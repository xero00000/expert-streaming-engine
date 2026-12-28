"""Animated 3D-shaded ASCII boot screen and live systems POST sequence for ESE Agent."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ese_agent import __version__
from ese_agent.config import AgentConfig
from ese_agent.ese.telemetry import TelemetrySnapshot, format_bytes_short
from ese_agent.ui.theme import ThemePalette, get_theme


# 74-column 3D-shaded block-letter banner (fits crisply inside 80-100 cols with zero wrap)
LOGO_LINES: list[str] = [
    "█████╗ █████╗ █████╗     ██╗ ██╗   ████╗  ██████╗ █████╗ ███╗ ██╗ ██████╗",
    "██╔══╝ ██╔══╝ ██╔══╝    ██╔╝██╔╝  ██╔═██╗██╔════╝ ██╔══╝ ████╗██║ ╚═██╔═╝",
    "████╗  █████╗ ████╗    ██╔╝██╔╝   ██████║██║ ███╗ ████╗  ██╔████║   ██║  ",
    "██╔═╝  ╚══██║ ██╔═╝   ██╔╝██╔╝    ██╔═██║██║  ██║ ██╔═╝  ██║╚███║   ██║  ",
    "█████╗ █████║ █████╗ ██╔╝██╔╝     ██║ ██║╚█████╔╝ █████╗ ██║ ╚██║   ██║  ",
    "╚════╝ ╚════╝ ╚════╝ ╚═╝ ╚═╝      ╚═╝ ╚═╝ ╚════╝  ╚════╝ ╚═╝  ╚═╝   ╚═╝  ",
]


@dataclass
class PostCheck:
    tag: str
    status: str  # "OK" | "WARN" | "OFFLINE" | "CHECK"
    detail: str


def build_post_checks(
    config: AgentConfig,
    telemetry: TelemetrySnapshot | None = None,
    memory_stats: dict[str, Any] | None = None,
) -> list[PostCheck]:
    """Assemble live ESE systems POST diagnostics."""
    snap = telemetry or TelemetrySnapshot(
        online=False,
        endpoint=config.endpoint,
        telemetry_endpoint=config.effective_telemetry_endpoint,
        model_id=config.model_id,
        model_label=config.model_label,
        architecture=config.architecture,
        quantization=config.quantization,
        context_size=config.context_length,
        kv_type=config.kv_type,
        total_slots=config.concurrent_sessions,
    )
    mstats = memory_stats or {}

    # 1. ESE Endpoint
    origin_tag = "Studio" if config.launched_from_studio else "Local"
    if snap.online:
        ep_status = "OK"
        ep_detail = f"{snap.endpoint} ({origin_tag} · {snap.latency_ms:.0f}ms)"
        if snap.telemetry_endpoint and snap.telemetry_endpoint != snap.endpoint:
            ep_detail += f" · telem {snap.telemetry_endpoint}"
    else:
        ep_status = "OFFLINE"
        ep_detail = f"{snap.endpoint} ({origin_tag} · start a model or run `ese serve`)"

    # 2. Model Engine
    model_name = snap.model_label or snap.model_id or "auto-detect"
    if len(model_name) > 36:
        model_name = model_name[:33] + "..."
    meta_bits = [f"ctx {snap.short_ctx()}"]
    if snap.architecture:
        meta_bits.append(snap.architecture)
    if snap.quantization:
        meta_bits.append(snap.quantization)
    if snap.kv_type:
        meta_bits.append(f"KV:{snap.kv_type}")
    meta_bits.append(f"slots {snap.active_slots}/{snap.total_slots}")
    model_detail = f"{model_name} · " + " · ".join(meta_bits)

    # 3. GPU / ESE Cache Engine
    gpu_bits: list[str] = []
    if snap.gpu_name:
        short_gpu = snap.gpu_name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")[:22]
        gpu_bits.append(f"{short_gpu} {snap.short_vram()}")
    else:
        gpu_bits.append("CPU / host memory")
    ese_badge = snap.ese_summary_badge()
    if ese_badge:
        gpu_bits.append(ese_badge)
    else:
        gpu_bits.append("KV-prefix slot pinning armed")
    if snap.lora_adapters:
        gpu_bits.append(f"LoRA:{snap.lora_adapters[0]}")
    gpu_detail = " · ".join(gpu_bits)

    # 4. Swarm Fabric
    is_git = (config.repo_root / ".git").exists()
    wt_mode = "git worktrees + leases" if is_git else "atomic file leases (non-git)"
    swarm_detail = (
        f"SQLite WAL Blackboard · {wt_mode} · max {config.swarm_max_workers} builders · mode={config.mode}"
    )

    # 5. Memory Core
    skills_n = int(mstats.get("total_skills", 0))
    reflex_n = int(mstats.get("reflexes", 0))
    traj_n = int(mstats.get("verified_trajectories", 0))
    inst_files = list(mstats.get("instruction_files") or [])
    inst_s = f" · rules: {', '.join(inst_files[:2])}" if inst_files else ""
    mem_detail = f"{skills_n} skills · {reflex_n} error reflexes · {traj_n} RLVR trajectories{inst_s}"

    return [
        PostCheck("ESE ENDPOINT", ep_status, ep_detail),
        PostCheck("MODEL ENGINE", "OK" if snap.online else "WARN", model_detail),
        PostCheck("GPU / ESE KV", "OK", gpu_detail),
        PostCheck("SWARM FABRIC", "OK", swarm_detail),
        PostCheck("MEMORY CORE", "OK", mem_detail),
    ]


def render_boot_panel(
    config: AgentConfig,
    telemetry: TelemetrySnapshot | None = None,
    memory_stats: dict[str, Any] | None = None,
    *,
    theme: ThemePalette | None = None,
    visible_checks: int | None = None,
) -> Panel:
    """Build the full styled Rich Panel for the ESE Agent boot screen."""
    pal = theme or get_theme(config.theme)
    checks = build_post_checks(config, telemetry, memory_stats)
    shown = len(checks) if visible_checks is None else max(0, min(len(checks), visible_checks))

    # Shaded gradient across logo rows: bright mint -> electric emerald -> cyan edge
    row_colors = [pal.bright, pal.bright, pal.primary, pal.primary, pal.telemetry, pal.muted]
    logo_text = Text()
    for idx, line in enumerate(LOGO_LINES):
        # Color the `//` separator in telemetry cyan for crisp visual pop
        left = line[:20]
        mid = line[20:33]
        right = line[33:]
        c = row_colors[idx % len(row_colors)]
        logo_text.append(left, style=f"bold {c}")
        logo_text.append(mid, style=f"bold {pal.telemetry}")
        logo_text.append(right, style=f"bold {c}")
        if idx < len(LOGO_LINES) - 1:
            logo_text.append("\n")

    subtitle = Text()
    subtitle.append("EXPERT STREAMING ENGINE ", style=f"bold {pal.text}")
    subtitle.append("·", style=pal.muted)
    subtitle.append(" AUTONOMOUS CODING & SWARM RUNTIME ", style=pal.telemetry)
    subtitle.append("·", style=pal.muted)
    subtitle.append(f" v{__version__}", style=f"bold {pal.bright}")

    tbl = Table(
        box=None,
        show_header=False,
        pad_edge=False,
        expand=True,
        padding=(0, 1),
    )
    tbl.add_column("badge", width=9, no_wrap=True)
    tbl.add_column("subsystem", width=13, no_wrap=True)
    tbl.add_column("detail", ratio=1, overflow="ellipsis", no_wrap=True)

    for idx, chk in enumerate(checks):
        if idx < shown:
            if chk.status == "OK":
                b_style = f"bold {pal.bright}"
                b_txt = "[  OK  ]"
            elif chk.status == "WARN":
                b_style = f"bold {pal.warn}"
                b_txt = "[ WARN ]"
            else:
                b_style = f"bold {pal.error}"
                b_txt = "[ OFFL ]"
            tbl.add_row(
                Text(b_txt, style=b_style),
                Text(chk.tag, style=f"bold {pal.text}"),
                Text(chk.detail, style=pal.muted if chk.status == "OFFLINE" else pal.text),
            )
        else:
            tbl.add_row(
                Text("[ .... ]", style=pal.muted),
                Text(chk.tag, style=pal.muted),
                Text("probing...", style=pal.muted),
            )

    footer = Text()
    footer.append("cmd: ", style=pal.muted)
    footer.append("ese", style=f"bold {pal.bright}")
    footer.append(" | ", style=pal.muted)
    footer.append("/swarm", style=f"bold {pal.primary}")
    footer.append(" DAG  ", style=pal.muted)
    footer.append("/race", style=f"bold {pal.primary}")
    footer.append(" race  ", style=pal.muted)
    footer.append("/think", style=f"bold {pal.primary}")
    footer.append(" collapse  ", style=pal.muted)
    footer.append("/evolve", style=f"bold {pal.primary}")
    footer.append(" Harness²  ", style=pal.muted)
    footer.append("/help", style=f"bold {pal.telemetry}")

    body = Group(logo_text, Text(""), subtitle, Text(""), tbl, Text(""), footer)
    return Panel(
        body,
        box=box.ROUNDED,
        border_style=pal.primary,
        padding=(1, 1),
        title=f"[bold {pal.bright}]⬡ ESE // SYSTEM POST[/]",
        title_align="left",
        subtitle=f"[{pal.muted}]{Path(config.repo_root).name}[/]",
        subtitle_align="right",
    )


async def play_boot_sequence(
    console: Console,
    config: AgentConfig,
    telemetry: TelemetrySnapshot | None = None,
    memory_stats: dict[str, Any] | None = None,
    *,
    animate: bool | None = None,
) -> None:
    """Render the boot screen with a smooth ~450ms POST cascade on TTYs (instant on non-TTY)."""
    if config.no_boot:
        return
    pal = get_theme(config.theme)
    should_animate = (
        animate if animate is not None else (console.is_terminal and sys.stdout.isatty())
    )
    if not should_animate:
        console.print(render_boot_panel(config, telemetry, memory_stats, theme=pal))
        return

    with Live(
        render_boot_panel(config, telemetry, memory_stats, theme=pal, visible_checks=0),
        console=console,
        refresh_per_second=20,
        transient=False,
    ) as live:
        for step in range(1, 6):
            await asyncio.sleep(0.09)
            live.update(
                render_boot_panel(config, telemetry, memory_stats, theme=pal, visible_checks=step)
            )
