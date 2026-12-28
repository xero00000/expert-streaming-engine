"""Live `rich.live` Multi-Pane Swarm Dashboard for Single-Task Swarm runs."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from rich import box
from rich.columns import Columns
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ese_agent.swarm.blackboard import BlackboardSnapshot
from ese_agent.ui.theme import ThemePalette, get_theme


def _status_badge(status: str, pal: ThemePalette) -> Text:
    st = (status or "").lower()
    if st == "done":
        return Text("DONE", style=f"bold {pal.bright}")
    if st in ("in_progress", "working"):
        return Text("RUN ", style=f"bold {pal.warn}")
    if st in ("failed", "error"):
        return Text("FAIL", style=f"bold {pal.error}")
    if st in ("waiting", "idle"):
        return Text("WAIT", style=pal.telemetry)
    return Text(st.upper()[:4] or "PEND", style=pal.muted)


def render_swarm_dashboard(
    snapshot: BlackboardSnapshot,
    *,
    theme: ThemePalette | None = None,
    total_slots: int = 1,
) -> Panel:
    """Build a crisp multi-pane Rich renderable for the live single-task Swarm Dashboard."""
    pal = theme or get_theme("emerald")
    elapsed = max(0.0, time.time() - snapshot.started_at)
    done_n = sum(1 for t in snapshot.tasks if t.status == "done")
    total_n = max(1, len(snapshot.tasks))
    agg_tps = sum(w.tok_s for w in snapshot.workers if w.status == "working")
    active_w = sum(1 for w in snapshot.workers if w.status == "working")

    # Progress bar (20 chars)
    filled = int(round(20 * done_n / total_n))
    pbar = "█" * filled + "░" * (20 - filled)

    header = Text()
    header.append("MISSION: ", style=f"bold {pal.bright}")
    header.append(snapshot.goal[:76], style=f"bold {pal.text}")
    header.append(f"\n[{pbar}] {done_n}/{len(snapshot.tasks)} tasks  ·  ", style=pal.primary)
    header.append(f"slots {active_w}/{max(total_slots, len(snapshot.workers))}  ·  ", style=pal.telemetry)
    header.append(f"{agg_tps:.1f} tok/s  ·  ", style=f"bold {pal.bright}")
    header.append(f"{elapsed:.1f}s  ·  facts {len(snapshot.facts)}", style=pal.muted)

    # 1. DAG Task Board
    dag_tbl = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False)
    dag_tbl.add_column("ID", style=f"bold {pal.telemetry}", width=10, no_wrap=True)
    dag_tbl.add_column("Role", width=9, no_wrap=True)
    dag_tbl.add_column("Task", ratio=1, overflow="ellipsis")
    dag_tbl.add_column("Deps", style=pal.muted, width=12, no_wrap=True)
    dag_tbl.add_column("Owner", width=10, no_wrap=True)
    dag_tbl.add_column("St", width=5, no_wrap=True)
    for t in snapshot.tasks:
        dag_tbl.add_row(
            t.id,
            t.role,
            t.title,
            ",".join(t.deps) if t.deps else "-",
            t.owner or "-",
            _status_badge(t.status, pal),
        )
    dag_panel = Panel(
        dag_tbl,
        title=f"[bold {pal.primary}]DAG TASK BOARD[/]",
        border_style=pal.muted,
        box=box.ROUNDED,
    )

    # 2. Active File Leases
    lease_tbl = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False)
    lease_tbl.add_column("File", ratio=1, overflow="ellipsis")
    lease_tbl.add_column("Owner", style=f"bold {pal.warn}", width=11, no_wrap=True)
    lease_tbl.add_column("Task", style=pal.muted, width=10, no_wrap=True)
    if snapshot.leases:
        for ls in snapshot.leases[:8]:
            lease_tbl.add_row(ls.path, ls.owner, ls.task_id or "-")
    else:
        lease_tbl.add_row(Text("(no active leases)", style=pal.muted), "-", "-")
    lease_panel = Panel(
        lease_tbl,
        title=f"[bold {pal.telemetry}]FILE LEASES ({len(snapshot.leases)})[/]",
        border_style=pal.muted,
        box=box.ROUNDED,
    )

    # 3. Worker Grid
    w_tbl = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False)
    w_tbl.add_column("Worker", style=f"bold {pal.text}", width=11, no_wrap=True)
    w_tbl.add_column("Slot", style=pal.telemetry, width=5, no_wrap=True)
    w_tbl.add_column("St", width=5, no_wrap=True)
    w_tbl.add_column("tok/s", justify="right", style=pal.bright, width=6, no_wrap=True)
    w_tbl.add_column("Tool", style=pal.warn, width=13, no_wrap=True)
    w_tbl.add_column("Last Signal", ratio=1, overflow="ellipsis", no_wrap=True)
    for w in snapshot.workers:
        slot_s = f"S{w.slot_id}" if w.slot_id >= 0 else "-"
        w_tbl.add_row(
            w.name,
            slot_s,
            _status_badge(w.status, pal),
            f"{w.tok_s:.0f}" if w.tok_s > 0 else "-",
            w.current_tool or "-",
            (w.last_output or "-").replace("\n", " "),
        )
    worker_panel = Panel(
        w_tbl,
        title=f"[bold {pal.bright}]ESE SLOT WORKERS ({len(snapshot.workers)})[/]",
        border_style=pal.muted,
        box=box.ROUNDED,
    )

    # 4. Live @mention Message Feed
    msg_lines: list[Text] = []
    for m in snapshot.messages[-6:]:
        ts = datetime.fromtimestamp(m.created_at).strftime("%H:%M:%S")
        line = Text()
        line.append(f"{ts} ", style=pal.muted)
        line.append(m.sender, style=f"bold {pal.primary}")
        line.append(" -> ", style=pal.muted)
        line.append(m.recipient, style=f"bold {pal.telemetry}")
        line.append(f": {m.body.replace(chr(10), ' ')[:110]}", style=pal.text)
        msg_lines.append(line)
    if not msg_lines:
        msg_lines.append(Text("Waiting for agent @mentions...", style=pal.muted))
    msg_panel = Panel(
        Group(*msg_lines),
        title=f"[bold {pal.primary}]@MENTION BUS[/]",
        border_style=pal.muted,
        box=box.ROUNDED,
    )

    top_row = Columns([dag_panel, lease_panel], expand=True, equal=False)
    content = Group(header, Text(""), top_row, worker_panel, msg_panel)
    return Panel(
        content,
        title=f"[bold {pal.bright}]⬡ ESE SWARM DASHBOARD [{snapshot.status.upper()}][/]",
        border_style=pal.primary,
        box=box.ROUNDED,
        padding=(0, 1),
    )


class SwarmDashboard:
    """Context manager driving live `rich.live` redraws from Blackboard snapshots."""

    def __init__(
        self,
        console: Console,
        *,
        theme: ThemePalette | None = None,
        total_slots: int = 1,
    ) -> None:
        self.console = console
        self.theme = theme or get_theme("emerald")
        self.total_slots = total_slots
        self._live: Live | None = None
        self._last_snapshot: BlackboardSnapshot | None = None

    def start(self, initial: BlackboardSnapshot | None = None) -> None:
        if not self.console.is_terminal:
            return
        self._last_snapshot = initial
        renderable: Any = (
            render_swarm_dashboard(initial, theme=self.theme, total_slots=self.total_slots)
            if initial is not None
            else Panel("Initializing swarm...", border_style=self.theme.primary)
        )
        self._live = Live(renderable, console=self.console, refresh_per_second=6, transient=False)
        self._live.start()

    def update(self, snapshot: BlackboardSnapshot) -> None:
        self._last_snapshot = snapshot
        if self._live is not None:
            self._live.update(
                render_swarm_dashboard(snapshot, theme=self.theme, total_slots=self.total_slots)
            )

    def stop(self) -> None:
        if self._live is not None:
            if self._last_snapshot is not None:
                self._live.update(
                    render_swarm_dashboard(
                        self._last_snapshot, theme=self.theme, total_slots=self.total_slots
                    )
                )
            self._live.stop()
            self._live = None
        elif self._last_snapshot is not None:
            self.console.print(
                render_swarm_dashboard(
                    self._last_snapshot, theme=self.theme, total_slots=self.total_slots
                )
            )
