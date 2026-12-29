"""CLI entrypoint for ESE Agent (`ese` and `ese-agent`).

Running bare `ese` (or `ese --swarm ...`, `ese --think ...`, `ese -p ...`,
`ese agent ...`) launches the ESE Agent runtime directly. Engine subcommands
(`doctor`, `build`, `calibrate`, `hardware-profile`, `profile`, `validate-hybrid`,
`plan`, `serve`) dispatch cleanly to `tools/ese.py` with zero behavior change.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import sys
from pathlib import Path
from typing import Sequence

from ese_agent import __version__
from ese_agent.config import AgentConfig
from ese_agent.core.agent import AgentLoop
from ese_agent.ese.client import ESEClient
from ese_agent.ese.slot_pool import SlotPool
from ese_agent.ese.telemetry import TelemetryPoller
from ese_agent.ese.thought_collapse import CollapseConfig, ThoughtCollapseEngine
from ese_agent.harness.evolve import EvolveConfig, HarnessEvolver
from ese_agent.harness.reflector import ExperienceReflector
from ese_agent.harness.surface import HarnessSurface
from ese_agent.memory.store import MemoryStore
from ese_agent.swarm.coordinator import SwarmCoordinator
from ese_agent.ui.theme import THEMES, get_theme


ENGINE_SUBCOMMANDS = frozenset(
    {
        "doctor",
        "build",
        "calibrate",
        "hardware-profile",
        "profile",
        "validate-hybrid",
        "plan",
        "serve",
    }
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ese",
        description=(
            "ESE Agent - ESE-native autonomous coding & single-task swarm CLI.\n"
            "Run bare `ese` for the interactive TUI, or use engine subcommands "
            "(`ese serve`, `ese plan`, `ese doctor`, `ese build`, `ese calibrate`)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="One-shot task prompt (omit to start the interactive TUI).",
    )
    parser.add_argument("-p", "--print", dest="print_prompt", default=None, help="Run a one-shot prompt and exit.")
    parser.add_argument("--swarm", action="store_true", help="Run the prompt with the Single-Task Swarm Engine.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel swarm builder count.")
    parser.add_argument("--worktrees", action="store_true", default=None, help="Isolate swarm builders in git worktrees.")
    parser.add_argument("--no-worktrees", dest="worktrees", action="store_false", help="Use shared workspace with atomic file leases.")
    parser.add_argument("--race", type=int, default=None, metavar="N", help="Run Competitive Race Mode across N git worktrees.")
    parser.add_argument("--think", type=int, default=None, metavar="N", help="Run Parallel Thought Collapse across N ESE streams (2..64).")
    parser.add_argument("--evolve", type=int, default=None, metavar="K", help="Run Harness² recursive self-improvement (K invariant + K domain probes).")
    parser.add_argument("--evolve-mode", choices=("parallel", "sequential"), default="parallel", help="Probe execution mode for --evolve.")
    parser.add_argument("--verify-cmd", default="", help="Custom verification shell command for --swarm, --race, --think, or --evolve.")
    parser.add_argument("--model", default=None, help="Override active model ID.")
    parser.add_argument("--endpoint", default=None, help="ESE / OpenAI endpoint URL (default: $ESE_ENDPOINT or http://127.0.0.1:8080).")
    parser.add_argument("--api-key", default=None, help="API key override.")
    parser.add_argument("--slots", type=int, default=None, help="Override ESE parallel slot count.")
    parser.add_argument("--theme", choices=sorted(THEMES.keys()), default=None, help="UI palette (emerald, cyber, amber, minimal).")
    parser.add_argument("--resume", nargs="?", const="latest", default=None, help="Resume last session or specific session ID.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--yolo", action="store_true", help="Auto-approve edits and commands (keeps catastrophic guardrails).")
    mode_grp.add_argument("--safe", action="store_true", help="Confirm every write and command execution.")
    mode_grp.add_argument("--auto", "--auto-edit", dest="auto_edit", action="store_true", help="Auto-approve workspace edits; confirm shell commands.")
    parser.add_argument("--offline", action="store_true", help="Disable outbound web_fetch calls.")
    parser.add_argument("--no-boot", action="store_true", help="Skip the ASCII POST boot screen.")
    parser.add_argument("--demo-boot", action="store_true", help="Render the animated ASCII POST boot screen and exit.")
    parser.add_argument(
        "--studio-json",
        action="store_true",
        help="Run the NDJSON stdio bridge for ESE Studio.",
    )
    parser.add_argument("--version", action="version", version=f"ese-agent {__version__}")
    return parser


def _find_engine_module_path() -> Path | None:
    repo_candidate = Path(__file__).resolve().parents[2] / "tools" / "ese.py"
    if repo_candidate.is_file():
        return repo_candidate
    return None


def main_or_engine(argv: Sequence[str] | None = None) -> int:
    """Unified `ese` entrypoint: dispatches engine subcommands to `tools/ese.py`, everything else to ESE Agent."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in ENGINE_SUBCOMMANDS:
        engine_path = _find_engine_module_path()
        if engine_path is not None:
            spec = importlib.util.spec_from_file_location("_ese_engine_cli", engine_path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                return int(mod.main(raw))
    if raw and raw[0] == "agent":
        raw = raw[1:]
    return main(raw)


async def _run_async(args: argparse.Namespace) -> int:
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel

    from ese_agent.ui.boot import play_boot_sequence, render_boot_panel
    from ese_agent.ui.swarm_view import SwarmDashboard
    from ese_agent.ui.tui import InteractiveTUI

    mode_override: str | None = None
    if args.yolo:
        mode_override = "yolo"
    elif args.safe:
        mode_override = "safe"
    elif args.auto_edit:
        mode_override = "auto-edit"

    overrides = {
        "endpoint": args.endpoint,
        "api_key": args.api_key,
        "model": args.model,
        "slots": args.slots,
        "theme": args.theme,
        "mode": mode_override,
        "offline": True if args.offline else None,
        "no_boot": True if args.no_boot else None,
        "swarm_max_workers": args.workers,
        "swarm_use_worktrees": args.worktrees,
        "thought_branches": args.think,
    }
    config = AgentConfig.load(overrides=overrides)
    console = Console()
    pal = get_theme(config.theme)

    slot_pool = SlotPool(config.concurrent_sessions)
    client = ESEClient(
        config.endpoint,
        api_key=config.api_key,
        default_model=config.model_id,
        telemetry_base_url=config.effective_telemetry_endpoint,
    )
    memory = MemoryStore(
        config.repo_root,
        global_db=config.global_memory_db,
        repo_db=config.repo_memory_db,
    )
    telemetry = TelemetryPoller(config, client, slot_pool=slot_pool)

    try:
        if args.demo_boot:
            await telemetry.poll_once()
            if console.is_terminal and sys.stdout.isatty():
                await play_boot_sequence(console, config, telemetry.snapshot, memory.stats(), animate=True)
            else:
                console.print(render_boot_panel(config, telemetry.snapshot, memory.stats(), theme=pal))
            return 0

        prompt_text = args.print_prompt if args.print_prompt is not None else args.prompt

        # Harness² recursive self-improvement one-shot (`ese --evolve K "..."`)
        if args.evolve is not None and prompt_text:
            surface = HarnessSurface(config.repo_root, global_dir=config.global_dir)
            surface.sync_memory_md(memory)
            reflector = ExperienceReflector(global_dir=config.global_dir)
            evolver = HarnessEvolver(
                config,
                surface,
                reflector,
                client,
                slot_pool,
                evolve_config=EvolveConfig(
                    k_per_kind=max(1, min(4, args.evolve)),
                    mode=args.evolve_mode,
                    verify_cmd=args.verify_cmd,
                    model=config.model_id or client.default_model,
                ),
            )
            outcome = await evolver.evolve(prompt_text)
            console.print(
                f"[bold {pal.bright if outcome.adopted else pal.warn}]Harness² Evolve ({outcome.run_id}):[/] "
                f"{outcome.rationale} ({len(outcome.lessons)} lesson(s) persisted, {outcome.wall_s:.2f}s)"
            )
            return 0

        # Parallel Thought Collapse one-shot (`ese --think N "..."`)
        if args.think is not None and prompt_text:
            n_br = max(2, min(64, args.think))
            engine = ThoughtCollapseEngine(
                client,
                CollapseConfig(
                    model=config.model_id or client.default_model,
                    n_branches=n_br,
                    top_k=config.thought_top_k,
                    reasoning_effort=config.reasoning_effort,
                    early_exit_verified_k=2 if (args.verify_cmd and n_br >= 8) else 0,
                    straggler_cutoff_frac=0.75 if n_br >= 16 else 0.0,
                ),
                slot_pool=slot_pool,
            )
            res = await engine.collapse(prompt_text, verify_cmd=args.verify_cmd or None)
            console.print(
                Panel(
                    Markdown(res.final_solution or "(empty)"),
                    title=(
                        f"[bold {pal.bright}]ESE THOUGHT COLLAPSE[/] · "
                        f"{res.n_completed}/{res.n_branches} ok · pruned={res.n_pruned} · "
                        f"{res.aggregate_tok_s:.1f} tok/s · {res.selected_source}"
                    ),
                    border_style=pal.primary,
                )
            )
            return 0

        # Competitive Race Mode one-shot (`ese --race N "..."`)
        if args.race is not None and prompt_text:
            coord = SwarmCoordinator(
                config.repo_root,
                client,
                slot_pool,
                model=config.model_id or client.default_model,
                memory_store=memory,
                verify_cmd=args.verify_cmd,
            )
            outcome = await coord.run_race(prompt_text, n_racers=args.race, verify_cmd=args.verify_cmd)
            if outcome.winner and outcome.merged:
                console.print(
                    f"[bold {pal.bright}]Race winner merged:[/] {outcome.winner.racer_name} "
                    f"({outcome.winner.strategy}, {outcome.winner.diff_lines} diff lines, {outcome.wall_s:.2f}s)"
                )
                return 0
            console.print(f"[bold {pal.error}]Race finished without a merged winner.[/] {outcome.merge_error}")
            return 1

        # Single-Task Swarm one-shot (`ese --swarm "..."`)
        if args.swarm and prompt_text:
            dashboard = SwarmDashboard(console, theme=pal, total_slots=slot_pool.total_slots)
            coord = SwarmCoordinator(
                config.repo_root,
                client,
                slot_pool,
                model=config.model_id or client.default_model,
                memory_store=memory,
                max_builders=config.swarm_max_workers,
                use_worktrees=config.swarm_use_worktrees,
                max_heal_rounds=config.swarm_max_heal_rounds,
                verify_cmd=args.verify_cmd,
                on_update=dashboard.update,
            )
            dashboard.start()
            try:
                outcome = await coord.run_swarm(prompt_text)
            finally:
                dashboard.stop()
            console.print(outcome.summary)
            return 0 if outcome.success else 1

        # One-shot single-agent mode (`ese -p "..."` or `ese "..."`)
        agent = AgentLoop(
            config,
            client,
            slot_pool=slot_pool,
            telemetry=telemetry,
            memory_store=memory,
        )
        if args.resume:
            agent.resume_session(None if args.resume == "latest" else args.resume)

        if prompt_text:
            if args.print_prompt is not None:
                # Non-interactive script-friendly output
                res = await agent.run_turn(prompt_text)
                print(res.content)
                return 0
            res = await agent.run_turn(prompt_text)
            console.print(Markdown(res.content))
            return 0

        # Interactive TUI (`ese`)
        tui = InteractiveTUI(config, client, agent, telemetry, slot_pool, console=console)
        return await tui.run()
    finally:
        await client.aclose()


def _configure_console_io() -> None:
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except Exception:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_console_io()
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "agent":
        raw = raw[1:]
    parser = build_parser()
    args = parser.parse_args(raw)
    if args.studio_json:
        from ese_agent.studio_bridge import run_studio_bridge

        return run_studio_bridge(
            endpoint=args.endpoint,
            model=args.model,
            api_key=args.api_key,
        )
    try:
        return asyncio.run(_run_async(args))
    except KeyboardInterrupt:
        return 130
