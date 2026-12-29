"""Self-teaching agent tools for local-teacher GPU handoff (KV save -> unload -> train -> wake)."""

from __future__ import annotations

import json
from typing import Any, Callable

from ese_agent.core.session import SessionRecord
from ese_agent.ese.hibernate import GPUHandoffManager
from ese_agent.tools.registry import ToolDef, ToolExecutionResult, ToolRegistry


GPU_HANDOFF_SYSTEM_GUIDANCE = (
    "### GPU Handoff / Self-Hibernate (Local Teacher Workflow)\n"
    "You are running locally on the workstation's GPUs. Whenever you need to launch a GPU-intensive job "
    "(fine-tuning, LoRA/MoE training, RLVR rollouts, quantization, GGUF conversion on GPU, or full-GPU benchmarks):\n"
    "- NEVER run GPU training or heavy CUDA workloads directly via `run_shell` while your weights are loaded — it will OOM.\n"
    "- ALWAYS call `gpu_handoff_run` instead. It automatically saves your exact KV/SSM cache to disk, unloads your weights "
    "to free 100% of GPU VRAM, runs your training/eval command, reloads your weights, restores your exact KV/SSM cache "
    "with zero re-prefill, and returns the exit code, log tail, and any `summary_files` (e.g. `metrics.json`) directly in the tool result "
    "so you can analyze the results and continue iterating.\n"
    "- Call `gpu_handoff_status` first if you want to inspect free VRAM, active KV slots, or verify handoff readiness."
)


def register_gpu_handoff_tools(
    registry: ToolRegistry,
    manager: GPUHandoffManager,
    *,
    get_session: Callable[[], SessionRecord | None] | None = None,
    get_slot_id: Callable[[], int] | None = None,
    on_status: Callable[[str], Any] | None = None,
) -> None:
    """Register `gpu_handoff_status` and `gpu_handoff_run` on `registry`."""

    async def gpu_handoff_status() -> ToolExecutionResult:
        st = await manager.status()
        return ToolExecutionResult(
            tool_name="gpu_handoff_status",
            ok=True,
            output=json.dumps(st, indent=2),
            meta=st,
        )

    async def gpu_handoff_run(
        command: str,
        description: str = "",
        summary_files: list[str] | None = None,
        cwd: str = "",
        timeout_s: float = 14400.0,
        reload_model: str = "",
    ) -> ToolExecutionResult:
        if not (command or "").strip():
            return ToolExecutionResult(
                tool_name="gpu_handoff_run",
                ok=False,
                output="gpu_handoff_run requires a non-empty `command`.",
            )

        resolved_cwd = registry.resolve_workspace_path(cwd, allow_outside=True) if cwd else registry.workspace_root
        session = get_session() if get_session is not None else None
        slot_ids = [get_slot_id()] if get_slot_id is not None else None

        res = await manager.run_with_handoff(
            command,
            description=description,
            summary_files=summary_files,
            cwd=resolved_cwd,
            timeout_s=float(timeout_s),
            slot_ids=slot_ids,
            reload_model=reload_model,
            session=session,
            on_status=on_status,
        )
        return ToolExecutionResult(
            tool_name="gpu_handoff_run",
            ok=res.ok,
            output=res.format_for_teacher(),
            exit_code=res.job_exit_code,
            meta={
                "snapshot_id": res.snapshot_id,
                "backend": res.backend,
                "hibernated": res.hibernated,
                "woke": res.woke,
                "kv_saved_slots": res.kv_saved_slots,
                "kv_restored_slots": res.kv_restored_slots,
                "job_log_path": res.job_log_path,
                "job_wall_s": res.job_wall_s,
            },
        )

    registry.register(
        ToolDef(
            name="gpu_handoff_status",
            description=(
                "Inspect GPU VRAM, active ESE KV slots, saved hibernate snapshots, and whether "
                "self-hibernate GPU handoff (`gpu_handoff_run`) is ready on the current endpoint."
            ),
            parameters={
                "type": "object",
                "properties": {},
            },
            handler=gpu_handoff_status,
            permission="read",
        )
    )

    registry.register(
        ToolDef(
            name="gpu_handoff_run",
            description=(
                "Safely hibernate yourself to free 100% of GPU VRAM, run a GPU-heavy command "
                "(training, fine-tuning, RLVR, quantization, or full-GPU benchmarks), then reload "
                "your weights, restore your exact KV/SSM cache without re-prefilling, and return "
                "the exit code, log tail, and requested `summary_files` so you can continue directly "
                "from the results. ALWAYS use this instead of `run_shell` for GPU training/eval jobs "
                "while running locally on the same GPUs."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to run once all GPUs are freed (e.g., training or benchmark script).",
                    },
                    "description": {
                        "type": "string",
                        "description": "Short label for the hibernate snapshot (e.g. 'stage1_lora_train').",
                    },
                    "summary_files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional paths (e.g. ['outputs/metrics.json']) to read and return automatically after the job finishes.",
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Optional working directory for the job (defaults to workspace root).",
                    },
                    "timeout_s": {
                        "type": "number",
                        "description": "Max job runtime in seconds before cleanly terminating and waking back up (default: 14400 = 4h).",
                    },
                    "reload_model": {
                        "type": "string",
                        "description": "Optional model slot ID or GGUF path to wake up with instead of the previous weights (skips binary KV restore if weights changed).",
                    },
                },
                "required": ["command"],
            },
            handler=gpu_handoff_run,
            permission="exec",
        )
    )
