# ESE Agent (`ese`)

Local-first autonomous coding and single-task swarm CLI built natively for **Expert Streaming Engine (ESE)**.

Run `ese` directly from any terminal, from **ESE Studio's Launcher**, or from your local LLM launcher. All existing ESE engine commands (`ese serve`, `ese plan`, `ese doctor`, `ese build`, `ese calibrate`) stay untouched.

## Quickstart

```bash
# Interactive TUI (connects automatically to $ESE_ENDPOINT or http://127.0.0.1:8080)
ese

# One-shot prompt
ese -p "Explain the slot allocator in ese_agent/ese/slot_pool.py"

# Single-Task Swarm: scout -> parallel builders -> verifier self-healing -> reviewer
ese --swarm "Add JSON export to metrics CLI and add unit tests"

# Competitive Race Mode: 3 isolated git worktrees racing against your real test suite
ese --race 3 --verify-cmd "pytest -q" "Fix race condition in cache eviction"

# Parallel Thought Collapse: fan out N streams across ESE slots with mid-stream pruning
ese --think 16 "Design a lock-free ring buffer in C11 for NVMe prefetch queues"

# Harness² recursive self-improvement: propose K invariant + K domain edits, probe in parallel, adopt winner
ese --evolve 2 --verify-cmd "pytest -q" "Fix edge-case parsing in tokenizer"

# Preview the POST boot screen and live ESE diagnostics
ese --demo-boot
```

Engine commands still work identically:

```bash
ese doctor
ese plan /path/to/model.gguf
ese serve /path/to/model.gguf --slots 4
```

## ESE-Native Capabilities

- **Zero-config Studio & Launcher wiring**: Reads `ESE_ENDPOINT`, `ESE_TELEMETRY_URL`, `ESE_MODEL_ID`, `ESE_MODEL_CONTEXT`, `ESE_MODEL_ARCHITECTURE`, `ESE_MODEL_QUANTIZATION`, `ESE_KV_TYPE`, `ESE_CONCURRENT_SESSIONS`, `ESE_RESOURCE_PLAN_JSON`, `ESE_MODEL_INFO_JSON`, and `~/.config/ese/studio.toml`.
- **Live ESE Telemetry**: Polls `/v1/ese/telemetry`, `/metrics`, `/slots`, `/props`, `/lora-adapters`, and GPU VRAM to render active/total slots, tok/s, L1/L2 expert hit ratios, L3 DIO traffic, Flash-KV state, and MTP/speculative acceptance directly in the toolbar and `/ese status`.
- **Sticky `id_slot` & KV-Prefix Pinning**: Keeps the immutable system/memory prefix fixed and pins `main` and each swarm worker to distinct ESE `id_slot`s with `cache_prompt=True` so concurrent workers never thrash each other's KV cache.
- **Single-Task Swarm Engine (`/swarm` & `/race`)**:
  - SQLite WAL Blackboard holding one unified mission, deduplicated shared facts, DAG tasks, atomic `file_leases`, and an `@mention` message bus.
  - Concurrent `scout`, `builder-1..N`, `verifier`, and `reviewer` workers running over `asyncio` across ESE slots.
  - Live self-healing loop: when `verifier` hits a build or test failure, it reopens the owning builder's task and `@mentions` them with the failure trace.
  - Optional git worktree isolation (`--worktrees`) and Competitive Race Mode (`--race N`) merging the cleanest passing diff.
- **Parallel Thought Collapse (`/think`)**: Fans out 2–64 simultaneous SSE streams across ESE slots, aborts repetition/runaway/low-logprob branches mid-flight to free slots immediately, clusters survivors by canonical shingle similarity + length-normalized logprobs, and collapses Top-K via a Chief Synthesizer pass.
- **Harness² Recursive Self-Improvement (`/harness`, `/evolve`)**:
  - 8 editable, versioned harness components in `.ese-agent/harness/` (`system_prompt.md`, `guardrails.md`, `memory.md`, `tool_guidance.md`, `subagents.toml`, `skills/`, `scripts/`, `plugins/`) with SHA-256 KV-prefix pinning, snapshots, diffs, and instant rollback.
  - Task-level recursion: proposes `K` invariant + `K` domain-specific edits, probes candidate harnesses concurrently across ESE `id_slot`s in isolated sandboxes, and contrastively composes winning edits.
  - Harnessing-level recursion: updates `~/.ese-agent/harness/improvement_harness.{json,md}` with evidence-backed lessons that guide future proposals.
- **3-Tier Continuous Learning & RLVR Export (`/learn`, `/memory`)**:
  - Global (`~/.ese-agent/memory.db`) + Per-Repo (`.ese-agent/memory.db`) SQLite WAL + FTS5 BM25 storage.
  - Auto-captures **Error-to-Fix Reflexes** (surfacing known fixes automatically on repeat shell errors) and procedural skills with decay.
  - Auto-loads `AGENTS.md`, `CLAUDE.md`, and `.ese-agent/skills/*.md`.
  - Exports secret-redacted verified trajectories via `/learn export-rlvr` for ESE LoRA / RLVR training.

## Interactive Slash Commands

| Command | Action |
|---|---|
| `/swarm <goal>` | Launch the live multi-pane Single-Task Swarm Dashboard |
| `/race [N] <goal>` | Run N isolated worktree solvers and merge the cleanest passing diff |
| `/think [N] <prompt>` | Run N-stream Parallel Thought Collapse |
| `/harness [show\|edit\|history\|diff\|rollback]` | Inspect, edit, diff, or roll back the 8 Harness² components |
| `/evolve [--k N] [--mode parallel\|sequential] <task>` | Run Harness² propose -> parallel ESE probe -> compose -> reflect |
| `/ese [status\|slots\|metrics\|lora\|launch]` | Inspect live ESE runtime telemetry or launch a local server |
| `/learn [status\|add <rule>\|export-rlvr]` | Manage learned skills and export redacted RLVR JSONL |
| `/memory [list\|search\|reflexes\|forget]` | Inspect stored skills, episodes, and error reflexes |
| `/undo [N]` | Roll back recent file edit checkpoints |
| `/diff` | Syntax-highlighted workspace `git diff` |
| `/verify [cmd]` | Auto-detect and run project tests/linters/builds |
| `/mode [safe\|auto-edit\|yolo]` | Switch tool approval policy |
| `/compact` / `/resume` / `/fork` | Manage context window and SQLite session branches |
| `/theme [emerald\|cyber\|amber\|minimal]` | Switch terminal color palette |
