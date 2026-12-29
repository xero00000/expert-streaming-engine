"""ESE-Native Parallel Thought Collapse Engine (N = 2..64 concurrent streams).

Fans out `N` diverse specialist reasoning streams across ESE parallel slots
simultaneously over async SSE, prunes degenerate/stalled/collapsed streams
mid-flight (releasing ESE slots immediately), pre-ranks survivors via
length-normalized logprobs + canonical shingle consensus clustering + optional
local verifier check, and collapses Top-K diverse solutions through a
low-temperature Chief Synthesizer pass.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import math
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from ese_agent.ese.client import ESEClient
from ese_agent.ese.slot_pool import SlotPool


# ---------------------------------------------------------------------------
# Standalone Text / Repetition / Code Extraction Helpers
# ---------------------------------------------------------------------------

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)


def strip_think_tags(text: str) -> str:
    """Remove `<think>...</think>` reasoning spans and return clean answer text."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def extract_fenced_blocks(text: str) -> list[tuple[str, str]]:
    """Extract `(language, body)` tuples for closed Markdown fenced code blocks."""
    return [
        (m.group(1).strip().lower(), m.group(2).strip())
        for m in _FENCED_BLOCK_RE.finditer(text or "")
    ]


def has_repetition_loop(text: str) -> bool:
    """Detect degenerate character-tail or n-gram repetition loops mid-stream."""
    if not text or len(text) < 120:
        return False
    tail = text[-1200:]

    # 1. Exact repeating suffix period (lengths 8..160 repeated >= 4 times)
    n = len(tail)
    for period in range(8, min(160, n // 4) + 1):
        unit = tail[n - period :]
        if not unit.strip():
            continue
        repeats = 1
        pos = n - 2 * period
        while pos >= 0 and tail[pos : pos + period] == unit:
            repeats += 1
            pos -= period
        if repeats >= 4:
            return True

    # 2. High-frequency repeating non-empty lines in the tail
    lines = [ln.strip() for ln in tail.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 8:
        counts: dict[str, int] = {}
        for ln in lines[-20:]:
            counts[ln] = counts.get(ln, 0) + 1
            if counts[ln] >= 5:
                return True

    return False


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class BranchConfig:
    branch_id: int
    persona_name: str
    system_suffix: str
    temperature: float
    top_p: float
    top_k: int
    seed: int


@dataclass
class VerifyOutcome:
    passed: bool
    score: float
    reason: str = ""
    stderr: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BranchResult:
    branch_id: int
    persona_name: str
    temperature: float
    seed: int
    status: str  # "completed" | "pruned" | "error"
    prune_reason: str = ""
    reasoning: str = ""
    content: str = ""
    completion_tokens: int = 0
    prompt_tokens: int = 0
    wall_s: float = 0.0
    finish_reason: str = ""
    slot_id: int = -1
    verification: VerifyOutcome | None = None
    cluster_id: int = -1
    consensus_cluster_size: int = 1
    fast_syntax_ok: bool = False
    static_score: float = 0.0
    sum_logprob: float = 0.0
    mean_logprob: float | None = None
    min_token_logprob: float | None = None
    logprob_tokens: int = 0

    def to_summary(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "persona_name": self.persona_name,
            "temperature": self.temperature,
            "seed": self.seed,
            "slot_id": self.slot_id,
            "status": self.status,
            "prune_reason": self.prune_reason,
            "completion_tokens": self.completion_tokens,
            "wall_s": round(self.wall_s, 3),
            "cluster_id": self.cluster_id,
            "consensus_cluster_size": self.consensus_cluster_size,
            "fast_syntax_ok": self.fast_syntax_ok,
            "static_score": round(self.static_score, 3),
            "mean_logprob": round(self.mean_logprob, 5) if self.mean_logprob is not None else None,
            "verified_passed": self.verification.passed if self.verification else None,
            "verified_score": self.verification.score if self.verification else None,
            "verified_reason": self.verification.reason if self.verification else "",
        }


@dataclass
class CollapseConfig:
    model: str = ""
    n_branches: int = 8
    top_k: int = 4
    max_concurrency: int = 64
    max_tokens: int = 3072
    synth_max_tokens: int = 4096
    synth_temperature: float = 0.2
    reasoning_effort: str = "high"
    domain: str = "coding"
    # Mid-stream pruning controls
    enable_early_pruning: bool = True
    max_think_chars: int = 10000
    prune_check_interval_chars: int = 160
    branch_timeout_s: float = 180.0
    synth_timeout_s: float = 240.0
    # Logprob tracking & collapse pruning
    request_logprobs: bool = True
    n_probs: int = 1
    enable_logprob_collapse_prune: bool = True
    logprob_collapse_min_tokens: int = 32
    logprob_collapse_mean_thresh: float = -4.5
    max_slow_verify_k: int = 0
    always_synthesize: bool = True
    verify_workers: int = 8
    base_seed: int = 42
    # Live early-exit & straggler cutoff for high-branch parallel thought collapse (e.g. 16..64x)
    early_exit_verified_k: int = 0
    straggler_cutoff_frac: float = 0.0
    straggler_grace_s: float = 12.0


@dataclass
class CollapseResult:
    domain: str
    n_branches: int
    n_completed: int
    n_pruned: int
    n_errors: int
    branch_survival_rate: float
    prune_reasons: dict[str, int]
    round1_tokens: int
    synth_tokens: int
    total_completion_tokens: int
    round1_wall_s: float
    synth_wall_s: float
    total_wall_s: float
    round1_aggregate_tok_s: float
    aggregate_tok_s: float
    synthesizer_called: bool
    synthesizer_passed: bool | None
    selected_source: str  # "synthesizer" | "verified_branch_fallback" | "top_cluster_fallback"
    top_k_branch_ids: list[int]
    cluster_summary: list[dict[str, Any]]
    final_solution: str
    final_reasoning: str
    final_verification: VerifyOutcome | None
    branches: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.final_verification is not None:
            d["final_verification"] = self.final_verification.to_dict()
        return d


# ---------------------------------------------------------------------------
# Specialist Personas & Early Pruning
# ---------------------------------------------------------------------------

_DOMAIN_PERSONAS: dict[str, list[tuple[str, str]]] = {
    "coding": [
        ("greedy_precise", "Be maximally direct and exact; verify every boundary condition before coding."),
        ("first_principles", "Derive invariants and loop preconditions from first principles first."),
        ("edge_case_hunter", "Focus on empty inputs, overflow, boundary indices, and malformed input."),
        ("minimal_clean", "Write the shortest, zero-dependency, most readable optimal implementation."),
        ("algo_optimizer", "Optimize time/space complexity and tight inner-loop constants."),
        ("defensive_verifier", "Dry-run 3 adversarial counterexamples against your implementation."),
        ("data_structure", "Choose the cleanest exact data structure and check off-by-one edges."),
        ("alt_paradigm", "Explore an orthogonal algorithmic formulation (iterative vs DP vs math)."),
    ],
    "systems": [
        ("abi_exact", "Verify struct alignment, integer width, signedness, and byte order."),
        ("zero_panic", "Guard every slice, pointer, allocation, and error return cleanly."),
        ("concurrency_safe", "Audit lock ordering, atomic visibility, and race conditions."),
        ("minimal_clean", "Write warning-free, idiomatic systems code with minimal surface area."),
        ("perf_cache", "Minimize allocations, cache misses, and branch mispredictions."),
        ("error_paths", "Verify cleanup and resource release on every failure branch."),
        ("protocol_strict", "Match wire framing, bounds checks, and error precedence verbatim."),
        ("differential", "Hand-trace empty, 1-element, and maximal inputs before finalizing."),
    ],
    "debug": [
        ("root_cause", "Isolate the exact root cause and apply the smallest surgical fix."),
        ("interface_audit", "Audit caller/callee contracts and invariants across module boundaries."),
        ("state_trace", "Trace state mutations step by step from input to failure point."),
        ("regression_guard", "Verify the fix preserves every existing passing behavior."),
        ("boundary_check", "Check `<` vs `<=`, null/None handling, and resource lifetimes."),
        ("concurrency_check", "Check async cancellation, lock contention, and stale cache state."),
        ("minimal_patch", "Avoid unrelated refactors; keep the diff tight and verifiable."),
        ("adversarial_test", "Construct a failing test case that directly reproduces the bug."),
    ],
    "architecture": [
        ("minimal_design", "Favor simple composable interfaces over deep abstraction hierarchies."),
        ("failure_modes", "Design explicitly for partial failures, timeouts, and retries."),
        ("data_flow", "Center the architecture around clean state ownership and data flow."),
        ("performance", "Design for hot-path throughput, batching, and memory locality."),
        ("testability", "Isolate I/O so core invariants are deterministic and unit-testable."),
        ("operational", "Prioritize observability, explicit error messages, and safe defaults."),
        ("incremental", "Provide a clean migration path with zero breaking regressions."),
        ("tradeoffs", "State key trade-offs clearly and justify the recommended option."),
    ],
}


def build_branch_configs(
    n_branches: int,
    *,
    domain: str = "coding",
    base_seed: int = 42,
) -> list[BranchConfig]:
    """Generate `N` diverse specialist configs (branch 0 is low-temp deterministic anchor)."""
    n = max(1, min(64, int(n_branches)))
    personas = _DOMAIN_PERSONAS.get(domain, _DOMAIN_PERSONAS["coding"])
    temp_ring = [0.20, 0.35, 0.45, 0.55, 0.65, 0.72, 0.80, 0.90]
    top_p_ring = [0.90, 0.92, 0.95, 0.95, 0.96, 0.97, 0.98, 0.95]
    top_k_ring = [16, 20, 24, 32, 40, 48, 64, 32]

    configs: list[BranchConfig] = []
    for i in range(n):
        p_name, p_hint = personas[i % len(personas)]
        wave = i // len(personas)
        if i == 0:
            temp, top_p, top_k = 0.20, 0.90, 16
        else:
            jitter = ((wave % 4) - 1.5) * 0.04
            temp = round(max(0.25, min(0.98, temp_ring[i % len(temp_ring)] + jitter)), 3)
            top_p = top_p_ring[(i + wave) % len(top_p_ring)]
            top_k = top_k_ring[(i + wave) % len(top_k_ring)]
        configs.append(
            BranchConfig(
                branch_id=i,
                persona_name=f"{p_name}_w{wave}" if wave > 0 else p_name,
                system_suffix=f"\n[BRANCH STRATEGY — {p_name.upper()}]: {p_hint}",
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                seed=base_seed + i * 97,
            )
        )
    return configs


def check_early_prune(
    reasoning: str,
    content: str,
    *,
    domain: str = "coding",
    max_think_chars: int = 10000,
) -> str | None:
    """Return prune reason string if an in-flight stream should be aborted immediately."""
    combined = f"{reasoning}\n{content}" if reasoning else content
    if len(combined) >= 240 and has_repetition_loop(combined[-3000:]):
        return "repetition_loop"
    if len(reasoning) > max_think_chars and not content.strip():
        return "think_runaway"
    if "<think>" in content and "</think>" not in content and len(content) > max_think_chars:
        return "think_runaway"

    ans = strip_think_tags(content) if ("</think>" in content or not content.lstrip().startswith("<think>")) else ""
    if not ans:
        return None

    if domain in ("coding", "debug"):
        blocks = extract_fenced_blocks(ans)
        if blocks:
            lang, body = blocks[-1]
            if lang in ("python", "py") and len(body) >= 20:
                try:
                    ast.parse(body)
                except SyntaxError:
                    return "syntax_early_fail"
    return None


# ---------------------------------------------------------------------------
# Consensus Clustering & Ranking
# ---------------------------------------------------------------------------


def _canonical_signature(content: str) -> tuple[str, set[str]]:
    ans = strip_think_tags(content)
    blocks = extract_fenced_blocks(ans)
    core = blocks[-1][1] if blocks else ans
    no_cmt = re.sub(r"(?m)//[^\n]*$|#[^\n]*$|--[^\n]*$", "", core)
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|0x[0-9a-fA-F]+|\d+|[^\sA-Za-z0-9_]", no_cmt)
    canon = " ".join(toks[:400])
    if len(toks) < 4:
        shingles = {canon} if canon else set()
    else:
        shingles = {" ".join(toks[i : i + 4]) for i in range(min(len(toks) - 3, 250))}
    return canon, shingles


def check_fast_syntax_ok(content: str, domain: str = "coding") -> bool:
    ans = strip_think_tags(content)
    if not ans or len(ans) < 4:
        return False
    blocks = extract_fenced_blocks(ans)
    if blocks:
        lang, body = blocks[-1]
        if len(body.strip()) < 6:
            return False
        if lang in ("python", "py"):
            try:
                ast.parse(body)
                return True
            except SyntaxError:
                return False
        if lang in ("rust", "rs", "c", "cpp", "c++", "js", "ts", "go"):
            return (
                body.count("{") == body.count("}")
                and body.count("(") == body.count(")")
                and body.count("[") == body.count("]")
            )
        return True
    if domain == "coding":
        try:
            ast.parse(ans)
            return len(ans.strip()) >= 8
        except SyntaxError:
            return len(ans.strip()) >= 16
    return len(ans.strip()) >= 8


def _static_quality_score(content: str) -> float:
    ans = strip_think_tags(content)
    if not ans or len(ans) < 8:
        return 0.0
    score = 0.35
    blocks = extract_fenced_blocks(ans)
    if blocks:
        score += 0.25
        lang, body = blocks[-1]
        if lang in ("python", "py"):
            try:
                ast.parse(body)
                score += 0.30
            except SyntaxError:
                score -= 0.25
        elif body.count("{") == body.count("}") and body.count("(") == body.count(")"):
            score += 0.25
    return max(0.0, min(1.0, score))


def branch_rank_key(
    b: BranchResult,
    cluster_sizes: dict[int, int] | None = None,
) -> tuple[int, int, int, float, float, float, int]:
    v_pass = 1 if (b.verification is not None and b.verification.passed) else 0
    fast_ok = 1 if b.fast_syntax_ok else 0
    csize = int(cluster_sizes.get(b.cluster_id, b.consensus_cluster_size)) if cluster_sizes else int(b.consensus_cluster_size)
    mean_lp = float(b.mean_logprob) if (b.mean_logprob is not None and math.isfinite(b.mean_logprob)) else -1e9
    v_score = float(b.verification.score) if b.verification is not None else 0.0
    return (v_pass, fast_ok, csize, mean_lp, v_score, float(b.static_score), -len(b.content))


def cluster_and_select_top_k(
    branches: list[BranchResult],
    *,
    domain: str = "coding",
    top_k: int = 4,
    jaccard_thresh: float = 0.72,
) -> tuple[list[BranchResult], list[dict[str, Any]], dict[int, int]]:
    survivors = [b for b in branches if b.status == "completed" and (b.content or "").strip()]
    if not survivors:
        return [], [], {}

    sigs: dict[int, tuple[str, set[str]]] = {}
    for b in survivors:
        b.static_score = _static_quality_score(b.content)
        b.fast_syntax_ok = check_fast_syntax_ok(b.content, domain=domain)
        sigs[b.branch_id] = _canonical_signature(b.content)

    clusters: list[dict[str, Any]] = []
    for b in survivors:
        canon, sh = sigs[b.branch_id]
        c_hash = hashlib.sha1(canon.encode("utf-8")).hexdigest()[:12]
        matched = -1
        for cid, cl in enumerate(clusters):
            if cl["hash"] == c_hash and canon:
                matched = cid
                break
            ref_sh: set[str] = cl["shingles"]
            if sh and ref_sh:
                inter = len(sh & ref_sh)
                union = len(sh | ref_sh)
                if union > 0 and (inter / union) >= jaccard_thresh:
                    matched = cid
                    break
        if matched >= 0:
            b.cluster_id = matched
            clusters[matched]["members"].append(b)
        else:
            cid = len(clusters)
            b.cluster_id = cid
            clusters.append({"cluster_id": cid, "hash": c_hash, "shingles": sh, "members": [b]})

    cluster_sizes = {cl["cluster_id"]: len(cl["members"]) for cl in clusters}
    for cl in clusters:
        for m in cl["members"]:
            m.consensus_cluster_size = cluster_sizes[cl["cluster_id"]]
        cl["members"].sort(key=lambda m: branch_rank_key(m, cluster_sizes), reverse=True)
        rep: BranchResult = cl["members"][0]
        cl["rep"] = rep
        cl["size"] = len(cl["members"])
        cl["any_passed"] = any(m.verification and m.verification.passed for m in cl["members"])
        cl["any_fast_syntax_ok"] = any(m.fast_syntax_ok for m in cl["members"])
        cl["max_v_score"] = max((m.verification.score for m in cl["members"] if m.verification), default=-1.0)
        rep_lp = float(rep.mean_logprob) if (rep.mean_logprob is not None and math.isfinite(rep.mean_logprob)) else -1e9
        cl["rank_key"] = (
            1 if cl["any_passed"] else 0,
            1 if cl["any_fast_syntax_ok"] else 0,
            int(cl["size"]),
            rep_lp,
            cl["max_v_score"],
            rep.static_score,
        )

    clusters.sort(key=lambda c: c["rank_key"], reverse=True)
    summaries = [
        {
            "cluster_id": cl["cluster_id"],
            "size": cl["size"],
            "rep_branch_id": cl["rep"].branch_id,
            "any_passed": cl["any_passed"],
            "rep_fast_syntax_ok": cl["rep"].fast_syntax_ok,
            "rep_mean_logprob": round(cl["rep"].mean_logprob, 5) if cl["rep"].mean_logprob is not None else None,
            "rep_static_score": round(cl["rep"].static_score, 3),
        }
        for cl in clusters
    ]

    selected: list[BranchResult] = []
    seen: set[int] = set()
    for cl in clusters:
        if len(selected) >= top_k:
            break
        selected.append(cl["rep"])
        seen.add(cl["rep"].branch_id)
    if len(selected) < top_k:
        rest = sorted(
            (b for b in survivors if b.branch_id not in seen),
            key=lambda b: branch_rank_key(b, cluster_sizes),
            reverse=True,
        )
        for b in rest:
            if len(selected) >= top_k:
                break
            selected.append(b)
            seen.add(b.branch_id)

    return selected, summaries, cluster_sizes


# ---------------------------------------------------------------------------
# Chief Synthesizer & Shell Verifier Helper
# ---------------------------------------------------------------------------

CHIEF_SYNTHESIZER_SYSTEM = (
    "You are the ESE Chief Synthesizer. You receive a technical problem along with "
    "Top-K diverse candidate solutions generated in parallel across ESE slots, "
    "their consensus cluster counts, length-normalized confidence scores, and any "
    "verifier diagnostics. Cross-audit all candidates, eliminate edge-case flaws, "
    "and emit one clean final solution matching the original prompt's format."
)


def build_synthesizer_messages(
    system_prompt: str,
    user_prompt: str,
    top_k_branches: list[BranchResult],
    cluster_sizes: dict[int, int],
) -> list[dict[str, str]]:
    parts: list[str] = []
    for idx, b in enumerate(top_k_branches):
        label = chr(ord("A") + idx)
        csize = cluster_sizes.get(b.cluster_id, b.consensus_cluster_size)
        lp_s = f", mean_logprob={b.mean_logprob:.4f}" if b.mean_logprob is not None else ""
        header = (
            f"=== Candidate {label} (branch={b.branch_id}, strategy={b.persona_name}, "
            f"cluster_size={csize}, syntax_ok={b.fast_syntax_ok}{lp_s}, temp={b.temperature}) ==="
        )
        diag = ""
        if b.verification is not None:
            st = "PASSED" if b.verification.passed else "FAILED"
            diag = f"Verifier: {st} (score={b.verification.score:.3f}, reason={b.verification.reason})\n"
            if b.verification.stderr and not b.verification.passed:
                diag += f"Diagnostic stderr:\n{b.verification.stderr[:600]}\n"
        body = strip_think_tags(b.content)[:3500]
        parts.append(f"{header}\n{diag}Solution:\n{body}")

    synth_user = (
        f"### Problem\n{user_prompt}\n\n"
        f"### Parallel Candidates ({len(top_k_branches)} selected)\n\n"
        + "\n\n".join(parts)
        + "\n\n### Task\nSynthesize one clean, verified final solution."
    )
    sys_msg = (
        f"{system_prompt.strip()}\n\n{CHIEF_SYNTHESIZER_SYSTEM}"
        if system_prompt.strip()
        else CHIEF_SYNTHESIZER_SYSTEM
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": synth_user},
    ]


def make_shell_verifier(command: str, *, timeout: float = 30.0) -> Callable[[str], VerifyOutcome]:
    """Create a verifier that pipes a candidate's extracted code/text into `command` via stdin."""

    def _verify(candidate_text: str) -> VerifyOutcome:
        ans = strip_think_tags(candidate_text)
        blocks = extract_fenced_blocks(ans)
        payload = blocks[-1][1] if blocks else ans
        try:
            proc = subprocess.run(
                command,
                shell=True,
                input=payload,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            passed = proc.returncode == 0
            return VerifyOutcome(
                passed=passed,
                score=1.0 if passed else 0.0,
                reason="ok" if passed else f"exit_{proc.returncode}",
                stderr=(proc.stderr or proc.stdout or "")[-600:],
            )
        except subprocess.TimeoutExpired:
            return VerifyOutcome(passed=False, score=0.0, reason="timeout", stderr="verifier timed out")
        except Exception as exc:
            return VerifyOutcome(passed=False, score=0.0, reason="error", stderr=str(exc))

    return _verify


VerifierFn = Callable[[str], VerifyOutcome | tuple[bool, float, str, str]]


def _coerce_verify(res: Any) -> VerifyOutcome:
    if isinstance(res, VerifyOutcome):
        return res
    if isinstance(res, tuple) and len(res) >= 2:
        return VerifyOutcome(
            passed=bool(res[0]),
            score=float(res[1]),
            reason=str(res[2]) if len(res) > 2 else "",
            stderr=str(res[3]) if len(res) > 3 else "",
        )
    raise TypeError(f"Unsupported verifier outcome: {type(res)}")


# ---------------------------------------------------------------------------
# Parallel Thought Collapse Engine
# ---------------------------------------------------------------------------


class ThoughtCollapseEngine:
    """Async N-branch parallel fan-out + early pruning + consensus/verifier Chief Synthesizer."""

    def __init__(
        self,
        client: ESEClient,
        config: CollapseConfig | None = None,
        slot_pool: SlotPool | None = None,
    ) -> None:
        self.client = client
        self.cfg = config or CollapseConfig(model=client.default_model)
        self.slot_pool = slot_pool

    async def _run_single_branch(
        self,
        bcfg: BranchConfig,
        system_prompt: str,
        user_prompt: str,
        sem: asyncio.Semaphore,
        on_progress: Callable[[dict[str, Any]], Any] | None = None,
    ) -> BranchResult:
        # Keep system_prompt 100% identical across all N branches and append the short
        # branch strategy suffix to the END of user_prompt so ESE zero-copy Radix CoW
        # shares ~98% of the prompt prefix across all parallel streams.
        sys_text = system_prompt.strip()
        suffix = bcfg.system_suffix.strip()
        user_text = f"{user_prompt.rstrip()}\n\n{suffix}" if suffix else user_prompt
        messages: list[dict[str, str]] = []
        if sys_text:
            messages.append({"role": "system", "content": sys_text})
        messages.append({"role": "user", "content": user_text})

        async with sem:
            t0 = time.perf_counter()
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            comp_tokens = 0
            prompt_tokens = 0
            finish_reason = ""
            chars_since_check = 0
            sum_lp = 0.0
            lp_tokens = 0
            min_lp: float | None = None
            status = "completed"
            prune_reason = ""
            assigned_slot = -1

            async def _exec(slot_id: int) -> None:
                nonlocal comp_tokens, prompt_tokens, finish_reason, chars_since_check
                nonlocal sum_lp, lp_tokens, min_lp, status, prune_reason, assigned_slot
                assigned_slot = slot_id
                try:
                    async for chunk in self.client.chat_stream(
                        messages,
                        model=self.cfg.model or self.client.default_model,
                        temperature=bcfg.temperature,
                        top_p=bcfg.top_p,
                        top_k=bcfg.top_k,
                        seed=bcfg.seed,
                        max_tokens=self.cfg.max_tokens,
                        id_slot=slot_id if slot_id >= 0 else None,
                        cache_prompt=True,
                        reasoning_effort=self.cfg.reasoning_effort,
                        logprobs=self.cfg.request_logprobs,
                        n_probs=self.cfg.n_probs,
                        timeout=self.cfg.branch_timeout_s,
                    ):
                        if chunk.content:
                            content_parts.append(chunk.content)
                            chars_since_check += len(chunk.content)
                        if chunk.reasoning:
                            reasoning_parts.append(chunk.reasoning)
                            chars_since_check += len(chunk.reasoning)
                        for lp in chunk.logprobs:
                            sum_lp += lp
                            lp_tokens += 1
                            if min_lp is None or lp < min_lp:
                                min_lp = lp
                        if chunk.finish_reason:
                            finish_reason = chunk.finish_reason
                        if chunk.usage:
                            comp_tokens = int(chunk.usage.get("completion_tokens") or comp_tokens)
                            prompt_tokens = int(chunk.usage.get("prompt_tokens") or prompt_tokens)

                        if self.cfg.enable_early_pruning:
                            if (
                                self.cfg.enable_logprob_collapse_prune
                                and lp_tokens >= self.cfg.logprob_collapse_min_tokens
                            ):
                                cur_mean = sum_lp / lp_tokens
                                if cur_mean < self.cfg.logprob_collapse_mean_thresh:
                                    status = "pruned"
                                    prune_reason = "logprob_collapse"
                                    finish_reason = "pruned"
                                    break
                            if chars_since_check >= self.cfg.prune_check_interval_chars:
                                chars_since_check = 0
                                reason = check_early_prune(
                                    "".join(reasoning_parts),
                                    "".join(content_parts),
                                    domain=self.cfg.domain,
                                    max_think_chars=self.cfg.max_think_chars,
                                )
                                if reason:
                                    status = "pruned"
                                    prune_reason = reason
                                    finish_reason = "pruned"
                                    break
                except asyncio.TimeoutError:
                    status = "pruned"
                    prune_reason = "branch_timeout"
                    finish_reason = "timeout"
                except Exception as exc:
                    status = "error"
                    prune_reason = str(exc)[:200]
                    finish_reason = "error"

            if self.slot_pool is not None:
                async with self.slot_pool.acquire(
                    f"think-{bcfg.branch_id}",
                    allow_auto_overflow=True,
                ) as slot_id:
                    await _exec(slot_id)
            else:
                await _exec(-1)

            wall_s = max(1e-6, time.perf_counter() - t0)
            reasoning = "".join(reasoning_parts)
            content = "".join(content_parts)
            if comp_tokens <= 0:
                comp_tokens = max(lp_tokens, (len(reasoning) + len(content)) // 4)
            mean_lp = (sum_lp / lp_tokens) if lp_tokens > 0 else None

            res = BranchResult(
                branch_id=bcfg.branch_id,
                persona_name=bcfg.persona_name,
                temperature=bcfg.temperature,
                seed=bcfg.seed,
                status=status,
                prune_reason=prune_reason,
                reasoning=reasoning,
                content=content,
                completion_tokens=comp_tokens,
                prompt_tokens=prompt_tokens,
                wall_s=wall_s,
                finish_reason=finish_reason or "stop",
                slot_id=assigned_slot,
                sum_logprob=sum_lp,
                mean_logprob=mean_lp,
                min_token_logprob=min_lp,
                logprob_tokens=lp_tokens,
            )
            if on_progress is not None:
                cb_res = on_progress({"event": "branch_done", "branch": res.to_summary()})
                if asyncio.iscoroutine(cb_res):
                    await cb_res
            return res

    async def collapse(
        self,
        user_prompt: str,
        *,
        system_prompt: str = "",
        verifier: VerifierFn | None = None,
        verify_cmd: str | None = None,
        on_progress: Callable[[dict[str, Any]], Any] | None = None,
    ) -> CollapseResult:
        """Run N-way parallel generation, optional verification, and Chief Synthesizer collapse."""
        t_start = time.perf_counter()
        active_verifier = verifier or (make_shell_verifier(verify_cmd) if verify_cmd else None)

        branch_cfgs = build_branch_configs(
            self.cfg.n_branches,
            domain=self.cfg.domain,
            base_seed=self.cfg.base_seed,
        )
        sem = asyncio.Semaphore(max(1, min(self.cfg.max_concurrency, len(branch_cfgs))))

        t_r1 = time.perf_counter()
        use_live_control = (
            (self.cfg.early_exit_verified_k > 0 and active_verifier is not None)
            or self.cfg.straggler_cutoff_frac > 0.0
        )
        if not use_live_control:
            branches = list(
                await asyncio.gather(
                    *(
                        self._run_single_branch(bcfg, system_prompt, user_prompt, sem, on_progress)
                        for bcfg in branch_cfgs
                    )
                )
            )
            round1_wall_s = max(1e-6, time.perf_counter() - t_r1)
            round1_tokens = sum(b.completion_tokens for b in branches)

            # Optional parallel verification over completed survivors
            survivors = [b for b in branches if b.status == "completed" and b.content.strip()]
            if active_verifier is not None and survivors:
                verify_targets = survivors
                if self.cfg.max_slow_verify_k > 0 and len(survivors) > self.cfg.max_slow_verify_k:
                    verify_targets, _, _ = cluster_and_select_top_k(
                        survivors, domain=self.cfg.domain, top_k=self.cfg.max_slow_verify_k
                    )
                loop = asyncio.get_running_loop()
                with ThreadPoolExecutor(max_workers=max(1, self.cfg.verify_workers)) as pool:
                    outcomes = await asyncio.gather(
                        *(loop.run_in_executor(pool, active_verifier, b.content) for b in verify_targets)
                    )
                for b, out in zip(verify_targets, outcomes):
                    b.verification = _coerce_verify(out)
        else:
            loop = asyncio.get_running_loop()
            v_pool = (
                ThreadPoolExecutor(max_workers=max(1, self.cfg.verify_workers))
                if active_verifier is not None
                else None
            )
            task_to_bcfg: dict[asyncio.Task[BranchResult], BranchConfig] = {}
            for bcfg in branch_cfgs:
                t = asyncio.create_task(
                    self._run_single_branch(bcfg, system_prompt, user_prompt, sem, on_progress)
                )
                task_to_bcfg[t] = bcfg
            pending: set[asyncio.Task[BranchResult]] = set(task_to_bcfg.keys())
            v_futs: dict[asyncio.Future[Any], BranchResult] = {}
            branches_by_id: dict[int, BranchResult] = {}
            verified_pass_count = 0
            n_total = len(branch_cfgs)
            cutoff_target = (
                max(1, int(math.ceil(n_total * self.cfg.straggler_cutoff_frac)))
                if self.cfg.straggler_cutoff_frac > 0.0
                else 0
            )
            cutoff_deadline: float | None = None
            stop_early = False

            try:
                while pending or v_futs:
                    wait_set: set[Any] = set(pending) | set(v_futs.keys())
                    timeout_s: float | None = None
                    if cutoff_deadline is not None and pending:
                        timeout_s = max(0.05, cutoff_deadline - time.perf_counter())
                    done, _ = await asyncio.wait(
                        wait_set,
                        timeout=timeout_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for item in done:
                        if item in pending:
                            pending.discard(item)
                            try:
                                br = item.result()
                            except asyncio.CancelledError:
                                continue
                            except Exception as exc:
                                bcfg = task_to_bcfg[item]
                                br = BranchResult(
                                    branch_id=bcfg.branch_id,
                                    persona_name=bcfg.persona_name,
                                    temperature=bcfg.temperature,
                                    seed=bcfg.seed,
                                    status="error",
                                    prune_reason=str(exc)[:200],
                                    reasoning="",
                                    content="",
                                    completion_tokens=0,
                                    prompt_tokens=0,
                                    wall_s=max(1e-6, time.perf_counter() - t_r1),
                                    finish_reason="error",
                                )
                            branches_by_id[br.branch_id] = br
                            if (
                                active_verifier is not None
                                and v_pool is not None
                                and br.status == "completed"
                                and br.content.strip()
                                and not stop_early
                            ):
                                vf = loop.run_in_executor(v_pool, active_verifier, br.content)
                                v_futs[vf] = br
                        elif item in v_futs:
                            br = v_futs.pop(item)
                            try:
                                br.verification = _coerce_verify(item.result())
                            except Exception as exc:
                                br.verification = VerifyOutcome(False, 0.0, f"verify_error:{exc}")
                            if br.verification.passed:
                                verified_pass_count += 1
                                if (
                                    self.cfg.early_exit_verified_k > 0
                                    and verified_pass_count >= self.cfg.early_exit_verified_k
                                ):
                                    stop_early = True

                    if (
                        cutoff_target > 0
                        and cutoff_deadline is None
                        and len(branches_by_id) >= cutoff_target
                        and pending
                    ):
                        cutoff_deadline = time.perf_counter() + max(0.0, self.cfg.straggler_grace_s)

                    if cutoff_deadline is not None and time.perf_counter() >= cutoff_deadline and pending:
                        stop_early = True

                    if stop_early and pending:
                        for pt in list(pending):
                            pt.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                        for pt in pending:
                            bcfg = task_to_bcfg[pt]
                            if bcfg.branch_id not in branches_by_id:
                                branches_by_id[bcfg.branch_id] = BranchResult(
                                    branch_id=bcfg.branch_id,
                                    persona_name=bcfg.persona_name,
                                    temperature=bcfg.temperature,
                                    seed=bcfg.seed,
                                    status="pruned",
                                    prune_reason=(
                                        "early_exit_verified"
                                        if verified_pass_count >= max(1, self.cfg.early_exit_verified_k)
                                        and self.cfg.early_exit_verified_k > 0
                                        else "straggler_cutoff"
                                    ),
                                    reasoning="",
                                    content="",
                                    completion_tokens=0,
                                    prompt_tokens=0,
                                    wall_s=max(1e-6, time.perf_counter() - t_r1),
                                    finish_reason="cancelled",
                                )
                        pending.clear()
            finally:
                if v_pool is not None:
                    v_pool.shutdown(wait=False)

            branches = [branches_by_id[bcfg.branch_id] for bcfg in branch_cfgs if bcfg.branch_id in branches_by_id]
            round1_wall_s = max(1e-6, time.perf_counter() - t_r1)
            round1_tokens = sum(b.completion_tokens for b in branches)

        top_k_branches, cluster_summary, cluster_sizes = cluster_and_select_top_k(
            list(branches),
            domain=self.cfg.domain,
            top_k=self.cfg.top_k,
        )

        # Round 2: Chief Synthesizer collapse
        synth_called = False
        synth_wall_s = 0.0
        synth_tokens = 0
        synth_passed: bool | None = None
        final_solution = ""
        final_reasoning = ""
        final_verification: VerifyOutcome | None = None
        selected_source = "top_cluster_fallback"

        if top_k_branches and self.cfg.always_synthesize:
            synth_called = True
            synth_msgs = build_synthesizer_messages(
                system_prompt, user_prompt, top_k_branches, cluster_sizes
            )
            t_s = time.perf_counter()
            try:
                if self.slot_pool is not None:
                    async with self.slot_pool.acquire("think-synth", allow_auto_overflow=True) as sid:
                        synth_resp = await self.client.chat_complete(
                            synth_msgs,
                            model=self.cfg.model or self.client.default_model,
                            temperature=self.cfg.synth_temperature,
                            max_tokens=self.cfg.synth_max_tokens,
                            id_slot=sid if sid >= 0 else None,
                            cache_prompt=True,
                            reasoning_effort=self.cfg.reasoning_effort,
                            timeout=self.cfg.synth_timeout_s,
                        )
                else:
                    synth_resp = await self.client.chat_complete(
                        synth_msgs,
                        model=self.cfg.model or self.client.default_model,
                        temperature=self.cfg.synth_temperature,
                        max_tokens=self.cfg.synth_max_tokens,
                        cache_prompt=True,
                        reasoning_effort=self.cfg.reasoning_effort,
                        timeout=self.cfg.synth_timeout_s,
                    )
                synth_wall_s = max(1e-6, time.perf_counter() - t_s)
                synth_tokens = synth_resp.completion_tokens
                final_solution = strip_think_tags(synth_resp.content)
                final_reasoning = synth_resp.reasoning
                selected_source = "synthesizer"
                if active_verifier is not None and final_solution:
                    final_verification = _coerce_verify(
                        await asyncio.to_thread(active_verifier, synth_resp.content)
                    )
                    synth_passed = final_verification.passed
            except Exception:
                synth_wall_s = max(1e-6, time.perf_counter() - t_s)
                synth_passed = False

        # Automatic fallback to a verified Round-1 winner if synthesizer failed/regressed
        verified_winners = [
            b for b in top_k_branches if b.verification is not None and b.verification.passed
        ]
        if (not final_solution or synth_passed is False) and verified_winners:
            best = verified_winners[0]
            final_solution = strip_think_tags(best.content)
            final_reasoning = best.reasoning
            final_verification = best.verification
            selected_source = "verified_branch_fallback"
        elif not final_solution and top_k_branches:
            best = top_k_branches[0]
            final_solution = strip_think_tags(best.content)
            final_reasoning = best.reasoning
            final_verification = best.verification
            selected_source = "top_cluster_fallback"

        n_completed = sum(1 for b in branches if b.status == "completed")
        n_pruned = sum(1 for b in branches if b.status == "pruned")
        n_errors = sum(1 for b in branches if b.status == "error")
        prune_reasons: dict[str, int] = {}
        for b in branches:
            if b.status == "pruned" and b.prune_reason:
                prune_reasons[b.prune_reason] = prune_reasons.get(b.prune_reason, 0) + 1

        total_wall_s = max(1e-6, time.perf_counter() - t_start)
        total_tokens = round1_tokens + synth_tokens

        return CollapseResult(
            domain=self.cfg.domain,
            n_branches=len(branches),
            n_completed=n_completed,
            n_pruned=n_pruned,
            n_errors=n_errors,
            branch_survival_rate=round(n_completed / max(1, len(branches)), 4),
            prune_reasons=prune_reasons,
            round1_tokens=round1_tokens,
            synth_tokens=synth_tokens,
            total_completion_tokens=total_tokens,
            round1_wall_s=round(round1_wall_s, 3),
            synth_wall_s=round(synth_wall_s, 3),
            total_wall_s=round(total_wall_s, 3),
            round1_aggregate_tok_s=round(round1_tokens / round1_wall_s, 1),
            aggregate_tok_s=round(total_tokens / total_wall_s, 1),
            synthesizer_called=synth_called,
            synthesizer_passed=synth_passed,
            selected_source=selected_source,
            top_k_branch_ids=[b.branch_id for b in top_k_branches],
            cluster_summary=cluster_summary,
            final_solution=final_solution,
            final_reasoning=final_reasoning,
            final_verification=final_verification,
            branches=[b.to_summary() for b in branches],
        )
