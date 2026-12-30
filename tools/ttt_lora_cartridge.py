#!/usr/bin/env python3
"""ESE KL-Anchored Surprisal-Weighted 512 KB Native GGUF TTT-LoRA Cartridge Builder.

Consolidates arbitrary source files / technical docs into a compact (~480-680 KB F16)
native ESE/llama.cpp LoRA GGUF adapter targeting the upper shared-expert MLP projections
(`blk.32..39.ffn_{up,down}_shexp.weight`, optionally `ssm_out`/`attn_output`).

Key properties:
  - Zero C++ engine changes: loads directly via `llama-server --lora <file.gguf>` or
    hot-swaps live via `POST /lora-adapters`.
  - Surprisal-weighted TTT: allocates low-rank capacity to novel identifiers, flags,
    constants, and domain structure rather than common syntax boilerplate.
  - Exact full-vocab KL-to-base replay anchoring on diverse general snippets prevents
    catastrophic forgetting / unrelated-query drift (`S=wrong` stays ~equal to `S=0`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Generic, strictly domain-neutral anchor snippets (code + prose + math + CLI) used to
# compute exact KL(p_base || p_lora) so the TTT-LoRA stays in the nullspace of general inputs.
DEFAULT_ANCHOR_SNIPPETS: tuple[str, ...] = (
    (
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ),
    (
        "In computer architecture, memory bandwidth often limits throughput before peak\n"
        "floating-point compute is saturated. Caching frequently accessed blocks closer to\n"
        "the execution units reduces latency and improves effective utilization across cores.\n"
    ),
    (
        "struct RingBuffer {\n"
        "    std::vector<uint8_t> buf;\n"
        "    size_t head = 0, tail = 0;\n"
        "    bool empty() const { return head == tail; }\n"
        "    void push(uint8_t v) { buf[head] = v; head = (head + 1) % buf.size(); }\n"
        "};\n"
    ),
    (
        "SELECT department, COUNT(*) AS headcount, AVG(salary) AS mean_salary\n"
        "FROM employees\n"
        "WHERE active = TRUE\n"
        "GROUP BY department\n"
        "HAVING COUNT(*) >= 5\n"
        "ORDER BY mean_salary DESC;\n"
    ),
    (
        "A linear transformation T: R^n -> R^m satisfies T(au + bv) = aT(u) + bT(v) for all\n"
        "vectors u, v and scalars a, b. Its singular value decomposition A = U Sigma V^T\n"
        "reveals both the rank and optimal low-rank Frobenius approximation of the matrix.\n"
    ),
    (
        "async function fetchWithRetry(url, attempts = 3) {\n"
        "  for (let i = 0; i < attempts; i++) {\n"
        "    const res = await fetch(url);\n"
        "    if (res.ok) return await res.json();\n"
        "  }\n"
        "  throw new Error('Request failed after retries');\n"
        "}\n"
    ),
    (
        "HTTP/1.1 defines idempotent methods such as GET, PUT, and DELETE alongside POST.\n"
        "Proper cache headers (ETag, Cache-Control) allow proxies and clients to revalidate\n"
        "unchanged resources with 304 Not Modified responses instead of resending payloads.\n"
    ),
    (
        "fn merge_sorted(a: &[i32], b: &[i32]) -> Vec<i32> {\n"
        "    let mut out = Vec::with_capacity(a.len() + b.len());\n"
        "    let (mut i, mut j) = (0, 0);\n"
        "    while i < a.len() && j < b.len() {\n"
        "        if a[i] <= b[j] { out.push(a[i]); i += 1; } else { out.push(b[j]); j += 1; }\n"
        "    }\n"
        "    out.extend_from_slice(&a[i..]);\n"
        "    out.extend_from_slice(&b[j..]);\n"
        "    out\n"
        "}\n"
    ),
)


class NativeGGUFLoRALinear(nn.Module):
    """Wraps a frozen linear (nn.Linear or quantized GGUF linear) with native-exportable FP32 LoRA.

    Computes `y = base(x) + (alpha / rank) * F.linear(F.linear(x, lora_a), lora_b)` matching
    ESE/llama.cpp `llm_build_lora_mm` identically (`lora_a: [rank, in]`, `lora_b: [out, rank]`).
    """

    def __init__(
        self,
        base: nn.Module,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        gguf_weight_name: str,
    ) -> None:
        super().__init__()
        self.base = base
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.gguf_weight_name = str(gguf_weight_name)
        self.enabled = True

        self.lora_a = nn.Parameter(torch.empty(self.rank, self.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, self.rank, dtype=torch.float32))
        self.reset_lora()

    def reset_lora(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            self.lora_b.zero_()

    def quantize_fp16_inplace(self) -> None:
        """Snap LoRA weights to exact F16 values matching the exported GGUF file."""
        with torch.no_grad():
            self.lora_a.copy_(self.lora_a.to(torch.float16).to(torch.float32))
            self.lora_b.copy_(self.lora_b.to(torch.float16).to(torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        x_f = x.to(dtype=self.lora_a.dtype)
        delta = F.linear(F.linear(x_f, self.lora_a), self.lora_b) * self.scale
        return y + delta.to(dtype=y.dtype)


def _infer_linear_dims(mod: nn.Module) -> tuple[int, int]:
    if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
        return int(mod.in_features), int(mod.out_features)
    if hasattr(mod, "weight") and mod.weight is not None and mod.weight.ndim == 2:
        return int(mod.weight.shape[1]), int(mod.weight.shape[0])
    raise ValueError(f"Cannot infer (in_features, out_features) for {type(mod).__name__}")


@dataclass
class AttachedNativeLoRASet:
    wrappers: list[tuple[nn.Module, str, NativeGGUFLoRALinear]] = field(default_factory=list)
    rank: int = 6
    alpha: float = 6.0
    arch: str = "qwen4exp"

    def parameters(self) -> list[nn.Parameter]:
        out: list[nn.Parameter] = []
        for _, _, w in self.wrappers:
            out.append(w.lora_a)
            out.append(w.lora_b)
        return out

    def set_enabled(self, flag: bool) -> None:
        for _, _, w in self.wrappers:
            w.enabled = flag

    def reset(self) -> None:
        for _, _, w in self.wrappers:
            w.reset_lora()

    def quantize_fp16(self) -> None:
        for _, _, w in self.wrappers:
            w.quantize_fp16_inplace()

    def state_dict_fp16(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {
            w.gguf_weight_name: (
                w.lora_a.detach().to(device="cpu", dtype=torch.float16).clone(),
                w.lora_b.detach().to(device="cpu", dtype=torch.float16).clone(),
            )
            for _, _, w in self.wrappers
        }

    def load_state_dict_fp16(self, sd: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
        with torch.no_grad():
            for _, _, w in self.wrappers:
                a_cpu, b_cpu = sd[w.gguf_weight_name]
                w.lora_a.copy_(a_cpu.to(device=w.lora_a.device, dtype=torch.float32))
                w.lora_b.copy_(b_cpu.to(device=w.lora_b.device, dtype=torch.float32))

    def detach(self) -> None:
        for parent, attr, w in self.wrappers:
            setattr(parent, attr, w.base)
        self.wrappers.clear()

    def payload_bytes_f16(self) -> int:
        total = 0
        for _, _, w in self.wrappers:
            total += (w.lora_a.numel() + w.lora_b.numel()) * 2
        return total

    def export_gguf(self, out_path: str | Path, *, name: str = "ese_ttt_cartridge") -> Path:
        import gguf

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = gguf.GGUFWriter(str(out), arch=self.arch)
        writer.add_type(gguf.GGUFType.ADAPTER)
        writer.add_string("adapter.type", "lora")
        writer.add_string("general.name", str(name))
        writer.add_float32("adapter.lora.alpha", float(self.alpha))

        for _, _, w in self.wrappers:
            # GGUF reverses numpy axis order:
            #   lora_a numpy [rank, in]  -> ggml ne=[in, rank]
            #   lora_b numpy [out, rank] -> ggml ne=[rank, out]
            a_np = w.lora_a.detach().to(device="cpu", dtype=torch.float16).numpy().astype(np.float16, copy=False)
            b_np = w.lora_b.detach().to(device="cpu", dtype=torch.float16).numpy().astype(np.float16, copy=False)
            writer.add_tensor(f"{w.gguf_weight_name}.lora_a", a_np, raw_dtype=gguf.GGMLQuantizationType.F16)
            writer.add_tensor(f"{w.gguf_weight_name}.lora_b", b_np, raw_dtype=gguf.GGMLQuantizationType.F16)

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return out


def attach_qwen4exp_native_lora(
    layers: Sequence[nn.Module],
    *,
    start_layer: int = 32,
    end_layer: int | None = None,
    rank: int = 6,
    alpha: float | None = None,
    targets: Sequence[str] = ("shexp_up", "shexp_down"),
    layer_devices: dict[int, torch.device] | None = None,
) -> AttachedNativeLoRASet:
    """Attach native-GGUF-exportable LoRA wrappers to upper Qwen4Exp layers."""
    if end_layer is None:
        end_layer = len(layers)
    if alpha is None:
        alpha = float(rank)

    target_set = set(targets)
    attached = AttachedNativeLoRASet(rank=int(rank), alpha=float(alpha), arch="qwen4exp")

    for il in range(start_layer, end_layer):
        layer = layers[il]
        dev = layer_devices[il] if layer_devices and il in layer_devices else next(layer.parameters()).device

        def _wrap(parent: nn.Module, attr: str, gguf_name: str) -> None:
            orig = getattr(parent, attr, None)
            if orig is None:
                return
            if isinstance(orig, NativeGGUFLoRALinear):
                orig = orig.base
            in_f, out_f = _infer_linear_dims(orig)
            w = NativeGGUFLoRALinear(orig, in_f, out_f, rank=rank, alpha=alpha, gguf_weight_name=gguf_name)
            w.lora_a.data = w.lora_a.data.to(device=dev)
            w.lora_b.data = w.lora_b.data.to(device=dev)
            setattr(parent, attr, w)
            attached.wrappers.append((parent, attr, w))

        mlp = getattr(layer, "mlp", None)
        shexp = getattr(mlp, "shared_expert", None) if mlp is not None else None
        if shexp is not None:
            if "shexp_up" in target_set:
                _wrap(shexp, "up_proj", f"blk.{il}.ffn_up_shexp.weight")
            if "shexp_down" in target_set:
                _wrap(shexp, "down_proj", f"blk.{il}.ffn_down_shexp.weight")
            if "shexp_gate" in target_set:
                _wrap(shexp, "gate_proj", f"blk.{il}.ffn_gate_shexp.weight")

        if "out_proj" in target_set:
            lin_attn = getattr(layer, "linear_attn", None)
            self_attn = getattr(layer, "self_attn", None)
            if lin_attn is not None and hasattr(lin_attn, "out_proj"):
                _wrap(lin_attn, "out_proj", f"blk.{il}.ssm_out.weight")
            elif self_attn is not None and hasattr(self_attn, "o_proj"):
                _wrap(self_attn, "o_proj", f"blk.{il}.attn_output.weight")

    if not attached.wrappers:
        raise RuntimeError(f"No matching Qwen4Exp modules found in layers [{start_layer}, {end_layer}) for targets={targets}")
    return attached


@dataclass
class AnchorCacheEntry:
    input_ids: torch.Tensor        # [1, T] CPU
    h32_cpu: torch.Tensor          # [1, T, ...] CPU BF16
    base_normed_cpu: torch.Tensor  # [1, T, H] CPU BF16
    base_probs_cpu: torch.Tensor   # [T, V] CPU FP16 (exact base softmax probs)


def build_anchor_cache(
    tokenizer: Any,
    get_h32_fn: Any,
    run_upper_fn: Any,
    lm_head: nn.Module,
    head_dev: torch.device,
    *,
    snippets: Sequence[str] = DEFAULT_ANCHOR_SNIPPETS,
    max_tokens: int = 64,
) -> list[AnchorCacheEntry]:
    """Precompute frozen-base upper hidden states and exact base distributions for KL anchoring."""
    entries: list[AnchorCacheEntry] = []
    with torch.no_grad():
        for text in snippets:
            toks = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
            if len(toks) < 12:
                continue
            ids = torch.tensor([toks], dtype=torch.long)
            h32 = get_h32_fn(ids)
            normed = run_upper_fn(ids, h32, train_mode=False)
            with torch.cuda.device(head_dev):
                logits = lm_head(normed[0].to(head_dev)).float()
                probs = F.softmax(logits, dim=-1).to(device="cpu", dtype=torch.float16)
            entries.append(
                AnchorCacheEntry(
                    input_ids=ids,
                    h32_cpu=h32,
                    base_normed_cpu=normed.detach().to(device="cpu", dtype=torch.bfloat16),
                    base_probs_cpu=probs,
                )
            )
    return entries


def fit_kl_anchored_ttt_lora(
    lora_set: AttachedNativeLoRASet,
    doc_chunks: Sequence[tuple[torch.Tensor, torch.Tensor]],
    run_upper_fn: Any,
    lm_head: nn.Module,
    head_dev: torch.device,
    anchors: Sequence[AnchorCacheEntry],
    *,
    steps: int = 16,
    lr: float = 2.0e-3,
    kl_weight: float = 3.0,
    h_weight: float = 0.25,
    weight_decay: float = 0.02,
    surprisal_weighting: bool = True,
    anchors_per_step: int = 2,
    max_grad_norm: float = 1.0,
) -> dict[str, Any]:
    """Fit a native GGUF TTT-LoRA on doc_chunks with exact KL-to-base anchor regularization."""
    from ese_train.loss import vocab_tiled_token_logprobs

    t0 = time.perf_counter()
    lora_set.reset()
    lora_set.set_enabled(False)

    # Precompute base per-token NLL for surprisal weighting (Titans-style surprise focus).
    doc_weights: list[torch.Tensor] = []
    base_nlls: list[float] = []
    with torch.no_grad():
        for d_ids, h32_d in doc_chunks:
            l_d = int(d_ids.shape[1])
            normed = run_upper_fn(d_ids, h32_d, train_mode=False)
            h_v = normed[0, : l_d - 1, :].to(device=head_dev)
            y_v = d_ids[0, 1:l_d].to(device=head_dev)
            with torch.cuda.device(head_dev):
                lp = vocab_tiled_token_logprobs(h_v, lm_head, y_v, vocab_chunk_size=16384, fp32_lm_head=False)
                nll_tok = (-lp).float()
                base_nlls.append(float(nll_tok.mean().item()))
                if surprisal_weighting:
                    w = (nll_tok / nll_tok.mean().clamp(min=1e-4)).clamp(min=0.25, max=3.0)
                    w = w / w.mean().clamp(min=1e-4)
                else:
                    w = torch.ones_like(nll_tok)
                doc_weights.append(w.detach().cpu())

    lora_set.set_enabled(True)
    params = lora_set.parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    last_doc_loss = 0.0
    last_kl_loss = 0.0
    last_h_loss = 0.0
    n_docs = len(doc_chunks)
    n_anc = len(anchors)

    for step in range(steps):
        opt.zero_grad(set_to_none=True)

        # 1. Surprisal-weighted document NLL (cycles or accumulates across all chunks)
        doc_loss_val = 0.0
        for ci in range(n_docs):
            d_ids, h32_d = doc_chunks[ci]
            w_tok = doc_weights[ci].to(device=head_dev)
            l_d = int(d_ids.shape[1])
            normed = run_upper_fn(d_ids, h32_d, train_mode=True)
            h_v = normed[0, : l_d - 1, :].to(device=head_dev)
            y_v = d_ids[0, 1:l_d].to(device=head_dev)
            with torch.cuda.device(head_dev):
                lp = vocab_tiled_token_logprobs(h_v, lm_head, y_v, vocab_chunk_size=16384, fp32_lm_head=False)
                loss_d = (-(lp.float()) * w_tok).mean() / float(n_docs)
            loss_d.backward()
            doc_loss_val += float(loss_d.detach().item())

        # 2. Exact full-vocab KL(p_base || p_lora) + final hidden-state preservation on anchor chunks
        kl_loss_val = 0.0
        h_loss_val = 0.0
        if (kl_weight > 0.0 or h_weight > 0.0) and n_anc > 0 and anchors_per_step > 0:
            k_pick = min(anchors_per_step, n_anc)
            for j in range(k_pick):
                anc = anchors[(step * k_pick + j) % n_anc]
                normed_a = run_upper_fn(anc.input_ids, anc.h32_cpu, train_mode=True)
                h_a = normed_a[0].to(device=head_dev)
                h_base = anc.base_normed_cpu[0].to(device=head_dev, dtype=h_a.dtype)
                with torch.cuda.device(head_dev):
                    reg_loss = torch.zeros((), device=head_dev, dtype=torch.float32)
                    if h_weight > 0.0:
                        lh = F.mse_loss(h_a.float(), h_base.float())
                        reg_loss = reg_loss + (h_weight / float(k_pick)) * lh
                        h_loss_val += float(lh.detach().item()) / float(k_pick)
                    if kl_weight > 0.0:
                        logits_a = lm_head(h_a).float()
                        log_q = F.log_softmax(logits_a, dim=-1)
                        p_base = anc.base_probs_cpu.to(device=head_dev, dtype=torch.float32)
                        # Forward KL: sum p_base * (log p_base - log q)
                        lkl = (p_base * (torch.log(p_base.clamp(min=1e-12)) - log_q)).sum(dim=-1).mean()
                        reg_loss = reg_loss + (kl_weight / float(k_pick)) * lkl
                        kl_loss_val += float(lkl.detach().item()) / float(k_pick)
                reg_loss.backward()

        torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        opt.step()
        last_doc_loss = doc_loss_val
        last_kl_loss = kl_loss_val
        last_h_loss = h_loss_val

    lora_set.quantize_fp16()
    elapsed_s = time.perf_counter() - t0
    return {
        "steps": steps,
        "base_doc_nll": round(sum(base_nlls) / max(1, len(base_nlls)), 4),
        "final_doc_loss": round(last_doc_loss, 4),
        "final_kl_anchor": round(last_kl_loss, 5),
        "final_h_anchor": round(last_h_loss, 5),
        "payload_bytes_f16": lora_set.payload_bytes_f16(),
        "elapsed_s": round(elapsed_s, 2),
    }


def _collect_text_files(paths: Sequence[str], max_chars: int = 24000) -> str:
    skip = {".git", "__pycache__", ".venv", "node_modules", "build", "dist", "target"}
    parts: list[str] = []
    total = 0
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Input path not found: {p}")
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file() and not any(k in f.parts for k in skip))
        for fp in files:
            if total >= max_chars:
                break
            try:
                raw_b = fp.read_bytes()
                if b"\x00" in raw_b[:4096]:
                    continue
                txt = raw_b.decode("utf-8", errors="replace").strip()
            except OSError:
                continue
            if not txt:
                continue
            block = f"### FILE: {fp.name}\n{txt}\n"
            rem = max_chars - total
            parts.append(block[:rem])
            total += min(len(block), rem)
    return "\n".join(parts)


def run_cli_ingest(args: argparse.Namespace) -> int:
    trainer_root = os.environ.get("ESE_MOE_TRAINER_DIR", "")
    if trainer_root and trainer_root not in sys.path:
        sys.path.insert(0, trainer_root)

    from ese_train.model_adapter import detect_model_adapter, load_gguf_packed_on_cpu

    model_path = Path(args.model).resolve()
    text = _collect_text_files(args.paths, max_chars=int(args.max_chars))
    if not text.strip():
        print("Error: no readable UTF-8 text found in input paths.", file=sys.stderr)
        return 1

    dtype = torch.bfloat16
    model, tokenizer = load_gguf_packed_on_cpu(str(model_path), lora_r=0, dtype=dtype)
    adapter = detect_model_adapter(model)
    layers = adapter.get_decoder_layers()
    n_layers = len(layers)
    start_layer = max(0, min(n_layers - 1, int(args.start_layer)))

    # Place layers across available CUDA GPUs (proportional to free VRAM)
    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("CUDA GPU required for TTT-LoRA cartridge training")
    devs = [torch.device(f"cuda:{i}") for i in range(n_gpus)]
    # Put upper layers + lm_head on the largest-VRAM GPU for zero cross-GPU backward hops
    vrams = [torch.cuda.get_device_properties(i).total_memory for i in range(n_gpus)]
    head_idx = int(max(range(n_gpus), key=lambda i: vrams[i]))
    head_dev = devs[head_idx]
    other_devs = [devs[i] for i in range(n_gpus) if i != head_idx]

    placement: dict[int, tuple[torch.device, torch.dtype]] = {}
    for il in range(n_layers):
        if il >= start_layer or not other_devs:
            d = head_dev
        else:
            d = other_devs[(il * len(other_devs)) // max(1, start_layer)]
        dt = torch.bfloat16 if torch.cuda.get_device_capability(d)[0] >= 8 else torch.float16
        placement[il] = (d, dt)
        adapter.move_layer_to_device(layers[il], d, dt)
    head_dt = torch.bfloat16 if torch.cuda.get_device_capability(head_dev)[0] >= 8 else torch.float16
    for m in adapter.get_head_modules():
        adapter.move_layer_to_device(m, head_dev, head_dt)
    first_dev, first_dt = placement[0]
    emb_tbl = adapter.get_embed_table_module()
    for m in adapter.get_embed_modules():
        if m is not emb_tbl:
            m.to(device=first_dev)
    lm_head = adapter.get_lm_head()
    layer_devices = {il: placement[il][0] for il in range(start_layer, n_layers)}

    def _move_tree(obj: Any, dev: torch.device, dt: torch.dtype) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.to(device=dev, dtype=dt if obj.is_floating_point() else obj.dtype)
        if isinstance(obj, dict):
            return {k: _move_tree(v, dev, dt) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_move_tree(v, dev, dt) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_move_tree(v, dev, dt) for v in obj)
        return obj

    @torch.no_grad()
    def _get_h32(ids: torch.Tensor) -> torch.Tensor:
        pm = adapter.prepare_microbatch({"input_ids": ids}, first_dev, first_dt)
        h = pm.hidden_states.detach()
        kw_by_dev = {(first_dev, first_dt): pm.layer_kwargs}
        del pm
        for il in range(start_layer):
            d_il, dt_il = placement[il]
            if h.device != d_il or h.dtype != dt_il:
                if dt_il == torch.float16:
                    h = h.clamp(min=-65000.0, max=65000.0)
                h = h.to(device=d_il, dtype=dt_il)
            kw_il = kw_by_dev.get((d_il, dt_il))
            if kw_il is None:
                kw_il = _move_tree(kw_by_dev[(first_dev, first_dt)], d_il, dt_il)
                kw_by_dev[(d_il, dt_il)] = kw_il
            with torch.cuda.device(d_il):
                h = adapter.forward_layer(layers[il], il, h, kw_il)
            if dt_il == torch.float16:
                h = h.clamp(min=-65000.0, max=65000.0)
        return h.detach().to(device="cpu", dtype=dtype)

    def _run_upper(ids: torch.Tensor, h32_cpu: torch.Tensor, train_mode: bool) -> torch.Tensor:
        with torch.no_grad():
            pm = adapter.prepare_microbatch({"input_ids": ids}, first_dev, first_dt)
            kw_by_dev = {(first_dev, first_dt): pm.layer_kwargs}
            del pm
        d_s, dt_s = placement[start_layer]
        cur = h32_cpu.to(device=d_s, dtype=dt_s)
        for il in range(start_layer, n_layers):
            d_il, dt_il = placement[il]
            if cur.device != d_il or cur.dtype != dt_il:
                cur = cur.to(device=d_il, dtype=dt_il)
            kw_il = kw_by_dev.get((d_il, dt_il))
            if kw_il is None:
                kw_il = _move_tree(kw_by_dev[(first_dev, first_dt)], d_il, dt_il)
                kw_by_dev[(d_il, dt_il)] = kw_il
            with torch.cuda.device(d_il):
                if train_mode:
                    cur = torch.utils.checkpoint.checkpoint(
                        lambda x, _l=layers[il], _il=il, _kw=kw_il: adapter.forward_layer(_l, _il, x, _kw),
                        cur,
                        use_reentrant=False,
                    )
                else:
                    cur = adapter.forward_layer(layers[il], il, cur, kw_il)
        if cur.device != head_dev or cur.dtype != head_dt:
            cur = cur.to(device=head_dev, dtype=head_dt)
        with torch.cuda.device(head_dev):
            return adapter.apply_final_norm(cur)

    targets = [t.strip() for t in str(args.targets).split(",") if t.strip()]
    lora_set = attach_qwen4exp_native_lora(
        layers,
        start_layer=start_layer,
        end_layer=n_layers,
        rank=int(args.rank),
        alpha=float(args.alpha if args.alpha is not None else args.rank),
        targets=targets,
        layer_devices=layer_devices,
    )

    # Chunk document tokens into <= 512-token windows
    all_toks = tokenizer.encode(text, add_special_tokens=False)
    chunk_toks = int(args.chunk_tokens)
    doc_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for s in range(0, len(all_toks), chunk_toks):
        seg = all_toks[s : s + chunk_toks]
        if len(seg) < 16:
            continue
        ids = torch.tensor([seg], dtype=torch.long)
        doc_chunks.append((ids, _get_h32(ids)))

    lora_set.set_enabled(False)
    anchors = build_anchor_cache(tokenizer, _get_h32, _run_upper, lm_head, head_dev)
    stats = fit_kl_anchored_ttt_lora(
        lora_set,
        doc_chunks,
        _run_upper,
        lm_head,
        head_dev,
        anchors,
        steps=int(args.steps),
        lr=float(args.lr),
        kl_weight=float(args.kl_weight),
        h_weight=float(args.h_weight),
        surprisal_weighting=not bool(args.no_surprisal),
    )

    out_path = lora_set.export_gguf(args.output, name=Path(args.output).stem)
    file_bytes = out_path.stat().st_size
    summary = {
        "ok": True,
        "output": str(out_path),
        "file_bytes": file_bytes,
        "file_kib": round(file_bytes / 1024.0, 2),
        "tokens_ingested": len(all_toks),
        "chunks": len(doc_chunks),
        "rank": int(args.rank),
        "targets": targets,
        "start_layer": start_layer,
        **stats,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Built KL-anchored TTT-LoRA cartridge -> {out_path} "
            f"({summary['file_kib']:.1f} KiB, {len(all_toks)} tokens, "
            f"doc_loss {stats['base_doc_nll']}->{stats['final_doc_loss']}, "
            f"KL_anchor={stats['final_kl_anchor']}, {stats['elapsed_s']}s)"
        )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ttt_lora_cartridge.py",
        description="Build a compact (~480 KB F16) KL-anchored native GGUF TTT-LoRA cartridge for ESE.",
    )
    p.add_argument("paths", nargs="+", help="Input source/doc file(s) or directories.")
    p.add_argument("-m", "--model", required=True, help="Path to frozen base GGUF model.")
    p.add_argument("-o", "--output", required=True, help="Output .lora.gguf cartridge path.")
    p.add_argument("--rank", type=int, default=6, help="LoRA rank (default: 6 -> ~482 KB F16).")
    p.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default: equal to rank).")
    p.add_argument("--start-layer", type=int, default=32, help="First upper layer to adapt (default: 32).")
    p.add_argument("--targets", default="shexp_up,shexp_down", help="Comma-separated target projections.")
    p.add_argument("--steps", type=int, default=16, help="TTT optimization steps (default: 16).")
    p.add_argument("--lr", type=float, default=2.0e-3, help="AdamW learning rate (default: 2e-3).")
    p.add_argument("--kl-weight", type=float, default=3.0, help="KL(p_base || p_lora) anchor weight (default: 3.0).")
    p.add_argument("--h-weight", type=float, default=0.25, help="Anchor hidden-state MSE weight (default: 0.25).")
    p.add_argument("--chunk-tokens", type=int, default=512, help="Max tokens per ingestion chunk (default: 512).")
    p.add_argument("--max-chars", type=int, default=24000, help="Max total characters to ingest (default: 24000).")
    p.add_argument("--no-surprisal", action="store_true", help="Disable surprisal token weighting.")
    p.add_argument("--json", action="store_true", help="Print JSON summary.")
    return p


if __name__ == "__main__":
    raise SystemExit(run_cli_ingest(build_arg_parser().parse_args()))
