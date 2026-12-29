import { useState } from "react";
import { Check, Copy, FileText, RefreshCw, RotateCcw, Save, SlidersHorizontal, Sparkles, X } from "lucide-react";
import {
  buildLaunchProfileTxt,
  buildModelFlagsArgv,
  DEFAULT_MODEL_LAUNCH_CONFIG,
  formatFlagsArgv,
  LAUNCH_PRESETS,
  type ExpertStorageBackend,
  type FlashAttnMode,
  type MemoryPolicy,
  type ModelLaunchConfig,
  type PleCartridgeRouter,
  type PleMode,
  type ReasoningFormat,
  type SpeculativeMode,
  type SplitMode,
} from "../launch-config";
import type { ExpertVramCacheMode, FlashKvStreamMode, JinjaTemplateMode, KvCacheType } from "../flash-kv";
import { formatDisplayPath } from "../platform-ui";
import type { ModelProfile } from "../types";

type FlagTab = "core" | "kv" | "moe" | "advanced" | "raw";

interface ModelConfigDrawerProps {
  model: ModelProfile;
  config: ModelLaunchConfig;
  customFlagsEnabled: boolean;
  customFlagsText: string;
  flagsFilePath?: string;
  eseBinary?: string;
  native: boolean;
  saving: boolean;
  onChangeConfig: (next: ModelLaunchConfig) => void;
  onChangeCustomEnabled: (enabled: boolean) => void;
  onChangeCustomText: (text: string) => void;
  onSaveProfile: () => void;
  onReloadFlagsFile: () => void;
  onClose: () => void;
}

export function ModelConfigDrawer({
  model,
  config,
  customFlagsEnabled,
  customFlagsText,
  flagsFilePath,
  eseBinary,
  native,
  saving,
  onChangeConfig,
  onChangeCustomEnabled,
  onChangeCustomText,
  onSaveProfile,
  onReloadFlagsFile,
  onClose,
}: ModelConfigDrawerProps) {
  const [tab, setTab] = useState<FlagTab>("core");
  const [copied, setCopied] = useState(false);

  const patch = (partial: Partial<ModelLaunchConfig>) => {
    onChangeConfig({ ...config, ...partial });
  };

  const synthesizedLine = formatFlagsArgv(buildModelFlagsArgv(config));
  const effectiveFlagsPreview = customFlagsEnabled
    ? (customFlagsText.trim() || synthesizedLine)
    : synthesizedLine;
  const displayEseBinary = eseBinary ? formatDisplayPath(eseBinary) : "ese";
  const displayModelPath = formatDisplayPath(model.path);
  const fullCli = `${displayEseBinary} serve "${displayModelPath}" ${effectiveFlagsPreview.replace(/^#.*$/gm, "").replace(/\s+/g, " ").trim()}`;

  const copyCli = () => {
    void navigator.clipboard?.writeText(fullCli).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }).catch(() => undefined);
  };

  const syncGuiToRaw = () => {
    onChangeCustomText(buildLaunchProfileTxt(model.name, config));
    onChangeCustomEnabled(true);
  };

  const applyPreset = (presetPatch: Partial<ModelLaunchConfig>) => {
    const next: ModelLaunchConfig = { ...DEFAULT_MODEL_LAUNCH_CONFIG, ...presetPatch };
    onChangeConfig(next);
    if (customFlagsEnabled) {
      onChangeCustomText(buildLaunchProfileTxt(model.name, next));
    }
  };

  const parseOptInt = (raw: string): number | null => {
    if (raw.trim() === "") return null;
    const n = Number(raw);
    return Number.isFinite(n) ? Math.round(n) : null;
  };

  return (
    <section className="panel model-config-drawer" aria-label="Model launch flags configurator">
      <div className="config-drawer-header">
        <div>
          <h2><SlidersHorizontal size={14} /> Engine &amp; Launch Flags · {model.name}</h2>
          <p>
            Configure every ESE and llama-server flag via controls or edit the raw <code>.launch.txt</code> profile directly.
            {model.trainedContext ? ` GGUF max trained context: ${model.trainedContext.toLocaleString()}.` : ""}
          </p>
        </div>
        <div className="config-drawer-actions">
          <button type="button" onClick={copyCli} title="Copy full ese serve CLI command">
            {copied ? <Check size={13} /> : <Copy size={13} />}
            {copied ? "Copied" : "Copy CLI"}
          </button>
          <button type="button" onClick={() => applyPreset({})} title="Reset all flags to ESE Auto defaults">
            <RotateCcw size={13} /> Reset
          </button>
          <button type="button" className="primary" onClick={onSaveProfile} disabled={!native || saving}>
            <Save size={13} /> {saving ? "Saving…" : "Save profile & .txt"}
          </button>
          <button type="button" className="icon-button" onClick={onClose} aria-label="Close flags configurator">
            <X size={14} />
          </button>
        </div>
      </div>

      <div className="config-presets-row">
        <span className="presets-label"><Sparkles size={12} /> Presets:</span>
        {LAUNCH_PRESETS.map((preset) => (
          <button
            key={preset.id}
            type="button"
            className="preset-pill"
            onClick={() => applyPreset(preset.patch)}
            title={preset.description}
          >
            {preset.label}
          </button>
        ))}
      </div>

      <div className="config-tabs" role="tablist">
        <button type="button" role="tab" aria-selected={tab === "core"} className={tab === "core" ? "active" : ""} onClick={() => setTab("core")}>Core &amp; GPU</button>
        <button type="button" role="tab" aria-selected={tab === "kv"} className={tab === "kv" ? "active" : ""} onClick={() => setTab("kv")}>KV &amp; FlashKV</button>
        <button type="button" role="tab" aria-selected={tab === "moe"} className={tab === "moe" ? "active" : ""} onClick={() => setTab("moe")}>MoE &amp; Streaming</button>
        <button type="button" role="tab" aria-selected={tab === "advanced"} className={tab === "advanced" ? "active" : ""} onClick={() => setTab("advanced")}>Qwen4 / PLE / LoRA / Spec</button>
        <button type="button" role="tab" aria-selected={tab === "raw"} className={tab === "raw" ? "active" : ""} onClick={() => setTab("raw")}>
          <FileText size={12} /> Raw Flags (.txt){customFlagsEnabled ? " · Active" : ""}
        </button>
      </div>

      {customFlagsEnabled && tab !== "raw" && (
        <div className="raw-override-banner">
          <span><strong>Raw .txt flag override is active.</strong> Launches use your edited text box verbatim until you switch back to GUI controls or click "Sync GUI → .txt".</span>
          <div>
            <button type="button" onClick={syncGuiToRaw}>Sync GUI → .txt</button>
            <button type="button" onClick={() => onChangeCustomEnabled(false)}>Use GUI controls</button>
          </div>
        </div>
      )}

      {tab === "core" && (
        <div className="config-grid-3">
          <label className="field">
            <span>Memory policy (--policy)</span>
            <select value={config.policy} onChange={(e) => patch({ policy: e.target.value as MemoryPolicy })}>
              <option value="auto">auto (Recommended planner)</option>
              <option value="resident">resident (GPU offload / manual layers)</option>
              <option value="hybrid">hybrid (dense GPU, experts CPU)</option>
              <option value="cache">cache (bounded RAM + adaptive VRAM)</option>
              <option value="stream">stream (deferred NVMe / over-RAM)</option>
            </select>
          </label>
          <label className="field">
            <span>Context length (-c, total tokens)</span>
            <input
              type="number"
              min="256"
              step="1024"
              value={config.context ?? ""}
              onChange={(e) => patch({ context: parseOptInt(e.target.value) })}
              placeholder={model.trainedContext ? `Auto (GGUF max ${model.trainedContext})` : "Auto (65536)"}
            />
          </label>
          <label className="field">
            <span>Concurrent slots (--slots / -np)</span>
            <input
              type="number"
              min="1"
              max="64"
              value={config.slots}
              onChange={(e) => patch({ slots: Math.max(1, Number(e.target.value) || 1) })}
            />
          </label>

          <label className="field">
            <span>GPU layers (--gpu-layers / -ngl)</span>
            <input
              type="number"
              min="0"
              max="999"
              value={config.gpuLayers ?? ""}
              onChange={(e) => patch({ gpuLayers: parseOptInt(e.target.value) })}
              placeholder="Auto (e.g. 99 for all)"
            />
          </label>
          <label className="field">
            <span>GPU-resident MoE tail (--gpu-resident-moe)</span>
            <input
              type="number"
              min="0"
              max="999"
              value={config.gpuResidentMoe ?? ""}
              onChange={(e) => patch({ gpuResidentMoe: parseOptInt(e.target.value) })}
              placeholder="Auto"
            />
          </label>
          <label className="field">
            <span>Tensor split (--tensor-split)</span>
            <input
              value={config.tensorSplit}
              onChange={(e) => patch({ tensorSplit: e.target.value })}
              placeholder="Auto (e.g. 30,30,40)"
            />
          </label>

          <label className="field">
            <span>Batch size (--batch-size / -b)</span>
            <input
              type="number"
              min="32"
              step="128"
              value={config.batchSize ?? ""}
              onChange={(e) => patch({ batchSize: parseOptInt(e.target.value) })}
              placeholder="Auto (e.g. 512)"
            />
          </label>
          <label className="field">
            <span>Micro-batch (--ubatch-size / -ub)</span>
            <input
              type="number"
              min="32"
              step="128"
              value={config.ubatchSize ?? ""}
              onChange={(e) => patch({ ubatchSize: parseOptInt(e.target.value) })}
              placeholder="Auto (e.g. 512)"
            />
          </label>
          <label className="field">
            <span>CPU threads (--threads / -t)</span>
            <input
              type="number"
              min="1"
              max="512"
              value={config.threads ?? ""}
              onChange={(e) => patch({ threads: parseOptInt(e.target.value) })}
              placeholder="Auto (e.g. 8)"
            />
          </label>

          <label className="field">
            <span>Batch threads (--batch-threads / -tb)</span>
            <input
              type="number"
              min="1"
              max="512"
              value={config.batchThreads ?? ""}
              onChange={(e) => patch({ batchThreads: parseOptInt(e.target.value) })}
              placeholder="Auto"
            />
          </label>
          <label className="field">
            <span>Reserve VRAM (--reserve-vram)</span>
            <input
              value={config.reserveVram}
              onChange={(e) => patch({ reserveVram: e.target.value })}
              placeholder="1GiB (e.g. 512MiB, 2GiB)"
            />
          </label>
          <label className="field">
            <span>Devices (--device, native)</span>
            <input
              value={config.device}
              onChange={(e) => patch({ device: e.target.value })}
              placeholder="All (e.g. CUDA0,CUDA2 or none)"
            />
          </label>

          <label className="field">
            <span>Split mode (--split-mode, native)</span>
            <select value={config.splitMode} onChange={(e) => patch({ splitMode: e.target.value as SplitMode })}>
              <option value="auto">auto (layer)</option>
              <option value="layer">layer</option>
              <option value="none">none (single GPU)</option>
              <option value="graph">graph</option>
              <option value="attn">attn</option>
            </select>
          </label>
          <label className="field">
            <span>Main GPU (--main-gpu)</span>
            <input
              type="number"
              min="0"
              max="64"
              value={config.mainGpu ?? ""}
              onChange={(e) => patch({ mainGpu: parseOptInt(e.target.value) })}
              placeholder="0"
            />
          </label>
          <label className="field">
            <span>Host : Port (--host / --port)</span>
            <div className="host-port-pair">
              <input value={config.host} onChange={(e) => patch({ host: e.target.value })} placeholder="127.0.0.1" />
              <input type="number" min="1" max="65535" value={config.port} onChange={(e) => patch({ port: Math.max(1, Number(e.target.value) || 8080) })} />
            </div>
          </label>
        </div>
      )}

      {tab === "kv" && (
        <div className="config-grid-3">
          <label className="field">
            <span>KV cache precision (--kv)</span>
            <select value={config.kvType} onChange={(e) => patch({ kvType: e.target.value as KvCacheType })}>
              <option value="auto">auto (planner selects fit)</option>
              <option value="f16">f16 (uncompressed 16-bit)</option>
              <option value="q8_0">q8_0 (8-bit quantized)</option>
              <option value="q4_0">q4_0 (4-bit quantized)</option>
              <option value="turbo4_0">turbo4_0 (TurboKV 4-bit)</option>
              <option value="turbo3_tcq">turbo3_tcq (TurboKV 3.25-bit TCQ)</option>
              <option value="bc5_tmu">BC5 TMU (Hardware Texture, ~4.1-bit)</option>
              <option value="bc6h">bc6h (BC6H TMU, ~3.0-bit — Experimental)</option>
            </select>
          </label>
          <label className="field">
            <span>FlashKV streaming</span>
            <select value={config.flashKvStreamMode} onChange={(e) => patch({ flashKvStreamMode: e.target.value as FlashKvStreamMode })}>
              <option value="auto">Auto on VRAM overflow</option>
              <option value="all">Stream all layers (--flash-kv-stream)</option>
              <option value="budget">Custom VRAM budget (--flash-kv-vram)</option>
              <option value="off">Off (--no-auto-flash-kv)</option>
            </select>
          </label>
          <label className="field">
            <span>FlashKV VRAM budget (MiB)</span>
            <input
              type="number"
              min="64"
              step="64"
              disabled={config.flashKvStreamMode !== "budget"}
              value={config.flashKvVramMib}
              onChange={(e) => patch({ flashKvVramMib: Math.max(64, Number(e.target.value) || 1024) })}
            />
          </label>

          <label className="field">
            <span>Sparse Top-K decode (--flash-kv-top-k-pages)</span>
            <select
              disabled={config.flashKvStreamMode === "off"}
              value={config.flashKvTopKPages ?? ""}
              onChange={(e) => patch({ flashKvTopKPages: parseOptInt(e.target.value) })}
            >
              <option value="">Off (bit-exact dense)</option>
              <option value="128">128 pages (2,048 active tok)</option>
              <option value="256">256 pages (4,096 active tok)</option>
              <option value="512">512 pages (8,192 active tok)</option>
            </select>
          </label>
          <label className="field">
            <span>Flash Attention (--flash-attn)</span>
            <select value={config.flashAttn} onChange={(e) => patch({ flashAttn: e.target.value as FlashAttnMode })}>
              <option value="auto">auto</option>
              <option value="on">on</option>
              <option value="off">off</option>
            </select>
          </label>
          <label className="field">
            <span>SWA KV compression (--swa-compress)</span>
            <select
              disabled={config.slots > 1}
              value={config.swaCompress && config.slots === 1 ? "on" : "off"}
              onChange={(e) => patch({ swaCompress: e.target.value === "on" })}
            >
              <option value="off">Off</option>
              <option value="on">On (1-slot only, reduces KV VRAM)</option>
            </select>
          </label>

          <div
            className={`config-toggle-card ${config.flashKvMgf ? "active" : ""}`}
            title="Phase 6D MGF-variance page scorer for long-context FlashKV"
          >
            <div>
              <strong>FlashKV MGF Scorer <code>--flash-kv-mgf</code></strong>
              <small>Phase 6D MGF-variance page scorer for long-context FlashKV</small>
            </div>
            <label className="toggle">
              <input
                type="checkbox"
                checked={config.flashKvMgf}
                onChange={(e) => patch({ flashKvMgf: e.target.checked })}
                aria-label="FlashKV MGF Scorer (--flash-kv-mgf)"
              />
              <span />
              {config.flashKvMgf ? "On" : "Off"}
            </label>
          </div>

          <label className="field">
            <span>Radix CoW prefix sharing</span>
            <select value={config.radixPrefixSharing ? "on" : "off"} onChange={(e) => patch({ radixPrefixSharing: e.target.value === "on" })}>
              <option value="on">On (zero-copy shared prefix)</option>
              <option value="off">Off (--no-radix-prefix-sharing)</option>
            </select>
          </label>
          <label className="field">
            <span>Chunked prefill (--chunked-prefill-tokens)</span>
            <input
              type="number"
              min="32"
              step="64"
              value={config.chunkedPrefillTokens ?? ""}
              onChange={(e) => patch({ chunkedPrefillTokens: parseOptInt(e.target.value) })}
              placeholder="Auto (256 when -np > 1)"
            />
          </label>
          <label className="field">
            <span>FlashKV NVMe pool (--flash-kv-dir)</span>
            <input
              value={config.flashKvDir}
              onChange={(e) => patch({ flashKvDir: e.target.value })}
              placeholder="/path/to/flash-kv-pool"
            />
          </label>

          <label className="field">
            <span>FlashKV host RAM cap (MiB)</span>
            <input
              type="number"
              min="256"
              step="256"
              disabled={!config.flashKvDir || config.flashKvStreamMode === "off"}
              value={config.flashKvHostMib ?? ""}
              onChange={(e) => patch({ flashKvHostMib: parseOptInt(e.target.value) })}
              placeholder="Auto"
            />
          </label>
          <label className="field">
            <span>Warm RAM pool (--flash-kv-ram MiB)</span>
            <input
              type="number"
              min="0"
              step="256"
              disabled={!config.flashKvDir}
              value={config.flashKvRamMib ?? ""}
              onChange={(e) => patch({ flashKvRamMib: parseOptInt(e.target.value) })}
              placeholder="2048"
            />
          </label>
          <label className="field">
            <span>NVMe disk pool (--flash-kv-disk MiB)</span>
            <input
              type="number"
              min="256"
              step="1024"
              disabled={!config.flashKvDir}
              value={config.flashKvDiskMib ?? ""}
              onChange={(e) => patch({ flashKvDiskMib: parseOptInt(e.target.value) })}
              placeholder="16384"
            />
          </label>
        </div>
      )}

      {tab === "moe" && (
        <div className="config-grid-3">
          <label className="field">
            <span>Expert VRAM cache</span>
            <select value={config.expertVramCacheMode} onChange={(e) => patch({ expertVramCacheMode: e.target.value as ExpertVramCacheMode })}>
              <option value="auto">Auto (planner budget)</option>
              <option value="custom">Custom cap (MiB)</option>
              <option value="off">Off (0 MiB)</option>
            </select>
          </label>
          <label className="field">
            <span>Expert VRAM cache cap (MiB)</span>
            <input
              type="number"
              min="64"
              step="256"
              disabled={config.expertVramCacheMode !== "custom"}
              value={config.expertVramCacheMib}
              onChange={(e) => patch({ expertVramCacheMib: Math.max(64, Number(e.target.value) || 4096) })}
            />
          </label>
          <label className="field">
            <span>Tensor overrides (-ot, comma/line sep)</span>
            <input
              value={config.tensorOverrides}
              onChange={(e) => patch({ tensorOverrides: e.target.value })}
              placeholder="e.g. exps=CPU"
            />
          </label>

          <label className="field">
            <span>CPU MoE layers (-ncmoe)</span>
            <input
              type="number"
              min="0"
              max="999"
              value={config.nCpuMoe ?? ""}
              onChange={(e) => patch({ nCpuMoe: parseOptInt(e.target.value) })}
              placeholder="Auto"
            />
          </label>
          <label className="field">
            <span>Elastic Unified VMM (--auto-vram)</span>
            <select value={config.autoVram ? "on" : "off"} onChange={(e) => patch({ autoVram: e.target.value === "on" })}>
              <option value="off">Off</option>
              <option value="on">On (dynamic VRAM arbitration)</option>
            </select>
          </label>
          <label className="field">
            <span>3-Tier L2 RAM cap (--expert-l2-ram-mib)</span>
            <input
              type="number"
              min="0"
              step="512"
              value={config.expertL2RamMib ?? ""}
              onChange={(e) => patch({ expertL2RamMib: parseOptInt(e.target.value) })}
              placeholder="Auto (e.g. 6144)"
            />
          </label>

          <label className="field">
            <span>Expert RAM cache (--expert-ram-cache)</span>
            <input value={config.expertRamCache} onChange={(e) => patch({ expertRamCache: e.target.value })} placeholder="Auto (e.g. 4GiB)" />
          </label>
          <label className="field">
            <span>Expert RAM staging (--expert-ram-staging)</span>
            <input value={config.expertRamStaging} onChange={(e) => patch({ expertRamStaging: e.target.value })} placeholder="Auto (e.g. 64MiB)" />
          </label>
          <label className="field">
            <span>Prefill staging (--expert-prefill-staging)</span>
            <input value={config.expertPrefillStaging} onChange={(e) => patch({ expertPrefillStaging: e.target.value })} placeholder="Auto (0 = off)" />
          </label>

          <label className="field">
            <span>Storage backend (--expert-storage-backend)</span>
            <select value={config.expertStorageBackend} onChange={(e) => patch({ expertStorageBackend: e.target.value as ExpertStorageBackend })}>
              <option value="auto">auto</option>
              <option value="mmap">mmap</option>
              <option value="pread">pread</option>
              <option value="io_uring">io_uring</option>
            </select>
          </label>
          <label className="field">
            <span>Load workers (--expert-load-workers 0..8)</span>
            <input type="number" min="0" max="8" value={config.expertLoadWorkers ?? ""} onChange={(e) => patch({ expertLoadWorkers: parseOptInt(e.target.value) })} placeholder="0 (sync)" />
          </label>
          <label className="field">
            <span>Prefetch tail (--prefetch-tail 0..32)</span>
            <input type="number" min="0" max="32" value={config.prefetchTail ?? ""} onChange={(e) => patch({ prefetchTail: parseOptInt(e.target.value) })} placeholder="0" />
          </label>

          <label className="field">
            <span>VRAM admission min obs</span>
            <input type="number" min="1" value={config.expertCacheMinObservations ?? ""} onChange={(e) => patch({ expertCacheMinObservations: parseOptInt(e.target.value) })} placeholder="2" />
          </label>
          <label className="field">
            <span>Auto hybrid routing</span>
            <select value={config.noAutoHybrid ? "off" : "on"} onChange={(e) => patch({ noAutoHybrid: e.target.value === "off" })}>
              <option value="on">Auto calibrated hybrid routing</option>
              <option value="off">Disable (--no-auto-hybrid)</option>
            </select>
          </label>
        </div>
      )}

      {tab === "advanced" && (
        <div className="config-grid-3">
          <label className="field">
            <span>DoSA++ fast sparse scan (--dosa-pp-fast)</span>
            <select value={config.dosaPpFast ? "on" : "off"} onChange={(e) => patch({ dosaPpFast: e.target.value === "on" })}>
              <option value="off">Off (exact / high-recall)</option>
              <option value="on">On (~99.9% recall faster indexer)</option>
            </select>
          </label>
          <label className="field">
            <span>Qwen4 PLE residency (--ese-ple-mode)</span>
            <select value={config.esePleMode} onChange={(e) => patch({ esePleMode: e.target.value as PleMode })}>
              <option value="auto">auto</option>
              <option value="mmap">mmap (host paged)</option>
              <option value="cache">cache (pinned RAM)</option>
              <option value="gpu">gpu (VRAM resident)</option>
            </select>
          </label>
          <label className="field">
            <span>Qwen4 PLE cache (--ese-ple-cache-mib)</span>
            <input type="number" min="16" step="64" value={config.esePleCacheMib ?? ""} onChange={(e) => patch({ esePleCacheMib: parseOptInt(e.target.value) })} placeholder="Auto (e.g. 256)" />
          </label>

          <label className="field">
            <span>PLE Cartridge auto-router</span>
            <select value={config.pleCartridgeRouter} onChange={(e) => patch({ pleCartridgeRouter: e.target.value as PleCartridgeRouter })}>
              <option value="off">Off (static cartridge scales)</option>
              <option value="auto">Auto (--ple-cartridge-router auto)</option>
            </select>
          </label>
          <label className="field">
            <span>Self-speculative drafting (--spec-type)</span>
            <select value={config.specMode} onChange={(e) => patch({ specMode: e.target.value as SpeculativeMode })}>
              <option value="off">Off</option>
              <option value="sam">SAM Suffix Automaton (0 VRAM)</option>
              <option value="ngram-mod">N-gram Mod</option>
              <option value="vram-draft">CacheSpec-MoE (vram-draft)</option>
            </select>
          </label>
          <label className="field">
            <span>Workspace SAM folder</span>
            <input disabled={config.specMode !== "sam"} value={config.samWorkspaceDir} onChange={(e) => patch({ samWorkspaceDir: e.target.value })} placeholder="/path/to/repo" />
          </label>

          <label className="field">
            <span>Jinja templates (--jinja / --no-jinja)</span>
            <select value={config.jinjaMode} onChange={(e) => patch({ jinjaMode: e.target.value as JinjaTemplateMode })}>
              <option value="auto">Auto</option>
              <option value="on">Force on (--jinja)</option>
              <option value="off">Off (--no-jinja)</option>
            </select>
          </label>
          <label className="field">
            <span>Reasoning format (--reasoning-format)</span>
            <select value={config.reasoningFormat} onChange={(e) => patch({ reasoningFormat: e.target.value as ReasoningFormat })}>
              <option value="auto">auto</option>
              <option value="deepseek">deepseek (&lt;think&gt;)</option>
              <option value="none">none</option>
            </select>
          </label>
          <label className="field">
            <span>Extra native flags (after --)</span>
            <input value={config.extraNativeArgs} onChange={(e) => patch({ extraNativeArgs: e.target.value })} placeholder="e.g. --temp 0.6 --top-p 0.95" />
          </label>

          <label className="field span-3-half">
            <span>PLE Domain Cartridges (--ple-cartridge, one per line, optional :scale)</span>
            <textarea
              rows={2}
              value={config.pleCartridges}
              onChange={(e) => patch({ pleCartridges: e.target.value })}
              placeholder={"/path/to/cuda_triton_cartridge.gguf:0.5\n/path/to/antt_math_cartridge.gguf:0.5"}
            />
          </label>
          <label className="field span-3-half">
            <span>LoRA adapter(s) (--lora, one path per line)</span>
            <textarea
              rows={2}
              value={config.loraPath}
              onChange={(e) => patch({ loraPath: e.target.value })}
              placeholder="/path/to/alembic-v4-lora-f16.gguf"
            />
          </label>
        </div>
      )}

      {tab === "raw" && (
        <div className="raw-flags-editor">
          <div className="raw-flags-toolbar">
            <label className="toggle">
              <input
                type="checkbox"
                checked={customFlagsEnabled}
                onChange={(e) => {
                  const enabled = e.target.checked;
                  if (enabled && !customFlagsText.trim()) {
                    onChangeCustomText(buildLaunchProfileTxt(model.name, config));
                  }
                  onChangeCustomEnabled(enabled);
                }}
              />
              <span />
              Use raw editable flags on launch (overrides GUI controls)
            </label>
            <div className="raw-flags-buttons">
              <button type="button" onClick={syncGuiToRaw}>Populate from GUI</button>
              <button type="button" onClick={onReloadFlagsFile} disabled={!native} title="Reload edits made to the .launch.txt file on disk">
                <RefreshCw size={12} /> Reload .txt
              </button>
            </div>
          </div>
          <textarea
            className="raw-flags-textarea"
            rows={6}
            value={customFlagsEnabled ? customFlagsText : buildLaunchProfileTxt(model.name, config)}
            onChange={(e) => {
              if (!customFlagsEnabled) onChangeCustomEnabled(true);
              onChangeCustomText(e.target.value);
            }}
            spellCheck={false}
            aria-label="Editable ESE launch flags profile"
          />
          {flagsFilePath && (
            <div className="config-path compact">
              <small>Editable profile file (safe for you or an AI assistant to edit directly)</small>
              <code title={formatDisplayPath(flagsFilePath)}>{formatDisplayPath(flagsFilePath)}</code>
            </div>
          )}
        </div>
      )}

      <div className="config-cli-preview">
        <small>Effective launch command ({customFlagsEnabled ? "raw .txt override" : "synthesized from GUI"})</small>
        <code title={fullCli}>{fullCli}</code>
      </div>
    </section>
  );
}
