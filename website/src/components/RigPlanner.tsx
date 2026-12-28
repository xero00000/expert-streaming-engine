import { useMemo, useState } from 'react';
import { Copy, Check, Cpu, HardDrive, Layers, Zap, AlertTriangle } from 'lucide-react';
import {
  CONTEXT_OPTIONS,
  KV_MODES,
  PLANNER_MODELS,
  RIG_PRESETS,
  computeRigPlan,
} from '../data/plannerData';
import { KvModeId } from '../types';

export function RigPlanner() {
  const [presetId, setPresetId] = useState<string>('rtx-3080');
  const [customMode, setCustomMode] = useState<boolean>(false);
  const [customVram, setCustomVram] = useState<number>(10);
  const [customRam, setCustomRam] = useState<number>(32);
  const [customWatts, setCustomWatts] = useState<number>(270);

  const [modelId, setModelId] = useState<string>('qwen4-35b-alembic-v5');
  const [contextTokens, setContextTokens] = useState<number>(131072);
  const [kvMode, setKvMode] = useState<KvModeId>('turbo3_tcq');

  const [kwhPrice, setKwhPrice] = useState<number>(0.15);
  const [cloudApiPer1M, setCloudApiPer1M] = useState<number>(3.0);
  const [copied, setCopied] = useState<boolean>(false);

  const activePreset = useMemo(
    () => RIG_PRESETS.find((p) => p.id === presetId) ?? RIG_PRESETS[1],
    [presetId]
  );

  const activeModel = useMemo(
    () => PLANNER_MODELS.find((m) => m.id === modelId) ?? PLANNER_MODELS[0],
    [modelId]
  );

  const effectiveVram = customMode ? customVram : activePreset.vramGiB;
  const effectiveRam = customMode ? customRam : activePreset.ramGiB;
  const effectiveWatts = customMode ? customWatts : activePreset.wattsLoad;
  const isAndroid = !customMode && Boolean(activePreset.isAndroid);
  const gpuCount = customMode ? (customVram > 24 ? 2 : customVram > 0 ? 1 : 0) : activePreset.gpuCount;

  const plan = useMemo(
    () =>
      computeRigPlan({
        vramGiB: effectiveVram,
        ramGiB: effectiveRam,
        isAndroid,
        gpuCount,
        wattsLoad: effectiveWatts,
        perGpuCacheList: customMode ? undefined : activePreset.perGpuCacheList,
        model: activeModel,
        contextTokens,
        kvMode,
        kwhPrice,
        cloudApiPer1M,
      }),
    [
      effectiveVram,
      effectiveRam,
      isAndroid,
      gpuCount,
      effectiveWatts,
      customMode,
      activePreset.perGpuCacheList,
      activeModel,
      contextTokens,
      kvMode,
      kwhPrice,
      cloudApiPer1M,
    ]
  );

  const totalFootprint = Math.max(
    0.1,
    plan.l1TotalUsedGiB + plan.l2TotalUsedGiB + plan.l3NvmeColdGiB
  );
  const l1Pct = (plan.l1TotalUsedGiB / totalFootprint) * 100;
  const l2Pct = (plan.l2TotalUsedGiB / totalFootprint) * 100;
  const l3Pct = (plan.l3NvmeColdGiB / totalFootprint) * 100;

  const selectPreset = (id: string) => {
    setCustomMode(false);
    setPresetId(id);
    const p = RIG_PRESETS.find((r) => r.id === id);
    if (p) {
      setCustomVram(p.vramGiB);
      setCustomRam(p.ramGiB);
      setCustomWatts(p.wattsLoad);
      if (p.isAndroid && !activeModel.isMobileFriendly) {
        setModelId('qwen4-35b-mobile');
        setContextTokens(8192);
      }
    }
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(plan.command);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored
    }
  };

  return (
    <section id="planner" className="section">
      <div className="container">
        <div className="section-head">
          <div>
            <span className="section-kicker mono">INTERACTIVE ese plan SIMULATOR</span>
            <h2 className="section-title">Will it run on my rig?</h2>
            <p className="section-desc">
              Model your exact 3-tier split across GPU VRAM L1, bounded pinned RAM L2, and{' '}
              <code className="inline-code">io_uring O_DIRECT</code> NVMe L3 — then copy the
              exact launch flags.
            </p>
          </div>
        </div>

        <div className="planner-grid">
          {/* Left column: Controls */}
          <div className="panel planner-controls">
            <div className="control-group">
              <div className="control-header">
                <span className="control-label">
                  <Cpu size={14} /> 1. Hardware Rig
                </span>
                <button
                  type="button"
                  className={`chip-toggle mono ${customMode ? 'active' : ''}`}
                  onClick={() => setCustomMode((v) => !v)}
                >
                  {customMode ? 'Using Custom Sliders' : 'Custom VRAM / RAM'}
                </button>
              </div>

              <div className="preset-grid">
                {RIG_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    className={`preset-btn ${!customMode && presetId === preset.id ? 'active' : ''}`}
                    onClick={() => selectPreset(preset.id)}
                  >
                    <span className="preset-name">{preset.label}</span>
                    <span className="preset-spec mono">
                      {preset.isAndroid
                        ? `ARM64 · ${preset.ramGiB}G RAM`
                        : `${preset.vramGiB}G VRAM · ${preset.ramGiB}G RAM`}
                    </span>
                  </button>
                ))}
              </div>

              {customMode && (
                <div className="sliders-box">
                  <label className="slider-row">
                    <div className="slider-meta">
                      <span>Total GPU VRAM</span>
                      <span className="mono text-emerald">{customVram} GiB</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={96}
                      step={2}
                      value={customVram}
                      onChange={(e) => setCustomVram(Number(e.target.value))}
                    />
                  </label>
                  <label className="slider-row">
                    <div className="slider-meta">
                      <span>System RAM</span>
                      <span className="mono text-mint">{customRam} GiB</span>
                    </div>
                    <input
                      type="range"
                      min={8}
                      max={512}
                      step={8}
                      value={customRam}
                      onChange={(e) => setCustomRam(Number(e.target.value))}
                    />
                  </label>
                  <label className="slider-row">
                    <div className="slider-meta">
                      <span>Estimated Load Power</span>
                      <span className="mono">{customWatts} W</span>
                    </div>
                    <input
                      type="range"
                      min={10}
                      max={800}
                      step={10}
                      value={customWatts}
                      onChange={(e) => setCustomWatts(Number(e.target.value))}
                    />
                  </label>
                </div>
              )}
            </div>

            <div className="control-group">
              <div className="control-header">
                <span className="control-label">
                  <Layers size={14} /> 2. Target MoE Model
                </span>
                <span className="mono muted-xs">{activeModel.totalSizeGiB} GiB on disk</span>
              </div>

              <div className="model-select-grid">
                {PLANNER_MODELS.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`model-opt-btn ${modelId === m.id ? 'active' : ''}`}
                    onClick={() => setModelId(m.id)}
                  >
                    <span className="model-opt-name">{m.name}</span>
                    <span className="model-opt-meta mono">
                      {m.totalSizeGiB} GiB{m.engramGiB > 0 ? ` (${m.engramGiB}G Engram)` : ''}
                    </span>
                  </button>
                ))}
              </div>
              <p className="field-hint">{activeModel.notes}</p>
            </div>

            <div className="control-split">
              <div className="control-group">
                <div className="control-header">
                  <span className="control-label">3. Context Window</span>
                  <span className="mono text-emerald">
                    {CONTEXT_OPTIONS.find((c) => c.tokens === contextTokens)?.label}
                  </span>
                </div>
                <div className="pill-row">
                  {CONTEXT_OPTIONS.map((opt) => (
                    <button
                      key={opt.tokens}
                      type="button"
                      className={`pill-btn mono ${contextTokens === opt.tokens ? 'active' : ''}`}
                      onClick={() => setContextTokens(opt.tokens)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="control-group">
                <div className="control-header">
                  <span className="control-label">4. KV Compression Mode</span>
                </div>
                <div className="kv-grid">
                  {KV_MODES.map((mode) => (
                    <button
                      key={mode.id}
                      type="button"
                      className={`kv-btn ${kvMode === mode.id ? 'active' : ''}`}
                      onClick={() => setKvMode(mode.id)}
                    >
                      <span className="kv-btn-title">{mode.label}</span>
                      <span className="kv-btn-tag mono">{mode.tag}</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Right column: Animated 3-Tier Output */}
          <div className="panel planner-output">
            <div className="output-status-row">
              <div>
                <span className="muted-xs mono">PLACEMENT POLICY</span>
                <div className={`tier-mode-title tone-${plan.statusTone}`}>{plan.tierMode}</div>
              </div>
              <div className="est-speed-box">
                <span className="muted-xs mono">CALIBRATED EST.</span>
                <span className="est-speed-val mono">{plan.estimatedDecodeTps}</span>
              </div>
            </div>

            {/* 3-Tier Memory Split Bar */}
            <div className="tier-bar-block">
              <div className="tier-bar-header">
                <span className="mono">3-TIER WORKING SET ({totalFootprint.toFixed(2)} GiB)</span>
                {!isAndroid && (
                  <span className="mono text-emerald">
                    Est. L1 Expert Hit: {plan.estimatedL1HitPct.toFixed(1)}%
                  </span>
                )}
              </div>

              <div className="tier-bar-track" role="img" aria-label="3-tier memory distribution">
                {l1Pct > 0.5 && (
                  <div
                    className="tier-seg tier-l1"
                    style={{ width: `${Math.max(4, l1Pct)}%` }}
                    title={`L1 GPU VRAM: ${plan.l1TotalUsedGiB.toFixed(2)} GiB`}
                  />
                )}
                {l2Pct > 0.5 && (
                  <div
                    className="tier-seg tier-l2"
                    style={{ width: `${Math.max(4, l2Pct)}%` }}
                    title={`L2 Pinned RAM: ${plan.l2TotalUsedGiB.toFixed(2)} GiB`}
                  />
                )}
                {l3Pct > 0.5 && (
                  <div
                    className="tier-seg tier-l3"
                    style={{ width: `${Math.max(4, l3Pct)}%` }}
                    title={`L3 NVMe / Storage Cold: ${plan.l3NvmeColdGiB.toFixed(2)} GiB`}
                  />
                )}
              </div>

              <div className="tier-breakdown-grid">
                <div className="tier-metric-card">
                  <div className="tier-dot-row">
                    <span className="dot dot-l1" />
                    <span className="tier-name">L1 · GPU VRAM Hot</span>
                  </div>
                  <div className="tier-gb mono">
                    {plan.l1TotalUsedGiB.toFixed(2)}{' '}
                    <span className="muted-xs">/ {effectiveVram} GiB</span>
                  </div>
                  <div className="tier-sub mono">
                    {plan.l1VramWeightsGiB.toFixed(1)}G dense · {plan.l1VramExpertsGiB.toFixed(1)}G
                    experts · {plan.l1VramKvGiB.toFixed(2)}G KV
                  </div>
                </div>

                <div className="tier-metric-card">
                  <div className="tier-dot-row">
                    <span className="dot dot-l2" />
                    <span className="tier-name">L2 · Pinned RAM Warm</span>
                  </div>
                  <div className="tier-gb mono">
                    {plan.l2TotalUsedGiB.toFixed(2)}{' '}
                    <span className="muted-xs">/ {effectiveRam} GiB</span>
                  </div>
                  <div className="tier-sub mono">
                    {plan.l2RamExpertsGiB.toFixed(1)}G warm pool · {plan.l2RamKvGiB.toFixed(2)}G
                    FlashKV
                  </div>
                </div>

                <div className="tier-metric-card">
                  <div className="tier-dot-row">
                    <span className="dot dot-l3" />
                    <span className="tier-name">
                      <HardDrive size={12} /> L3 · NVMe / UFS Cold
                    </span>
                  </div>
                  <div className="tier-gb mono">{plan.l3NvmeColdGiB.toFixed(2)} GiB</div>
                  <div className="tier-sub mono">
                    {plan.l3NvmeColdGiB > 0.1
                      ? 'io_uring O_DIRECT + lazy --defer-ple'
                      : 'Zero cold storage reads needed'}
                  </div>
                </div>
              </div>
            </div>

            {/* KV Cache Readout */}
            <div className="kv-readout-strip">
              <div>
                <span className="muted-xs mono">TOTAL KV FOOTPRINT</span>
                <div className="mono kv-big-num">
                  {plan.kvTotalGiB < 1
                    ? `${(plan.kvTotalGiB * 1024).toFixed(0)} MiB`
                    : `${plan.kvTotalGiB.toFixed(2)} GiB`}
                </div>
              </div>
              <div>
                <span className="muted-xs mono">COMPRESSION</span>
                <div className="mono text-mint">{plan.kvReductionLabel}</div>
              </div>
              <div>
                <span className="muted-xs mono">CONTEXT</span>
                <div className="mono">{contextTokens.toLocaleString()} tok</div>
              </div>
            </div>

            {/* Local Power vs Cloud API Cost Comparison */}
            <div className="cost-box">
              <div className="cost-header">
                <span className="control-label">
                  <Zap size={14} className="text-emerald" /> Local Power vs. Cloud API Cost
                </span>
                <span className="mono text-emerald">
                  {plan.savingsRatio >= 1
                    ? `${plan.savingsRatio.toFixed(0)}x cheaper locally`
                    : 'Tune throughput or API rate'}
                </span>
              </div>

              <div className="cost-inputs">
                <label className="mini-input-label">
                  <span>Electricity ($/kWh)</span>
                  <input
                    type="number"
                    min={0.01}
                    max={1.0}
                    step={0.01}
                    value={kwhPrice}
                    onChange={(e) => setKwhPrice(Math.max(0.01, Number(e.target.value) || 0.15))}
                    className="mini-num-input mono"
                  />
                </label>
                <label className="mini-input-label">
                  <span>Cloud API ($/1M tok)</span>
                  <input
                    type="number"
                    min={0.1}
                    max={50}
                    step={0.25}
                    value={cloudApiPer1M}
                    onChange={(e) =>
                      setCloudApiPer1M(Math.max(0.1, Number(e.target.value) || 3.0))
                    }
                    className="mini-num-input mono"
                  />
                </label>
                <div className="cost-stat">
                  <span className="muted-xs">Local @ {effectiveWatts}W</span>
                  <span className="mono text-emerald">
                    ${plan.localCostPer1MTok.toFixed(4)} / 1M tok
                  </span>
                </div>
              </div>
            </div>

            {plan.warnings.length > 0 && (
              <div className="planner-warnings">
                {plan.warnings.map((w) => (
                  <div key={w} className="warning-line">
                    <AlertTriangle size={14} />
                    <span>{w}</span>
                  </div>
                ))}
              </div>
            )}

            {/* One-Click Copyable Command */}
            <div className="cmd-box">
              <div className="cmd-box-head">
                <span className="mono muted-xs">GENERATED LAUNCH COMMAND</span>
                <button type="button" className="copy-btn mono" onClick={handleCopy}>
                  {copied ? <Check size={13} /> : <Copy size={13} />}
                  <span>{copied ? 'Copied' : 'Copy Command'}</span>
                </button>
              </div>
              <pre className="cmd-pre">
                <code>{plan.command}</code>
              </pre>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
