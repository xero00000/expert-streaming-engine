import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { Activity, Cpu, Database, DollarSign, Gauge, HardDrive, Layers, RefreshCw, ShieldCheck, Zap } from "lucide-react";
import { getMissionControlL3Copy } from "../platform-ui";
import type { EseTelemetrySnapshot } from "../types";

interface MissionControlPaneProps {
  native: boolean;
  platform?: string;
  initialUrl?: string;
  modelLabel?: string;
}

function fmtGib(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0.00 GiB";
  return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
}

function fmtMib(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0.0 MiB";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
}

function fmtPct(ratio: number): string {
  if (!Number.isFinite(ratio) || ratio <= 0) return "0.0%";
  return `${(Math.min(1, ratio) * 100).toFixed(1)}%`;
}

function fmtClock(ms: number): string {
  const totalSec = Math.max(0, ms) / 1000;
  const mins = Math.floor(totalSec / 60);
  const secs = Math.floor(totalSec % 60);
  const centis = Math.floor((totalSec - Math.floor(totalSec)) * 100);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(centis).padStart(2, "0")}`;
}

function fmtUsd(amount: number, decimals = 2): string {
  if (!Number.isFinite(amount)) return "—";
  const sign = amount < 0 ? "-" : "";
  const abs = Math.abs(amount);
  if (abs >= 1000) {
    return `${sign}$${abs.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
  }
  return `${sign}$${abs.toFixed(decimals)}`;
}

export function MissionControlPane({ native, platform = "linux", initialUrl, modelLabel }: MissionControlPaneProps) {
  const l3Copy = getMissionControlL3Copy(platform);
  const [endpointUrl, setEndpointUrl] = useState<string>(initialUrl || "http://127.0.0.1:8080/v1/ese/telemetry");
  const [telemetry, setTelemetry] = useState<EseTelemetrySnapshot | null>(null);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [elapsedMs, setElapsedMs] = useState(0);
  const startRef = useRef<number>(performance.now());
  const [liveTps, setLiveTps] = useState<number>(0);
  const lastSampleRef = useRef<{ t: number; toks: number } | null>(null);
  const [rigWattsInput, setRigWattsInput] = useState<string>("320");
  const [kwhRateInput, setKwhRateInput] = useState<string>("0.16");
  const [apiRateInput, setApiRateInput] = useState<string>("15.00");

  useEffect(() => {
    const timer = window.setInterval(() => {
      setElapsedMs(performance.now() - startRef.current);
    }, 50);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        let data: EseTelemetrySnapshot | null = null;
        if (native && !initialUrl) {
          data = await invoke<EseTelemetrySnapshot | null>("get_ese_telemetry");
        } else {
          const resp = await fetch(endpointUrl, { cache: "no-store" });
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          data = (await resp.json()) as EseTelemetrySnapshot;
        }
        if (!active) return;
        if (data) {
          setTelemetry(data);
          setConnected(true);
          setError(null);
          const now = performance.now();
          const curToks = data.throughput?.predicted_tokens ?? 0;
          const prev = lastSampleRef.current;
          if (prev && now > prev.t && curToks >= prev.toks) {
            const dt = (now - prev.t) / 1000;
            const inst = (curToks - prev.toks) / dt;
            if (curToks > prev.toks) {
              setLiveTps(inst);
            } else if (data.counts?.processing === 0) {
              setLiveTps(data.throughput?.decode_tps ?? 0);
            }
          } else {
            setLiveTps(data.throughput?.decode_tps ?? 0);
          }
          lastSampleRef.current = { t: now, toks: curToks };
        } else {
          setConnected(false);
        }
      } catch (e) {
        if (!active) return;
        setConnected(false);
        setError(e instanceof Error ? e.message : "Waiting for ESE server");
      }
    };
    void poll();
    const id = window.setInterval(() => void poll(), 350);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, [native, initialUrl, endpointUrl]);

  const peakRss = telemetry?.process.peak_rss_bytes ?? 0;
  const curRss = telemetry?.process.rss_bytes ?? 0;
  const vramUsed = telemetry?.process.vram_used_bytes ?? 0;
  const vramTotal = telemetry?.process.vram_total_bytes ?? 0;
  const fits16GbPc = peakRss > 0 && peakRss <= 16 * 1024 ** 3;
  const aggSlotTps = (telemetry?.slots ?? []).reduce((acc, s) => acc + (s.state > 0 ? s.tps : 0), 0);
  const shownTps = aggSlotTps > 0 ? aggSlotTps : liveTps > 0 ? liveTps : (telemetry?.throughput.decode_tps ?? 0);

  const parsedWatts = Number(rigWattsInput);
  const parsedKwhRate = Number(kwhRateInput);
  const parsedApiRate = Number(apiRateInput);
  const safeWatts = Number.isFinite(parsedWatts) && parsedWatts > 0 ? parsedWatts : 0;
  const safeKwhRate = Number.isFinite(parsedKwhRate) && parsedKwhRate >= 0 ? parsedKwhRate : 0;
  const safeApiRate = Number.isFinite(parsedApiRate) && parsedApiRate >= 0 ? parsedApiRate : 0;
  const localCostPerHr = (safeWatts / 1000) * safeKwhRate;
  const hasLiveTps = Number.isFinite(shownTps) && shownTps > 0;
  const localCostPer1M = hasLiveTps
    ? (safeWatts / 1000 / 3600) * (1_000_000 / shownTps) * safeKwhRate
    : null;
  const savingsPer1M = localCostPer1M !== null ? safeApiRate - localCostPer1M : null;
  const savingsPct = savingsPer1M !== null && safeApiRate > 0 ? (savingsPer1M / safeApiRate) * 100 : null;
  const tokensPerMo8h = hasLiveTps ? shownTps * 3600 * 8 * 30 : 0;
  const monthlySavings8h = savingsPer1M !== null ? (tokensPerMo8h / 1_000_000) * savingsPer1M : null;
  const monthlySavings24x7 = monthlySavings8h !== null ? monthlySavings8h * 3 : null;

  return (
    <div className="mc-layout">
      <div className="mc-header-bar">
        <div className="mc-title-group">
          <span className={`mc-live-pill ${connected ? "online" : "offline"}`}>
            <i />
            {connected ? "LIVE TELEMETRY" : "STANDBY"}
          </span>
          <strong>{modelLabel || "ESE Mission Control"}</strong>
          {fits16GbPc && (
            <span className="mc-diet-badge">
              <ShieldCheck size={13} />
              16 GB PC FIT · {fmtGib(peakRss)} PEAK RSS
            </span>
          )}
          {telemetry?.experts.auto_vram_active && (
            <span className="mc-vmm-badge">
              <Zap size={12} />
              AUTO-VRAM VMM ({telemetry.experts.vmm_grow_count ?? 0}↑ / {telemetry.experts.vmm_shrink_count ?? 0}↓)
            </span>
          )}
        </div>
        <div className="mc-right-controls">
          <span className="mc-clock" aria-label="Wall clock stopwatch">{fmtClock(elapsedMs)}</span>
          {(!native || initialUrl) && (
            <input
              className="mc-url-input"
              value={endpointUrl}
              onChange={(e) => setEndpointUrl(e.target.value)}
              aria-label="ESE telemetry endpoint URL"
            />
          )}
        </div>
      </div>

      <section className="mc-hero-grid">
        <article className="mc-hero-card accent-emerald">
          <small><Gauge size={13} /> LIVE THROUGHPUT</small>
          <strong>{shownTps.toFixed(1)} <span>tok/s</span></strong>
          <p>
            Prefill {(telemetry?.throughput.prompt_tps ?? 0).toFixed(0)} tok/s ·{" "}
            {(telemetry?.throughput.predicted_tokens ?? 0).toLocaleString()} generated
          </p>
        </article>
        <article className="mc-hero-card accent-sky">
          <small><Cpu size={13} /> GPU VRAM</small>
          <strong>{fmtGib(vramUsed)}</strong>
          <p>
            of {vramTotal > 0 ? fmtGib(vramTotal) : "—"} ·{" "}
            {vramTotal > 0 ? `${((vramUsed / vramTotal) * 100).toFixed(0)}% utilized` : "CUDA inactive"}
          </p>
        </article>
        <article className="mc-hero-card accent-amber">
          <small><HardDrive size={13} /> MEMORY DIET (HOST RSS)</small>
          <strong>{fmtGib(peakRss)} <span>peak</span></strong>
          <p>
            Current {fmtGib(curRss)} · Pinned {fmtMib(telemetry?.process.pinned_host_bytes ?? 0)}
          </p>
        </article>
        <article className="mc-hero-card accent-violet">
          <small><Layers size={13} /> RADIX CoW SAVED</small>
          <strong>{fmtMib(telemetry?.radix.saved_bytes ?? 0)}</strong>
          <p>
            {(telemetry?.radix.cow_tokens_saved ?? 0).toLocaleString()} tokens skipped ·{" "}
            {(telemetry?.radix.shared_cells ?? 0).toLocaleString()} shared cells
          </p>
        </article>
      </section>

      <section className="panel mc-cost-panel" aria-label="Local Power vs. API Cost Estimator">
        <div className="mc-cost-header">
          <div className="mc-cost-title">
            <h2><DollarSign size={14} /> Local Power vs. API Cost Estimator</h2>
            <p>
              {hasLiveTps
                ? `Live at ${shownTps.toFixed(1)} tok/s · comparing local wall power against hosted API output pricing`
                : "Standby · start generation to compute live per-1M token & monthly API savings"}
            </p>
          </div>
          <div className="mc-cost-inputs">
            <label className="mc-cost-input">
              <span>Rig Watts</span>
              <div>
                <input
                  type="number"
                  min="0"
                  max="5000"
                  step="10"
                  value={rigWattsInput}
                  onChange={(e) => setRigWattsInput(e.target.value)}
                  aria-label="Rig power draw in Watts"
                />
                <em>W</em>
              </div>
            </label>
            <label className="mc-cost-input">
              <span>Electricity ($/kWh)</span>
              <div>
                <input
                  type="number"
                  min="0"
                  max="10"
                  step="0.01"
                  value={kwhRateInput}
                  onChange={(e) => setKwhRateInput(e.target.value)}
                  aria-label="Electricity rate in dollars per kWh"
                />
                <em>$/kWh</em>
              </div>
            </label>
            <label className="mc-cost-input">
              <span>Ref. API Rate</span>
              <div>
                <input
                  type="number"
                  min="0"
                  max="500"
                  step="0.5"
                  value={apiRateInput}
                  onChange={(e) => setApiRateInput(e.target.value)}
                  aria-label="Reference API rate in dollars per 1M output tokens"
                />
                <em>$/1M</em>
              </div>
            </label>
          </div>
        </div>
        <div className="mc-cost-metrics">
          <div className="mc-cost-metric">
            <span>Local Power / hr</span>
            <strong>{fmtUsd(localCostPerHr, 3)}<span>/hr</span></strong>
            <small>{safeWatts.toFixed(0)} W @ ${safeKwhRate.toFixed(2)}/kWh</small>
          </div>
          <div className="mc-cost-metric">
            <span>Local Cost / 1M tok</span>
            <strong>{localCostPer1M !== null ? fmtUsd(localCostPer1M, localCostPer1M < 1 ? 3 : 2) : "—"}</strong>
            <small>{hasLiveTps ? `at ${shownTps.toFixed(1)} tok/s live` : "Waiting for live tok/s"}</small>
          </div>
          <div className="mc-cost-metric accent-emerald">
            <span>Savings vs. API / 1M</span>
            <strong>{savingsPer1M !== null ? fmtUsd(savingsPer1M, 2) : "—"}</strong>
            <small>
              {savingsPct !== null
                ? `${savingsPct.toFixed(1)}% cheaper than $${safeApiRate.toFixed(2)}/1M`
                : `vs. $${safeApiRate.toFixed(2)}/1M API`}
            </small>
          </div>
          <div className="mc-cost-metric accent-sky">
            <span>Est. Monthly Savings (8h/day)</span>
            <strong>{monthlySavings8h !== null ? fmtUsd(monthlySavings8h, 0) : "—"}<span>{monthlySavings8h !== null ? "/mo" : ""}</span></strong>
            <small>
              {monthlySavings24x7 !== null
                ? `${(tokensPerMo8h / 1_000_000).toFixed(1)}M tok · ${fmtUsd(monthlySavings24x7, 0)}/mo @ 24/7`
                : "8h/day active duty · 24/7 shown live"}
            </small>
          </div>
        </div>
      </section>

      <div className="mc-two-col">
      <section className="panel mc-panel">
          <div className="panel-heading">
            <div>
              <h2>3-Tier Expert Hierarchy</h2>
              <p>{l3Copy.hierarchySubtitle}</p>
            </div>
            <span className="version-badge">
              {telemetry?.experts.active ? `${telemetry.experts.layers} MoE layers` : "Standby"}
            </span>
          </div>
          <div className="mc-tier-list">
            <div className="mc-tier-row">
              <div className="mc-tier-head">
                <strong>Tier 1 · GPU VRAM L1 (Zero-Sync SLRU)</strong>
                <span>{fmtPct(telemetry?.experts.l1_hit_ratio ?? 0)} hit</span>
              </div>
              <div className="mc-bar"><span className="bar-emerald" style={{ width: `${Math.min(100, (telemetry?.experts.l1_hit_ratio ?? 0) * 100)}%` }} /></div>
              <small>
                {(telemetry?.experts.l1_slots ?? 0).toLocaleString()} slots · {fmtMib(telemetry?.experts.l1_vram_bytes ?? 0)} ·{" "}
                {(telemetry?.experts.l1_hits ?? 0).toLocaleString()} hits / {(telemetry?.experts.l1_misses ?? 0).toLocaleString()} misses
              </small>
            </div>
            <div className="mc-tier-row">
              <div className="mc-tier-head">
                <strong>Tier 2 · Bounded Pinned RAM L2 (23.4 GB/s DMA)</strong>
                <span>{fmtPct(telemetry?.experts.l2_hit_ratio ?? 0)} hit</span>
              </div>
              <div className="mc-bar"><span className="bar-sky" style={{ width: `${Math.min(100, (telemetry?.experts.l2_hit_ratio ?? 0) * 100)}%` }} /></div>
              <small>
                {(telemetry?.experts.l2_slots ?? 0).toLocaleString()} slots · {fmtMib(telemetry?.experts.l2_capacity_bytes ?? 0)} cap ·{" "}
                {(telemetry?.experts.l2_hits ?? 0).toLocaleString()} hits / {(telemetry?.experts.l2_misses ?? 0).toLocaleString()} misses
              </small>
            </div>
            <div className="mc-tier-row">
              <div className="mc-tier-head">
                <strong>{l3Copy.tier3Title}</strong>
                <span>{fmtMib(telemetry?.experts.l3_dio_bytes ?? 0)}</span>
              </div>
              <small>
                {(telemetry?.experts.l3_dio_reads ?? 0).toLocaleString()} direct reads · P2P hits {(telemetry?.experts.p2p_hits ?? 0).toLocaleString()} ({fmtMib(telemetry?.experts.p2p_bytes ?? 0)})
              </small>
            </div>
          </div>
        </section>

      <section className="panel mc-panel">
          <div className="panel-heading">
            <div>
              <h2>FlashKV Sparse &amp; Radix Prefix Fabric</h2>
              <p>Phase 6C GPU-resident sparse KV + live CoW prefix sharing + chunked prefill</p>
            </div>
            <span className="version-badge">
              {telemetry?.flash_kv.sparse_active ? `${(telemetry.flash_kv.pcie_reduction ?? 1).toFixed(1)}× PCIe red.` : telemetry?.flash_kv.stream_active ? "Streaming" : "Resident KV"}
            </span>
          </div>
          <div className="mc-tier-list">
            <div className="mc-tier-row">
              <div className="mc-tier-head">
                <strong>FlashKV Sparse Page Hit Rate</strong>
                <span>{fmtPct(telemetry?.flash_kv.sparse_hit_ratio ?? 0)}</span>
              </div>
              <div className="mc-bar"><span className="bar-violet" style={{ width: `${Math.min(100, (telemetry?.flash_kv.sparse_hit_ratio ?? 0) * 100)}%` }} /></div>
              <small>
                Host KV {fmtMib(telemetry?.flash_kv.host_bytes ?? 0)} · VRAM Pool {fmtMib(telemetry?.flash_kv.vram_bytes ?? 0)} · P2P KV {fmtMib(telemetry?.flash_kv.p2p_bytes ?? 0)}
              </small>
            </div>
            <div className="mc-kv-stats-grid">
              <div><dt>Radix CoW Hits</dt><dd>{(telemetry?.radix.cow_hits ?? 0).toLocaleString()}</dd></div>
              <div><dt>Shared KV Cells</dt><dd>{(telemetry?.radix.shared_cells ?? 0).toLocaleString()} / {(telemetry?.radix.occupied_cells ?? 0).toLocaleString()}</dd></div>
              <div><dt>Chunked Interleaves</dt><dd>{(telemetry?.radix.chunked_prefill_interleaves ?? 0).toLocaleString()}</dd></div>
              <div><dt>Active / Deferred</dt><dd>{telemetry?.counts.processing ?? 0} active · {telemetry?.counts.deferred ?? 0} queued</dd></div>
            </div>
          </div>
        </section>
      </div>

      {telemetry?.ple_cartridges && telemetry.ple_cartridges.num_cartridges > 0 && (
        <section className="panel mc-panel">
          <div className="panel-heading">
            <div>
              <h2><Layers size={14} /> Sparse PLE Domain Cartridges &amp; O(1) Auto-Router</h2>
              <p>
                Router: <strong>{telemetry.ple_cartridges.router_mode}</strong> (top-{telemetry.ple_cartridges.top_k}, T={telemetry.ple_cartridges.temperature.toFixed(2)}) ·{" "}
                {fmtMib(telemetry.ple_cartridges.memory_bytes)} host RAM (0 MiB VRAM) ·{" "}
                {telemetry.ple_cartridges.route_switches.toLocaleString()} route switches ·{" "}
                {telemetry.ple_cartridges.total_hits.toLocaleString()} hits / {telemetry.ple_cartridges.total_tokens.toLocaleString()} tokens
              </p>
            </div>
            <span className="version-badge">
              {telemetry.ple_cartridges.active ? `${telemetry.ple_cartridges.num_cartridges} loaded` : "Router off"}
            </span>
          </div>
          <div className="mc-tier-list">
            {telemetry.ple_cartridges.cartridges.map((c, idx) => (
              <div className="mc-tier-row" key={`${c.name}-${idx}`}>
                <div className="mc-tier-head">
                  <strong>
                    {c.name} <small>({c.domain})</small>
                    {c.is_primary && <span className="mc-vmm-badge" style={{ marginLeft: 8 }}>PRIMARY</span>}
                  </strong>
                  <span>gate {c.last_gate.toFixed(3)} · EMA {c.last_ema.toFixed(3)}</span>
                </div>
                <div className="mc-bar">
                  <span className={c.is_primary ? "bar-emerald" : "bar-sky"} style={{ width: `${Math.min(100, Math.max(0, c.last_gate / Math.max(c.scale, 1e-4)) * 100)}%` }} />
                </div>
                <small>
                  {c.num_rows.toLocaleString()} rows ({fmtMib(c.memory_bytes)}) · scale {c.scale.toFixed(2)} ·{" "}
                  {c.active_tokens.toLocaleString()} active tok · {c.total_hits.toLocaleString()} row hits
                </small>
              </div>
            ))}
          </div>
        </section>
      )}

      <section className="panel mc-panel">
        <div className="panel-heading">
          <div>
            <h2><Activity size={14} /> Concurrent Multi-Session Monitor (-np {telemetry?.slots.length ?? 0})</h2>
            <p>Live per-slot context, Radix shared-prefix attachment, SAM speculative acceptance, and decode speed</p>
          </div>
          {!connected && error && <span className="mc-err-tag"><RefreshCw size={11} className="spin" /> {error}</span>}
        </div>
        <div className="mc-slots-grid">
          {(telemetry?.slots ?? []).length > 0 ? (
            telemetry!.slots.map((s) => (
              <article key={s.id} className={`mc-slot-card ${s.state > 0 ? "active" : "idle"}`}>
                <div className="mc-slot-top">
                  <strong><Database size={12} /> Slot {s.id}</strong>
                  <span className={`mc-slot-pill ${s.state > 0 ? "busy" : "idle"}`}>{s.state > 0 ? "STREAMING" : "IDLE"}</span>
                </div>
                <div className="mc-slot-tps">{s.tps > 0 ? `${s.tps.toFixed(1)} tok/s` : "—"}</div>
                <div className="mc-slot-meta">
                  <span>Ctx: <b>{s.n_past.toLocaleString()}</b></span>
                  <span>Decoded: <b>{s.n_decoded.toLocaleString()}</b></span>
                  <span>Radix CoW: <b>{s.radix_shared_tokens.toLocaleString()}</b></span>
                  <span>SAM Accept: <b>{s.spec_accept_ratio > 0 ? fmtPct(s.spec_accept_ratio) : "—"}</b></span>
                </div>
              </article>
            ))
          ) : (
            <div className="mc-empty">Start a model from Models (or connect a live llama-server endpoint) to view real-time Mission Control telemetry.</div>
          )}
        </div>
      </section>
    </div>
  );
}
