import { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { Check, Copy, Cpu, KeyRound, Moon, Play, Radio, RefreshCw, Shield, Square, Terminal, Wifi, Zap } from "lucide-react";
import type { HotspotStartRequest, HotspotStatus, ModelProfile } from "../types";

interface HotspotPaneProps {
  native: boolean;
  platform: string;
  models: ModelProfile[];
  selectedModel?: ModelProfile;
  onStatusChange?: (status: HotspotStatus) => void;
}

const DEFAULT_STATUS: HotspotStatus = {
  active: false,
  ready: false,
  host: "0.0.0.0",
  port: 8080,
  lanIps: ["127.0.0.1"],
  baseUrl: "http://127.0.0.1:8080/v1",
  webuiUrl: "http://127.0.0.1:8080",
  apiKeySet: false,
  backend: "cpu",
  memoryMode: "ram_cache",
  ramCacheMib: 2560,
  contextSize: 4096,
  threads: 6,
  uptimeSeconds: 0,
  rootAvailable: false,
  rootBoostActive: false,
  logs: [],
};

export function HotspotPane({ native, platform, models, selectedModel, onStatusChange }: HotspotPaneProps) {
  const launchableModels = useMemo(() => models.filter((m) => m.available && m.runtimeSupport?.launchable !== false), [models]);
  const [status, setStatus] = useState<HotspotStatus>(DEFAULT_STATUS);
  const [modelPath, setModelPath] = useState<string>(selectedModel?.path ?? launchableModels[0]?.path ?? "");
  const [port, setPort] = useState<number>(8080);
  const [apiKey, setApiKey] = useState<string>("");
  const [backend, setBackend] = useState<"cpu" | "gpu" | "npu" | "tri">("cpu");
  const [memoryMode, setMemoryMode] = useState<"ram_cache" | "mmap">("ram_cache");
  const [ramCacheMib, setRamCacheMib] = useState<number>(platform === "android" ? 2560 : 4096);
  const [contextSize, setContextSize] = useState<number>(4096);
  const [threads, setThreads] = useState<number>(platform === "android" ? 6 : 8);
  const [turboTopK, setTurboTopK] = useState<boolean>(false);
  const [rootBoost, setRootBoost] = useState<boolean>(platform === "android");
  const [specMode, setSpecMode] = useState<"off" | "mtp" | "sam">("off");
  const [busy, setBusy] = useState<boolean>(false);
  const [pocketDim, setPocketDim] = useState<boolean>(false);
  const wakeLockRef = useRef<{ release: () => Promise<void> } | null>(null);
  const [error, setError] = useState<string>();
  const [copiedKey, setCopiedKey] = useState<string>();

  useEffect(() => {
    let cancelled = false;
    const nav = navigator as Navigator & {
      wakeLock?: { request: (type: "screen") => Promise<{ release: () => Promise<void> }> };
    };
    if (pocketDim && nav.wakeLock) {
      void nav.wakeLock
        .request("screen")
        .then((sentinel) => {
          if (cancelled) {
            void sentinel.release();
          } else {
            wakeLockRef.current = sentinel;
          }
        })
        .catch(() => {
          // Wake lock optional; Root Boost keeps full clocks even if screen sleeps.
        });
    } else if (!pocketDim && wakeLockRef.current) {
      void wakeLockRef.current.release().catch(() => {});
      wakeLockRef.current = null;
    }
    return () => {
      cancelled = true;
      if (wakeLockRef.current) {
        void wakeLockRef.current.release().catch(() => {});
        wakeLockRef.current = null;
      }
    };
  }, [pocketDim]);

  useEffect(() => {
    if (!modelPath && (selectedModel?.path || launchableModels[0]?.path)) {
      setModelPath(selectedModel?.path ?? launchableModels[0]?.path ?? "");
    }
  }, [selectedModel?.path, launchableModels, modelPath]);

  const pollStatus = async () => {
    if (!native) return;
    try {
      const next = await invoke<HotspotStatus>("get_hotspot_status");
      setStatus(next);
      onStatusChange?.(next);
    } catch {
      // Ignore transient poll errors.
    }
  };

  useEffect(() => {
    void pollStatus();
    if (!native) return;
    const timer = window.setInterval(() => void pollStatus(), 2500);
    let unlisten: (() => void) | undefined;
    void listen<string>("hotspot-log", (event) => {
      setStatus((prev) => ({
        ...prev,
        logs: [...prev.logs.slice(-119), event.payload],
      }));
    }).then((fn) => {
      unlisten = fn;
    });
    return () => {
      window.clearInterval(timer);
      unlisten?.();
    };
  }, [native]);

  const startHotspot = async () => {
    if (!native || !modelPath) return;
    setBusy(true);
    setError(undefined);
    const request: HotspotStartRequest = {
      modelPath,
      port: Math.max(1024, Math.min(65535, port || 8080)),
      host: "0.0.0.0",
      apiKey: apiKey.trim() || undefined,
      backend,
      memoryMode,
      ramCacheMib: Math.max(0, ramCacheMib),
      contextSize: Math.max(512, contextSize || 4096),
      threads: Math.max(1, threads || 6),
      topK: turboTopK ? 6 : undefined,
      specMode,
      rootBoost: platform === "android" && Boolean(status.rootAvailable) && rootBoost,
    };
    try {
      const next = await invoke<HotspotStatus>("start_hotspot", { request });
      setStatus(next);
      onStatusChange?.(next);
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };

  const stopHotspot = async () => {
    if (!native) return;
    setBusy(true);
    setError(undefined);
    try {
      const next = await invoke<HotspotStatus>("stop_hotspot");
      setStatus(next);
      onStatusChange?.(next);
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };

  const copyText = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey((curr) => (curr === key ? undefined : curr)), 1600);
    } catch {
      // Clipboard may be restricted in some webviews.
    }
  };

  const curlSnippet = `curl ${status.baseUrl}/chat/completions \\\n  -H "Content-Type: application/json" \\\n${status.apiKeySet ? `  -H "Authorization: Bearer YOUR_API_KEY" \\\n` : ""}  -d '{"model":"ese","messages":[{"role":"user","content":"Hello from LAN!"}]}'`;

  const statusTone = status.ready ? "ready" : status.active ? "starting" : "offline";
  const statusLabel = status.ready
    ? "AI Hotspot Online"
    : status.active
      ? "Loading Model…"
      : "AI Hotspot Offline";

  return (
    <div className="hotspot-layout">
      <section className={`panel hotspot-hero ${statusTone}`}>
        <div className="hotspot-hero-top">
          <div className="hotspot-title-group">
            <span className={`hotspot-badge ${statusTone}`}>
              <i />
              {statusLabel}
            </span>
            <h2>{status.active ? status.modelName ?? "Serving model" : "Turn this device into a LAN AI server"}</h2>
            <p>
              {status.ready
                ? `Serving OpenAI-compatible API & WebUI on ${status.lanIps.join(", ")} · up ${status.uptimeSeconds}s`
                : status.active
                  ? "Initializing ESE streaming engine & health check…"
                  : "Bind llama-server on 0.0.0.0 so laptops, desktops, and coding agents on your Wi-Fi or Mobile Hotspot can connect."}
            </p>
          </div>
          <div className="hotspot-cta-row">
            {status.active ? (
              <>
                <button className="hotspot-stop-btn" onClick={() => void stopHotspot()} disabled={busy}>
                  <Square size={15} fill="currentColor" />
                  {busy ? "Stopping…" : "Stop Hotspot"}
                </button>
                {platform === "android" && (
                  <button
                    type="button"
                    className="hotspot-dim-btn"
                    onClick={() => setPocketDim(true)}
                    title="Fade screen to OLED black while keeping full clocks awake"
                  >
                    <Moon size={15} />
                    OLED Dim
                  </button>
                )}
              </>
            ) : (
              <button className="primary hotspot-start-btn" onClick={() => void startHotspot()} disabled={busy || !native || !modelPath}>
                <Play size={15} fill="currentColor" />
                {busy ? "Starting…" : "Start AI Hotspot"}
              </button>
            )}
          </div>
        </div>

        {(error || status.error) && (
          <div className="hotspot-error" role="alert">
            {error ?? status.error}
          </div>
        )}

        <div className="hotspot-endpoints">
          <div className="endpoint-card">
            <span className="endpoint-label"><Wifi size={14} /> OpenAI API Base URL</span>
            <div className="endpoint-value-row">
              <code>{status.baseUrl}</code>
              <button type="button" className="icon-button" onClick={() => void copyText("api", status.baseUrl)} aria-label="Copy API URL">
                {copiedKey === "api" ? <Check size={14} /> : <Copy size={14} />}
              </button>
            </div>
          </div>
          <div className="endpoint-card">
            <span className="endpoint-label"><Radio size={14} /> Browser WebUI</span>
            <div className="endpoint-value-row">
              <code>{status.webuiUrl}</code>
              <button type="button" className="icon-button" onClick={() => void copyText("web", status.webuiUrl)} aria-label="Copy WebUI URL">
                {copiedKey === "web" ? <Check size={14} /> : <Copy size={14} />}
              </button>
            </div>
          </div>
        </div>

        {status.lanIps.length > 0 && (
          <div className="hotspot-ip-chips">
            <span>Detected LAN / Hotspot IPs:</span>
            {status.lanIps.map((ip) => (
              <code key={ip}>{ip}:{status.port}</code>
            ))}
            {status.engramPath && <code className="engram-chip">Engram auto-linked</code>}
            {status.rootBoostActive && <code className="engram-chip">Root Boost active</code>}
          </div>
        )}
      </section>

      <div className="hotspot-grid">
        <section className="panel hotspot-config">
          <div className="panel-heading">
            <div>
              <h2><Cpu size={15} /> Engine &amp; Hardware Profile</h2>
              <p>Select silicon backend, UFS/RAM expert streaming, and LAN options.</p>
            </div>
          </div>

          <label className="field">
            <span>Model GGUF</span>
            <select value={modelPath} onChange={(e) => setModelPath(e.target.value)} disabled={status.active}>
              {launchableModels.length === 0 && <option value="">No models found — add a folder in Settings</option>}
              {launchableModels.map((m) => (
                <option key={m.id} value={m.path}>
                  {m.name} {m.quantization ? `(${m.quantization})` : ""}
                </option>
              ))}
            </select>
          </label>

          <div className="hotspot-backend-pills" role="radiogroup" aria-label="Silicon backend">
            {([
              ["tri", "Tri-Silicon (All)", "CPU + GPU + NPU together"],
              ["cpu", "Oryon / CPU", "i8mm SMMLA + big-core"],
              ["gpu", "Adreno / GPU", "Hybrid Vulkan + CPU"],
              ["npu", "Hexagon NPU", "QNN HTP v79 + CPU"],
            ] as const).map(([id, title, sub]) => (
              <button
                key={id}
                type="button"
                className={`backend-pill ${backend === id ? "selected" : ""}`}
                onClick={() => setBackend(id)}
                disabled={status.active}
              >
                <strong>{title}</strong>
                <small>{sub}</small>
              </button>
            ))}
          </div>

          <div className="advanced-fields">
            <label className="field">
              <span>Memory Offload Policy</span>
              <select value={memoryMode} onChange={(e) => setMemoryMode(e.target.value as "ram_cache" | "mmap")} disabled={status.active}>
                <option value="ram_cache">Bounded Expert RAM Cache (8T UFS 4.0 + LFU)</option>
                <option value="mmap">Zero-Copy MADV_RANDOM mmap (sub-9 GiB quants)</option>
              </select>
            </label>
            <label className="field">
              <span>Expert RAM Cache (MiB)</span>
              <input
                type="number"
                min={0}
                step={256}
                value={ramCacheMib}
                disabled={status.active || memoryMode === "mmap"}
                onChange={(e) => setRamCacheMib(Math.max(0, Number(e.target.value) || 0))}
              />
            </label>
          </div>

          <div className="advanced-fields">
            <label className="field">
              <span>LAN Port</span>
              <input
                type="number"
                min={1024}
                max={65535}
                value={port}
                disabled={status.active}
                onChange={(e) => setPort(Number(e.target.value) || 8080)}
              />
            </label>
            <label className="field">
              <span>Context Length</span>
              <input
                type="number"
                min={512}
                step={512}
                value={contextSize}
                disabled={status.active}
                onChange={(e) => setContextSize(Math.max(512, Number(e.target.value) || 4096))}
              />
            </label>
          </div>

          <div className="advanced-fields">
            <label className="field">
              <span>CPU Threads</span>
              <input
                type="number"
                min={1}
                max={32}
                value={threads}
                disabled={status.active}
                onChange={(e) => setThreads(Math.max(1, Number(e.target.value) || 6))}
              />
            </label>
            <label className="field">
              <span>Speculative Drafting</span>
              <select value={specMode} onChange={(e) => setSpecMode(e.target.value as "off" | "mtp" | "sam")} disabled={status.active}>
                <option value="off">Off (standard decode)</option>
                <option value="sam">SAM Suffix Automaton (0 MiB)</option>
                <option value="mtp">MTP Draft Head (n_max=2)</option>
              </select>
            </label>
          </div>

          <label className="field">
            <span><KeyRound size={12} /> Optional Bearer API Key (for shared Wi-Fi)</span>
            <input
              type="password"
              value={apiKey}
              disabled={status.active}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="Leave blank for open local LAN access"
            />
          </label>

          <label className="hotspot-toggle-row">
            <input
              type="checkbox"
              checked={turboTopK}
              disabled={status.active}
              onChange={(e) => setTurboTopK(e.target.checked)}
            />
            <span>
              <strong><Zap size={13} /> Turbo Top-K=6 (EMNLP Eq. 4)</strong>
              <small>Cuts MoE expert reads &amp; compute by 25% with norm-compensated routing.</small>
            </span>
          </label>

          {platform === "android" && (
            <label className="hotspot-toggle-row">
              <input
                type="checkbox"
                checked={rootBoost && Boolean(status.rootAvailable)}
                disabled={status.active || !status.rootAvailable}
                onChange={(e) => setRootBoost(e.target.checked)}
              />
              <span>
                <strong><Shield size={13} /> Root Performance Boost {status.rootAvailable ? "(KernelSU / su detected)" : "(Rootless mode)"}</strong>
                <small>
                  {status.rootAvailable
                    ? "Shields llama-server from lmkd OOM kills, enables RT UFS I/O, and locks Oryon performance governor while serving (auto-restored on stop)."
                    : "Optional: grant su/KernelSU access for OOM shielding & governor lock. Works fully rootless otherwise."}
                </small>
              </span>
            </label>
          )}
        </section>

        <section className="panel hotspot-connect">
          <div className="panel-heading">
            <div>
              <h2><Shield size={15} /> Quick Connect &amp; Live Log</h2>
              <p>Test from any laptop or terminal on the same Wi-Fi / Mobile Hotspot.</p>
            </div>
            <button type="button" className="icon-button" onClick={() => void pollStatus()} aria-label="Refresh hotspot status">
              <RefreshCw size={14} />
            </button>
          </div>

          <div className="hotspot-curl-box">
            <div className="hotspot-curl-head">
              <span><Terminal size={12} /> cURL test</span>
              <button type="button" onClick={() => void copyText("curl", curlSnippet)}>
                {copiedKey === "curl" ? <><Check size={12} /> Copied</> : <><Copy size={12} /> Copy</>}
              </button>
            </div>
            <pre>{curlSnippet}</pre>
          </div>

          <div className="hotspot-logs" aria-live="polite">
            {status.logs.length > 0 ? (
              status.logs.map((line, i) => <div key={i}>{line}</div>)
            ) : (
              <div className="hotspot-logs-empty">Start AI Hotspot to stream live llama-server logs here.</div>
            )}
          </div>
        </section>
      </div>

      {pocketDim && (
        <div
          className="hotspot-oled-dim"
          role="dialog"
          aria-label="OLED Pocket Mode"
          onDoubleClick={() => setPocketDim(false)}
          onClick={() => setPocketDim(false)}
        >
          <div className="hotspot-oled-dim-inner">
            <span className="hotspot-oled-dot" />
            <strong>ESE AI Hotspot Running</strong>
            <code>{status.baseUrl}</code>
            <small>
              {status.rootBoostActive ? "Root Boost · 4.47 GHz lock active" : "Screen Wake Lock active"} · up {status.uptimeSeconds}s
            </small>
            <span>Tap anywhere to wake screen</span>
          </div>
        </div>
      )}
    </div>
  );
}
