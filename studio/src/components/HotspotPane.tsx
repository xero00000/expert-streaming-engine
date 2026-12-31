import { useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { Bookmark, Check, Copy, Cpu, ExternalLink, KeyRound, Moon, Play, Radio, RefreshCw, Shield, ShieldAlert, Smartphone, Sparkles, Square, Terminal, Trash2, Wifi, Zap } from "lucide-react";
import {
  defaultHotspotBackend,
  defaultHotspotKvCacheType,
  defaultHotspotThreads,
  getHotspotBackendOptions,
  getHotspotKvOptions,
  normalizeHotspotBackend,
  normalizeHotspotKvCacheType,
} from "../platform-ui";
import type { HotspotBackend, HotspotKvCacheType, HotspotModelProfile, HotspotStartRequest, HotspotStatus, LanRemoteStatus, ModelProfile } from "../types";

interface HotspotPaneProps {
  native: boolean;
  platform: string;
  models: ModelProfile[];
  selectedModel?: ModelProfile;
  onStatusChange?: (status: HotspotStatus) => void;
}

function createDefaultStatus(platform: string, defaultThreads: number): HotspotStatus {
  return {
    active: false,
    ready: false,
    host: "0.0.0.0",
    port: 8080,
    lanIps: ["127.0.0.1"],
    baseUrl: "http://127.0.0.1:8080/v1",
    webuiUrl: "http://127.0.0.1:8080",
    apiKeySet: false,
    backend: defaultHotspotBackend(platform),
    memoryMode: "mmap",
    ramCacheMib: platform === "android" ? 2560 : 4096,
    contextSize: 4096,
    threads: defaultThreads,
    uptimeSeconds: 0,
    rootAvailable: false,
    rootBoostActive: false,
    hermesMobileInstalled: false,
    logs: [],
  };
}

export function HotspotPane({ native, platform, models, selectedModel, onStatusChange }: HotspotPaneProps) {
  const isAndroid = platform === "android";
  const isWindows = platform === "windows";
  const defaultThreads = useMemo(
    () => defaultHotspotThreads(platform, globalThis.navigator?.hardwareConcurrency),
    [platform],
  );
  const backendOptions = useMemo(() => getHotspotBackendOptions(platform), [platform]);
  const kvOptions = useMemo(() => getHotspotKvOptions(platform), [platform]);
  const launchableModels = useMemo(() => models.filter((m) => m.available && m.runtimeSupport?.launchable !== false), [models]);
  const [status, setStatus] = useState<HotspotStatus>(() => createDefaultStatus(platform, defaultThreads));
  const [modelPath, setModelPath] = useState<string>(selectedModel?.path ?? launchableModels[0]?.path ?? "");
  const [port, setPort] = useState<number>(8080);
  const [apiKey, setApiKey] = useState<string>("");
  const [backend, setBackend] = useState<HotspotBackend>(() => defaultHotspotBackend(platform));
  const [memoryMode, setMemoryMode] = useState<"ram_cache" | "mmap">("mmap");
  const [ramCacheMib, setRamCacheMib] = useState<number>(isAndroid ? 2560 : 4096);
  const [contextSize, setContextSize] = useState<number>(isAndroid ? 8192 : 4096);
  const [threads, setThreads] = useState<number>(defaultThreads);
  const [kvCacheType, setKvCacheType] = useState<HotspotKvCacheType>(() => defaultHotspotKvCacheType(platform));
  const [flashKvPrefix, setFlashKvPrefix] = useState<boolean>(true);
  const [turboTopK, setTurboTopK] = useState<boolean>(isAndroid);
  const [smartExpertReduction, setSmartExpertReduction] = useState<boolean>(isAndroid);
  const [rootBoost, setRootBoost] = useState<boolean>(isAndroid);
  const [trimBackgroundApps, setTrimBackgroundApps] = useState<boolean>(false);
  const [specMode, setSpecMode] = useState<"off" | "mtp" | "sam">("off");
  const [savedProfiles, setSavedProfiles] = useState<HotspotModelProfile[]>([]);
  const [profileNotice, setProfileNotice] = useState<string>();
  const [hermesNotice, setHermesNotice] = useState<string>();
  const [busy, setBusy] = useState<boolean>(false);
  const [pocketDim, setPocketDim] = useState<boolean>(false);
  const wakeLockRef = useRef<{ release: () => Promise<void> } | null>(null);
  const [error, setError] = useState<string>();
  const [copiedKey, setCopiedKey] = useState<string>();
  const [remoteAgentEnabled, setRemoteAgentEnabled] = useState<boolean>(() => !isAndroid);
  const [remoteControlPort, setRemoteControlPort] = useState<number>(8765);
  const [lanRemoteStatus, setLanRemoteStatus] = useState<LanRemoteStatus>(() => ({
    active: false,
    host: "0.0.0.0",
    port: 8765,
    lanIps: ["127.0.0.1"],
    controlUrl: "http://127.0.0.1:8765",
    pairingPin: "------",
    pairingCode: "ese-lan://pair?host=127.0.0.1&port=8765&pin=------",
    pairedClients: [],
    pairedCount: 0,
    apiKeyLinked: false,
    pcName: "Desktop PC",
  }));
  const [remoteBusy, setRemoteBusy] = useState<boolean>(false);
  const [remoteError, setRemoteError] = useState<string>();

  useEffect(() => {
    if (status.active) return;
    setBackend((curr) => normalizeHotspotBackend(platform, curr));
    setKvCacheType((curr) => normalizeHotspotKvCacheType(platform, curr));
  }, [platform, status.active]);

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

  const applySavedProfile = (p: HotspotModelProfile) => {
    setBackend(normalizeHotspotBackend(platform, p.backend));
    setMemoryMode(p.memoryMode);
    setRamCacheMib(p.ramCacheMib);
    setContextSize(p.contextSize);
    setThreads(p.threads);
    setKvCacheType(normalizeHotspotKvCacheType(platform, p.kvCacheType));
    setFlashKvPrefix(p.flashKvPrefix);
    setTurboTopK(p.topK === 6);
    setSmartExpertReduction(p.smartExpertReduction);
    setSpecMode(p.specMode);
    setRootBoost(isAndroid ? p.rootBoost : false);
    setTrimBackgroundApps(isAndroid ? p.trimBackgroundApps : false);
    setPort(p.port);
  };

  const handleModelChange = (nextPath: string, profilesList: HotspotModelProfile[] = savedProfiles) => {
    setModelPath(nextPath);
    const existing = profilesList.find((p) => p.modelPath === nextPath);
    if (existing) {
      applySavedProfile(existing);
      setProfileNotice(`Loaded saved profile for ${existing.label}`);
      window.setTimeout(() => setProfileNotice(undefined), 2400);
      return;
    }
    // Smart architecture defaults for first-time unsaved models.
    const lower = nextPath.toLowerCase();
    if (lower.includes("qwen4")) {
      setBackend(defaultHotspotBackend(platform));
      setKvCacheType(defaultHotspotKvCacheType(platform));
      setSpecMode("mtp");
      setSmartExpertReduction(isAndroid);
      setFlashKvPrefix(true);
    } else if (lower.includes("gemma")) {
      if (isAndroid) {
        // Gemma-4 uses tied token_embd + 256/512 head dims where fused iqk q4_0 KV
        // beats TurboKV by >2x on ARM64 and FlashKV caches full 16-token prefixes.
        setBackend("cpu");
        setKvCacheType("q4_0");
      } else {
        setBackend("auto");
        setKvCacheType("turbo4_0");
      }
      setSpecMode("off");
      setSmartExpertReduction(isAndroid);
      setFlashKvPrefix(true);
    } else {
      setSpecMode("off");
    }
  };

  const buildCurrentProfile = (): HotspotModelProfile => {
    const matched = launchableModels.find((m) => m.path === modelPath);
    const fallbackName = modelPath.split(/[\\/]/).pop()?.replace(/\.gguf$/i, "") || "Saved Model";
    return {
      modelPath,
      label: matched?.name || fallbackName,
      backend,
      memoryMode,
      ramCacheMib: Math.max(0, ramCacheMib),
      contextSize: Math.max(512, contextSize || 8192),
      threads: Math.max(1, threads || defaultThreads),
      kvCacheType,
      flashKvPrefix,
      topK: turboTopK ? 6 : undefined,
      smartExpertReduction,
      specMode,
      rootBoost,
      trimBackgroundApps,
      port: Math.max(1024, Math.min(65535, port || 8080)),
    };
  };

  const saveCurrentProfile = async () => {
    if (!native || !modelPath) return;
    try {
      const next = await invoke<HotspotModelProfile[]>("save_hotspot_profile", {
        profile: buildCurrentProfile(),
      });
      setSavedProfiles(next);
      setProfileNotice("Profile saved — auto-loads whenever you select this model.");
      window.setTimeout(() => setProfileNotice(undefined), 2600);
    } catch (err) {
      setError(String(err));
    }
  };

  const deleteCurrentProfile = async (pathToDelete: string) => {
    if (!native || !pathToDelete) return;
    try {
      const next = await invoke<HotspotModelProfile[]>("delete_hotspot_profile", {
        modelPath: pathToDelete,
      });
      setSavedProfiles(next);
      setProfileNotice("Saved profile removed.");
      window.setTimeout(() => setProfileNotice(undefined), 2200);
    } catch (err) {
      setError(String(err));
    }
  };

  useEffect(() => {
    if (!native) return;
    void invoke<HotspotModelProfile[]>("list_hotspot_profiles")
      .then((list) => {
        setSavedProfiles(list);
        const target = modelPath || selectedModel?.path || launchableModels[0]?.path || "";
        if (target) {
          handleModelChange(target, list);
        }
      })
      .catch(() => {});
  }, [native]);

  useEffect(() => {
    if (!modelPath && (selectedModel?.path || launchableModels[0]?.path)) {
      handleModelChange(selectedModel?.path ?? launchableModels[0]?.path ?? "");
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
    if (!isAndroid) {
      try {
        const remoteNext = await invoke<LanRemoteStatus>("get_lan_remote_status");
        setLanRemoteStatus(remoteNext);
      } catch {
        // Ignore transient poll errors.
      }
    }
  };

  const startRemoteControl = async () => {
    if (!native || isAndroid) return;
    setRemoteBusy(true);
    setRemoteError(undefined);
    try {
      const next = await invoke<LanRemoteStatus>("start_lan_remote", {
        request: {
          port: Math.max(1024, Math.min(65535, remoteControlPort || 8765)),
          host: "0.0.0.0",
          apiKey: apiKey.trim() || undefined,
        },
      });
      setLanRemoteStatus(next);
      setRemoteAgentEnabled(true);
    } catch (err) {
      setRemoteError(String(err));
    } finally {
      setRemoteBusy(false);
    }
  };

  const stopRemoteControl = async () => {
    if (!native || isAndroid) return;
    setRemoteBusy(true);
    setRemoteError(undefined);
    try {
      const next = await invoke<LanRemoteStatus>("stop_lan_remote");
      setLanRemoteStatus(next);
    } catch (err) {
      setRemoteError(String(err));
    } finally {
      setRemoteBusy(false);
    }
  };

  const rotateRemotePin = async () => {
    if (!native || isAndroid) return;
    try {
      const next = await invoke<LanRemoteStatus>("rotate_lan_remote_pin");
      setLanRemoteStatus(next);
    } catch (err) {
      setRemoteError(String(err));
    }
  };

  const revokeRemoteClients = async () => {
    if (!native || isAndroid) return;
    try {
      const next = await invoke<LanRemoteStatus>("revoke_lan_remote_clients");
      setLanRemoteStatus(next);
    } catch (err) {
      setRemoteError(String(err));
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
      contextSize: Math.max(512, contextSize || 8192),
      threads: Math.max(1, threads || defaultThreads),
      topK: turboTopK ? 6 : undefined,
      kvCacheType,
      flashKvPrefix,
      smartExpertReduction,
      specMode,
      rootBoost: isAndroid && Boolean(status.rootAvailable) && rootBoost,
      trimBackgroundApps: isAndroid && Boolean(status.rootAvailable) && rootBoost && trimBackgroundApps,
      remoteAgentEnabled: !isAndroid && remoteAgentEnabled,
      remoteControlPort: Math.max(1024, Math.min(65535, remoteControlPort || 8765)),
    };
    try {
      const next = await invoke<HotspotStatus>("start_hotspot", { request });
      setStatus(next);
      onStatusChange?.(next);
      if (!isAndroid && remoteAgentEnabled) {
        void invoke<LanRemoteStatus>("get_lan_remote_status")
          .then(setLanRemoteStatus)
          .catch(() => {});
      }
      // Auto-persist updates if this model already has a saved profile.
      if (savedProfiles.some((p) => p.modelPath === modelPath)) {
        void invoke<HotspotModelProfile[]>("save_hotspot_profile", {
          profile: buildCurrentProfile(),
        })
          .then(setSavedProfiles)
          .catch(() => {});
      }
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

  const localLoopbackUrl = `http://127.0.0.1:${status.port}/v1`;
  const activeModelId = status.modelName ?? "ese-local";
  const hermesConfigSnippet = `# 1) Point Hermes Agent (~/.hermes/config.yaml) at this ESE Hotspot:\nmodel:\n  provider: custom\n  base_url: ${status.baseUrl}\n  default: ${activeModelId}\n  api_key: ${status.apiKeySet ? "YOUR_API_KEY" : "ese-local"}\n# 2) Start the Hermes Gateway on your host, then connect Hermes Mobile to port 9120:\n# hermes serve --port 9120`;
  const desktopQuickConnectSnippet = [
    "# OpenAI-compatible clients (ese agent, Cursor, Cline, Open WebUI):",
    `OPENAI_BASE_URL=${status.baseUrl}`,
    `OPENAI_API_KEY=${status.apiKeySet ? "YOUR_API_KEY" : "ese-local"}`,
    `OPENAI_MODEL=${activeModelId}`,
    "",
    "# Hermes Agent (~/.hermes/config.yaml):",
    "model:",
    "  provider: custom",
    `  base_url: ${status.baseUrl}`,
    `  default: ${activeModelId}`,
    `  api_key: ${status.apiKeySet ? "YOUR_API_KEY" : "ese-local"}`,
  ].join("\n");

  const openHermesMobile = async () => {
    if (!native) return;
    setHermesNotice(undefined);
    await copyText("hermes-url", localLoopbackUrl);
    try {
      const msg = await invoke<string>("launch_hermes_mobile");
      setHermesNotice(`${msg} — ${localLoopbackUrl} copied to clipboard!`);
    } catch (err) {
      setHermesNotice(`${String(err)} (${localLoopbackUrl} copied!)`);
    }
  };

  const curlSnippet = `curl ${status.baseUrl}/chat/completions \\\n  -H "Content-Type: application/json" \\\n${status.apiKeySet ? `  -H "Authorization: Bearer YOUR_API_KEY" \\\n` : ""}  -d '{"model":"ese","messages":[{"role":"user","content":"Hello from LAN!"}]}'`;

  const formatProfileKvLabel = (kv: HotspotKvCacheType) => {
    if (kv === "turbo3_tcq") return isAndroid ? "TurboKV" : "TurboKV 3-bit";
    if (kv === "turbo4_0") return "TurboKV 4-bit";
    if (kv === "bc5_tmu") return "BC5 TMU";
    return kv.toUpperCase();
  };

  const statusTone = status.ready ? "ready" : status.active ? "starting" : "offline";
  const statusLabel = status.ready
    ? (isAndroid ? "AI Hotspot Online" : "LAN Server Online")
    : status.active
      ? "Loading Model…"
      : (isAndroid ? "AI Hotspot Offline" : "LAN Server Offline");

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
                  : isAndroid
                    ? "Bind llama-server on 0.0.0.0 so laptops, desktops, and coding agents on your Wi-Fi or Mobile Hotspot can connect."
                    : "Bind llama-server on 0.0.0.0 so laptops, desktops, and coding agents on your local network can connect."}
            </p>
          </div>
          <div className="hotspot-cta-row">
            {status.active ? (
              <>
                <button className="hotspot-stop-btn" onClick={() => void stopHotspot()} disabled={busy}>
                  <Square size={15} fill="currentColor" />
                  {busy ? "Stopping…" : isAndroid ? "Stop Hotspot" : "Stop LAN Server"}
                </button>
                {isAndroid && (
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
                {busy ? "Starting…" : isAndroid ? "Start AI Hotspot" : "Start LAN Server"}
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
            <span>{isAndroid ? "Detected LAN / Hotspot IPs:" : "Detected LAN IPs:"}</span>
            {status.lanIps.map((ip) => (
              <code key={ip}>{ip}:{status.port}</code>
            ))}
            {status.engramPath && <code className="engram-chip">Engram auto-linked</code>}
            {isAndroid && status.rootBoostActive && <code className="engram-chip">Root Boost active</code>}
          </div>
        )}
      </section>

      <div className="hotspot-grid">
        <section className="panel hotspot-config">
          <div className="panel-heading">
            <div>
              <h2><Cpu size={15} /> Engine &amp; Hardware Profile</h2>
              <p>
                {isAndroid
                  ? "Select silicon backend, UFS/RAM expert streaming, and LAN options."
                  : "Select compute backend, RAM/SSD expert streaming, and LAN options."}
              </p>
            </div>
          </div>

          <label className="field">
            <span>Model GGUF</span>
            <select value={modelPath} onChange={(e) => handleModelChange(e.target.value)} disabled={status.active}>
              {launchableModels.length === 0 && <option value="">No models found — add a folder in Settings</option>}
              {launchableModels.map((m) => (
                <option key={m.id} value={m.path}>
                  {savedProfiles.some((p) => p.modelPath === m.path) ? "★ " : ""}
                  {m.name} {m.quantization ? `(${m.quantization})` : ""}
                </option>
              ))}
            </select>
          </label>

          <div className="hotspot-profiles-bar">
            <div className="hotspot-profiles-actions">
              <button
                type="button"
                className="profile-save-btn"
                onClick={() => void saveCurrentProfile()}
                disabled={!native || !modelPath}
              >
                <Bookmark size={12} />{" "}
                {savedProfiles.some((p) => p.modelPath === modelPath) ? "Update Saved Profile" : "Save Model Profile"}
              </button>
              {savedProfiles.some((p) => p.modelPath === modelPath) && (
                <button
                  type="button"
                  className="profile-del-btn"
                  onClick={() => void deleteCurrentProfile(modelPath)}
                  disabled={status.active}
                  aria-label="Delete saved profile for selected model"
                >
                  <Trash2 size={12} />
                </button>
              )}
            </div>
            {savedProfiles.length > 0 && (
              <div className="hotspot-profile-chips">
                {savedProfiles.map((p) => (
                  <button
                    key={p.modelPath}
                    type="button"
                    className={`profile-chip ${p.modelPath === modelPath ? "active" : ""}`}
                    onClick={() => handleModelChange(p.modelPath)}
                    disabled={status.active}
                  >
                    ★ {p.label} · {formatProfileKvLabel(normalizeHotspotKvCacheType(platform, p.kvCacheType))}
                    {p.smartExpertReduction ? " · SER" : ""}
                  </button>
                ))}
              </div>
            )}
            {profileNotice && <div className="hotspot-profile-notice">{profileNotice}</div>}
          </div>

          <div className="hotspot-backend-pills" role="radiogroup" aria-label={isAndroid ? "Silicon backend" : "Compute backend"}>
            {backendOptions.map(({ id, title, subtitle }) => (
              <button
                key={id}
                type="button"
                className={`backend-pill ${backend === id ? "selected" : ""}`}
                onClick={() => setBackend(id)}
                disabled={status.active}
              >
                <strong>{title}</strong>
                <small>{subtitle}</small>
              </button>
            ))}
          </div>

          <div className="advanced-fields">
            <label className="field">
              <span>Memory Offload Policy</span>
              <select value={memoryMode} onChange={(e) => setMemoryMode(e.target.value as "ram_cache" | "mmap")} disabled={status.active}>
                {isAndroid ? (
                  <>
                    <option value="mmap">Fast Anon-Dense + Batch MADV_WILLNEED (Recommended)</option>
                    <option value="ram_cache">Hard-Capped Expert RAM Cache (8T UFS 4.0 + LFU)</option>
                  </>
                ) : (
                  <>
                    <option value="mmap">Fast Memory-Mapped Streaming (Recommended)</option>
                    <option value="ram_cache">Hard-Capped Expert RAM Cache (SSD + LFU)</option>
                  </>
                )}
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
            <label className="field">
              <span>KV Cache Compression</span>
              <select
                value={kvCacheType}
                onChange={(e) => setKvCacheType(e.target.value as HotspotKvCacheType)}
                disabled={status.active}
              >
                {kvOptions.map((opt) => (
                  <option key={opt.value} value={opt.value}>{opt.label}</option>
                ))}
              </select>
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
                onChange={(e) => setThreads(Math.max(1, Number(e.target.value) || defaultThreads))}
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
              checked={flashKvPrefix}
              disabled={status.active}
              onChange={(e) => setFlashKvPrefix(e.target.checked)}
            />
            <span>
              <strong>
                <Sparkles size={13} />{" "}
                {isAndroid
                  ? "FlashKV UFS 4.0 Prefix Cache (io_uring + HW CRC32C)"
                  : "FlashKV SSD Prefix Cache"}
              </strong>
              <small>
                {isAndroid
                  ? "Persists KV prefix pages to storage across turns & restarts (0.06 ms save)."
                  : isWindows || platform === "macos"
                    ? "Persists KV prefix pages to local SSD across turns & restarts."
                    : "Persists KV prefix pages to local SSD / NVMe across turns & restarts."}
              </small>
            </span>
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

          <label className="hotspot-toggle-row">
            <input
              type="checkbox"
              checked={smartExpertReduction}
              disabled={status.active}
              onChange={(e) => setSmartExpertReduction(e.target.checked)}
            />
            <span>
              <strong><Zap size={13} /> Dynamic Smart Expert Reduction (-ser 4,0.15)</strong>
              <small>Prunes low-confidence trailing experts on easy tokens (+37–56% decode speedup).</small>
            </span>
          </label>

          {!isAndroid && (
            <label className="hotspot-toggle-row">
              <input
                type="checkbox"
                checked={remoteAgentEnabled}
                onChange={(e) => setRemoteAgentEnabled(e.target.checked)}
              />
              <span>
                <strong><Smartphone size={13} /> Remote Agent Control over LAN</strong>
                <small>
                  Auto-start the PIN-authenticated Remote Agent Control API (port {remoteControlPort}) when LAN Server starts so paired phones &amp; laptops can drive ESE Agent &amp; Swarm.
                </small>
              </span>
            </label>
          )}

          {isAndroid && (
            <>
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
                      ? "Bypasses Android /dev/fuse -> direct kernel F2FS, shields from lmkd OOM kills, enables RT UFS I/O, unlocks 4.47 / 3.53 GHz thermal-smart WALT ceilings, and auto-restores on stop."
                      : "Optional: grant su/KernelSU access for Direct F2FS & OOM shielding. Works fully rootless otherwise."}
                  </small>
                </span>
              </label>

              {status.rootAvailable && rootBoost && (
                <label className="hotspot-toggle-row">
                  <input
                    type="checkbox"
                    checked={trimBackgroundApps}
                    disabled={status.active}
                    onChange={(e) => setTrimBackgroundApps(e.target.checked)}
                  />
                  <span>
                    <strong><Zap size={13} /> Free Background RAM (Trim Cached Apps)</strong>
                    <small>Runs Android&apos;s safe <code>am kill-all</code> before model load to reclaim 2–3 GiB for hot MoE experts on 12 GB devices.</small>
                  </span>
                </label>
              )}
            </>
          )}
        </section>

        <section className="panel hotspot-connect">
          <div className="panel-heading">
            <div>
              <h2><Shield size={15} /> Quick Connect &amp; Live Log</h2>
              <p>
                {isAndroid
                  ? "Test from any laptop or terminal on the same Wi-Fi / Mobile Hotspot."
                  : "Connect coding agents, Open WebUI, or any OpenAI-compatible client on your local network."}
              </p>
            </div>
            <button type="button" className="icon-button" onClick={() => void pollStatus()} aria-label={isAndroid ? "Refresh hotspot status" : "Refresh LAN server status"}>
              <RefreshCw size={14} />
            </button>
          </div>

          {isAndroid ? (
            <div className="hotspot-curl-box hotspot-hermes-box">
              <div className="hotspot-curl-head">
                <span>
                  <Sparkles size={12} /> Hermes Mobile Quick-Connect{" "}
                  {status.hermesMobileInstalled && <strong className="hermes-installed-pill">Installed ✓</strong>}
                </span>
                <div className="hotspot-hermes-actions">
                  <button type="button" onClick={() => void copyText("hermes-cfg", hermesConfigSnippet)}>
                    {copiedKey === "hermes-cfg" ? <><Check size={12} /> Config</> : <><Copy size={12} /> Config</>}
                  </button>
                  <button type="button" className="hermes-open-btn" onClick={() => void openHermesMobile()}>
                    <ExternalLink size={12} /> Open Hermes
                  </button>
                </div>
              </div>
              <p className="hotspot-hermes-guide">
                <strong>Hermes Mobile</strong> connects to a <strong>Hermes Agent Gateway</strong> (<code>:9120</code>), not directly to an OpenAI <code>/v1</code> server.
                Point your Hermes Agent model provider at <code>{status.baseUrl}</code> (tap <strong>Config</strong>), run <code>hermes serve --port 9120</code>, and connect Hermes Mobile to that gateway. For direct on-device chat without a gateway, use ESE Studio Chat or <code>{localLoopbackUrl}</code>.
              </p>
              {hermesNotice && <div className="hotspot-hermes-notice">{hermesNotice}</div>}
            </div>
          ) : (
            <>
              <div className={`hotspot-curl-box lan-remote-card ${lanRemoteStatus.active ? "live" : ""}`}>
                <div className="hotspot-curl-head">
                  <span>
                    <Smartphone size={12} /> <strong>Remote Agent Control</strong>{" "}
                    <span className={`lan-remote-pill ${lanRemoteStatus.active ? "online" : "offline"}`}>
                      <i />
                      {lanRemoteStatus.active ? "Paired LAN API Live" : "Standby"}
                    </span>
                  </span>
                  <div className="hotspot-hermes-actions">
                    {lanRemoteStatus.active ? (
                      <button
                        type="button"
                        className="lan-remote-stop-btn"
                        onClick={() => void stopRemoteControl()}
                        disabled={remoteBusy || !native}
                      >
                        <Square size={11} fill="currentColor" /> Disable
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="primary"
                        onClick={() => void startRemoteControl()}
                        disabled={remoteBusy || !native}
                      >
                        <Play size={11} fill="currentColor" /> Enable Remote Control
                      </button>
                    )}
                  </div>
                </div>

                <div className="lan-remote-body">
                  <p className="hotspot-hermes-guide">
                    Pair your phone or companion device over LAN to dispatch <strong>ESE Agent &amp; Swarm</strong> tasks, stream live thoughts/tool diffs, approve writes, and inspect live PC GPU telemetry. Works with both LAN Server and Models tab servers.
                  </p>

                  {remoteError && (
                    <div className="hotspot-error" role="alert">
                      {remoteError}
                    </div>
                  )}

                  <div className="lan-remote-pair-grid">
                    <div className="lan-remote-pin-box">
                      <small>6-Digit Pairing PIN</small>
                      <div className="lan-remote-pin-row">
                        <strong className="lan-remote-pin-digits">
                          {lanRemoteStatus.pairingPin.length === 6
                            ? `${lanRemoteStatus.pairingPin.slice(0, 3)} ${lanRemoteStatus.pairingPin.slice(3)}`
                            : lanRemoteStatus.pairingPin}
                        </strong>
                        <button
                          type="button"
                          onClick={() => void copyText("lan-pin", lanRemoteStatus.pairingPin)}
                          disabled={!lanRemoteStatus.active}
                        >
                          {copiedKey === "lan-pin" ? <Check size={12} /> : <Copy size={12} />}
                        </button>
                        <button
                          type="button"
                          onClick={() => void rotateRemotePin()}
                          disabled={!native}
                          title="Generate a new 6-digit pairing PIN"
                        >
                          <RefreshCw size={12} /> Rotate PIN
                        </button>
                      </div>
                    </div>

                    <div className="lan-remote-port-box">
                      <small>Control Endpoint (Port)</small>
                      <div className="lan-remote-endpoint-row">
                        <input
                          type="number"
                          min={1024}
                          max={65535}
                          value={remoteControlPort}
                          disabled={lanRemoteStatus.active}
                          onChange={(e) => setRemoteControlPort(Number(e.target.value) || 8765)}
                          aria-label="Remote Agent Control port"
                        />
                        <code title={lanRemoteStatus.controlUrl}>{lanRemoteStatus.controlUrl}</code>
                        <button
                          type="button"
                          onClick={() => void copyText("lan-ctrl", lanRemoteStatus.controlUrl)}
                          aria-label="Copy Remote Control URL"
                        >
                          {copiedKey === "lan-ctrl" ? <Check size={12} /> : <Copy size={12} />}
                        </button>
                      </div>
                    </div>
                  </div>

                  <div className="lan-remote-code-row">
                    <code title={lanRemoteStatus.pairingCode}>{lanRemoteStatus.pairingCode}</code>
                    <button
                      type="button"
                      onClick={() => void copyText("lan-pair-code", lanRemoteStatus.pairingCode)}
                    >
                      {copiedKey === "lan-pair-code" ? <><Check size={12} /> Copied</> : <><Copy size={12} /> Copy Pairing Code</>}
                    </button>
                  </div>

                  <div className="lan-remote-clients-row">
                    <span>
                      Paired devices: <strong>{lanRemoteStatus.pairedCount}</strong>
                      {lanRemoteStatus.pairedClients.length > 0 && (
                        <> ({lanRemoteStatus.pairedClients.map((c) => `${c.deviceName} · ${c.remoteIp}`).join(", ")})</>
                      )}
                    </span>
                    {lanRemoteStatus.pairedCount > 0 && (
                      <button
                        type="button"
                        className="lan-remote-revoke-btn"
                        onClick={() => void revokeRemoteClients()}
                        disabled={!native}
                      >
                        Revoke All
                      </button>
                    )}
                  </div>

                  <div className="lan-remote-security-note">
                    <ShieldAlert size={14} />
                    <span>
                      <strong>LAN Security Notice:</strong> Only pair trusted devices on your local network. Paired clients can run ESE Agent tasks on this PC under your configured tool approval policy (defaults to Ask on Writes). Revoke paired devices anytime to invalidate tokens immediately.
                    </span>
                  </div>
                </div>
              </div>

              <div className="hotspot-curl-box hotspot-hermes-box">
                <div className="hotspot-curl-head">
                  <span>
                    <Sparkles size={12} /> OpenAI API / Coding Agent Quick-Connect
                  </span>
                  <div className="hotspot-hermes-actions">
                    <button type="button" onClick={() => void copyText("agent-cfg", desktopQuickConnectSnippet)}>
                      {copiedKey === "agent-cfg" ? <><Check size={12} /> Copied</> : <><Copy size={12} /> Copy</>}
                    </button>
                  </div>
                </div>
                <p className="hotspot-hermes-guide">
                  Point <strong>ese agent</strong>, <strong>Cursor</strong>, <strong>Cline</strong>, <strong>Open WebUI</strong>, or <strong>Hermes Agent</strong> at <code>{status.baseUrl}</code> — click <strong>Copy</strong> for ready-to-use environment variables and YAML config.
                </p>
                <pre>{desktopQuickConnectSnippet}</pre>
              </div>
            </>
          )}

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
              <div className="hotspot-logs-empty">
                {isAndroid
                  ? "Start AI Hotspot to stream live llama-server logs here."
                  : "Start LAN Server to stream live llama-server logs here."}
              </div>
            )}
          </div>
        </section>
      </div>

      {isAndroid && pocketDim && (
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
