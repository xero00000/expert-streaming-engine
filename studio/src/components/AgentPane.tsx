import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
  AlertTriangle,
  Bot,
  Brain,
  Check,
  CheckCircle2,
  ChevronRight,
  Cpu,
  FileCode2,
  FolderOpen,
  GitBranch,
  Globe,
  KeyRound,
  Layers,
  Loader2,
  MessageSquare,
  Network,
  Play,
  RefreshCw,
  RotateCcw,
  Search,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  StopCircle,
  Terminal,
  Trash2,
  User,
  Users,
  Wifi,
  X,
  XCircle,
} from "lucide-react";
import { formatDisplayPath } from "../platform-ui";
import type {
  AgentApprovalMode,
  AgentBridgeEvent,
  AgentConfigureRequest,
  AgentConnectionSource,
  AgentMemoryItem,
  AgentMode,
  AgentSwarmState,
  AgentToolCallEntry,
  ChatStatus,
  HotspotStatus,
  RemoteProbeResult,
} from "../types";

export interface AgentPaneProps {
  native: boolean;
  platform: string;
  chatStatus: ChatStatus;
  hotspotStatus?: HotspotStatus;
  onNavigateToModels?: () => void;
  onNavigateToLanServer?: () => void;
}

interface AgentTurnMessage {
  id: string;
  role: "user" | "assistant";
  mode?: AgentMode;
  content: string;
  reasoning: string;
  tools: AgentToolCallEntry[];
  tokens?: number;
  tokPerSec?: number;
  elapsedS?: number;
  cancelled?: boolean;
  error?: string;
}

const STORAGE_KEYS = {
  source: "ese-agent-connection-source",
  remoteUrl: "ese-agent-remote-url",
  remoteModel: "ese-agent-remote-model",
  mode: "ese-agent-mode",
  approval: "ese-agent-approval",
  workspace: "ese-agent-workspace",
  swarmWorkers: "ese-agent-swarm-workers",
} as const;

const STARTER_CHIPS: ReadonlyArray<{ label: string; prompt: string; mode?: AgentMode }> = [
  {
    label: "Inspect this repo & summarize architecture",
    prompt: "Inspect this repository and summarize its architecture, entry points, and build/test commands.",
  },
  {
    label: "Run tests & fix failures",
    prompt: "Run the project test suite, diagnose any failures, and apply minimal verified fixes.",
    mode: "agent",
  },
  {
    label: "Swarm: audit performance hotspots",
    prompt: "Audit performance hotspots across this repository and propose verified optimizations.",
    mode: "swarm",
  },
];

function readStorage(key: string, fallback: string): string {
  try {
    return globalThis.localStorage?.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}

function writeStorage(key: string, value: string): void {
  try {
    globalThis.localStorage?.setItem(key, value);
  } catch {
    // Ignore storage quota or SSR errors
  }
}

function nextId(prefix: string): string {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return `${prefix}-${globalThis.crypto.randomUUID().slice(0, 8)}`;
  }
  return `${prefix}-${Math.random().toString(36).slice(2, 10)}`;
}

function summarizeToolTarget(tool: string, args: Record<string, unknown>): string {
  if (typeof args.path === "string" && args.path.trim()) {
    return formatDisplayPath(args.path.trim());
  }
  if (typeof args.command === "string" && args.command.trim()) {
    return args.command.trim().slice(0, 110);
  }
  if (typeof args.pattern === "string" && args.pattern.trim()) {
    return `/${args.pattern.trim()}/ in ${String(args.path ?? ".")}`;
  }
  if (typeof args.url === "string" && args.url.trim()) {
    return args.url.trim();
  }
  return tool;
}

function toolIcon(tool: string) {
  if (tool === "run_shell" || tool === "bg_job" || tool === "run_verifier") {
    return <Terminal size={14} />;
  }
  if (tool.startsWith("git_")) {
    return <GitBranch size={14} />;
  }
  if (tool === "grep_search" || tool === "find_files" || tool === "repo_map") {
    return <Search size={14} />;
  }
  if (tool === "web_fetch") {
    return <Globe size={14} />;
  }
  return <FileCode2 size={14} />;
}

function inferToolRisk(tool: string): "read" | "write" | "exec" {
  if (tool === "edit_file" || tool === "multi_edit" || tool === "write_file" || tool === "git_checkpoint") {
    return "write";
  }
  if (tool === "run_shell" || tool === "bg_job" || tool === "run_verifier" || tool === "web_fetch") {
    return "exec";
  }
  return "read";
}

function DiffBlock({ diff }: { diff: string }) {
  const lines = diff.split("\n");
  return (
    <pre className="agent-diff" aria-label="Unified file diff">
      {lines.map((line, idx) => {
        let cls = "diff-ctx";
        if (line.startsWith("+++") || line.startsWith("---")) {
          cls = "diff-meta";
        } else if (line.startsWith("@@")) {
          cls = "diff-hunk";
        } else if (line.startsWith("+")) {
          cls = "diff-add";
        } else if (line.startsWith("-")) {
          cls = "diff-del";
        }
        return (
          <span key={idx} className={`agent-diff-line ${cls}`}>
            {line || " "}
          </span>
        );
      })}
    </pre>
  );
}

function ToolCallCard({
  entry,
  onApprove,
}: {
  entry: AgentToolCallEntry;
  onApprove: (id: string, allow: boolean) => void;
}) {
  const target = entry.summary || summarizeToolTarget(entry.tool, entry.args);
  const hasBody = Boolean(entry.diff || entry.output || Object.keys(entry.args).length > 0);
  const statusLabel =
    entry.status === "pending"
      ? "Pending approval"
      : entry.status === "running"
        ? "Running"
        : entry.status === "done"
          ? "Done"
          : entry.status === "denied"
            ? "Denied"
            : "Error";

  return (
    <div className={`agent-tool-card status-${entry.status}`}>
      <div className="agent-tool-head">
        <span className="agent-tool-icon" aria-hidden="true">
          {toolIcon(entry.tool)}
        </span>
        <div className="agent-tool-meta">
          <div className="agent-tool-title-row">
            <strong className="agent-tool-name">{entry.tool}</strong>
            <span className={`agent-risk-pill risk-${entry.risk}`}>{entry.risk}</span>
            {entry.exitCode !== undefined && entry.exitCode !== null && (
              <span className={`agent-exit-pill ${entry.exitCode === 0 ? "ok" : "fail"}`}>
                exit {entry.exitCode}
              </span>
            )}
          </div>
          <code className="agent-tool-target" title={target}>
            {target}
          </code>
        </div>
        <span className={`agent-tool-status status-${entry.status}`}>
          {entry.status === "running" && <Loader2 size={12} className="spin" />}
          {entry.status === "done" && <CheckCircle2 size={12} />}
          {(entry.status === "error" || entry.status === "denied") && <XCircle size={12} />}
          {entry.status === "pending" && <ShieldAlert size={12} />}
          {statusLabel}
        </span>
      </div>

      {entry.status === "pending" && (
        <div className="agent-approval-bar" role="group" aria-label={`Approval for ${entry.tool}`}>
          <span className="agent-approval-hint">
            Approve this {entry.risk} action to run in workspace?
          </span>
          <div className="agent-approval-actions">
            <button
              type="button"
              className="agent-deny-btn"
              onClick={() => onApprove(entry.id, false)}
            >
              <X size={13} /> Deny
            </button>
            <button
              type="button"
              className="primary"
              onClick={() => onApprove(entry.id, true)}
            >
              <Check size={13} /> Approve
            </button>
          </div>
        </div>
      )}

      {hasBody && (
        <details className="agent-tool-details" open={entry.status === "pending" || Boolean(entry.diff)}>
          <summary>
            <ChevronRight size={13} />
            <span>
              {entry.diff ? "Diff & output" : entry.output ? "Output" : "Arguments"}
            </span>
          </summary>
          <div className="agent-tool-body">
            {entry.diff && <DiffBlock diff={entry.diff} />}
            {entry.output && <pre className="agent-tool-output">{entry.output}</pre>}
            {!entry.output && !entry.diff && Object.keys(entry.args).length > 0 && (
              <pre className="agent-tool-output">{JSON.stringify(entry.args, null, 2)}</pre>
            )}
          </div>
        </details>
      )}
    </div>
  );
}

export function AgentPane({
  native,
  platform,
  chatStatus,
  hotspotStatus,
  onNavigateToModels,
  onNavigateToLanServer,
}: AgentPaneProps) {
  const [source, setSource] = useState<AgentConnectionSource>(() => {
    const saved = readStorage(STORAGE_KEYS.source, "local");
    return saved === "remote" ? "remote" : "local";
  });
  const [remoteUrl, setRemoteUrl] = useState<string>(() =>
    readStorage(STORAGE_KEYS.remoteUrl, "http://workstation.local:8080/v1"),
  );
  const [remoteApiKey, setRemoteApiKey] = useState<string>("");
  const [remoteModel, setRemoteModel] = useState<string>(() =>
    readStorage(STORAGE_KEYS.remoteModel, ""),
  );
  const [probing, setProbing] = useState(false);
  const [probeResult, setProbeResult] = useState<RemoteProbeResult>();

  const [mode, setMode] = useState<AgentMode>(() => {
    const saved = readStorage(STORAGE_KEYS.mode, "agent");
    return saved === "swarm" || saved === "chat" ? saved : "agent";
  });
  const [approval, setApproval] = useState<AgentApprovalMode>(() => {
    const saved = readStorage(STORAGE_KEYS.approval, "auto_read");
    return saved === "autonomous" || saved === "ask_all" ? saved : "auto_read";
  });
  const [swarmWorkers, setSwarmWorkers] = useState<number>(() => {
    const n = Number(readStorage(STORAGE_KEYS.swarmWorkers, "4"));
    return Number.isFinite(n) && n >= 2 && n <= 8 ? Math.round(n) : 4;
  });
  const [workspace, setWorkspace] = useState<string>(() => readStorage(STORAGE_KEYS.workspace, ""));

  const [bridgeReady, setBridgeReady] = useState(false);
  const [bridgeVersion, setBridgeVersion] = useState<string>("");
  const [memoryCount, setMemoryCount] = useState<number>(0);
  const [memoryOpen, setMemoryOpen] = useState<boolean>(false);
  const [memoryItems, setMemoryItems] = useState<AgentMemoryItem[]>([]);
  const [memoryLoading, setMemoryLoading] = useState<boolean>(false);

  const [messages, setMessages] = useState<AgentTurnMessage[]>([]);
  const [draft, setDraft] = useState<string>("");
  const [running, setRunning] = useState<boolean>(false);
  const [activeTurnId, setActiveTurnId] = useState<string>();
  const [swarmState, setSwarmState] = useState<AgentSwarmState>();
  const [bannerError, setBannerError] = useState<string>();
  const [lastTelemetry, setLastTelemetry] = useState<{
    tokens: number;
    tokPerSec: number;
    elapsedS: number;
  }>({ tokens: 0, tokPerSec: 0, elapsedS: 0 });

  const timelineEndRef = useRef<HTMLDivElement>(null);
  const lastConfiguredKeyRef = useRef<string>("");

  const localEndpoint = useMemo(() => {
    if (chatStatus.ready && chatStatus.baseUrl) {
      return chatStatus.baseUrl;
    }
    if (hotspotStatus?.ready && hotspotStatus.baseUrl) {
      return hotspotStatus.baseUrl;
    }
    return chatStatus.baseUrl || hotspotStatus?.baseUrl || "http://127.0.0.1:8080/v1";
  }, [chatStatus.baseUrl, chatStatus.ready, hotspotStatus?.baseUrl, hotspotStatus?.ready]);

  const localModelName = useMemo(() => {
    if (chatStatus.ready && chatStatus.modelId) {
      return chatStatus.modelId;
    }
    if (hotspotStatus?.ready && hotspotStatus.modelName) {
      return hotspotStatus.modelName;
    }
    return chatStatus.modelId || hotspotStatus?.modelName || "";
  }, [chatStatus.modelId, chatStatus.ready, hotspotStatus?.modelName, hotspotStatus?.ready]);

  const localReady = Boolean(chatStatus.ready || hotspotStatus?.ready);
  const localStarting = Boolean(!localReady && (chatStatus.active || hotspotStatus?.active));

  const effectiveEndpoint = source === "local" ? localEndpoint : (probeResult?.baseUrl || remoteUrl.trim());
  const effectiveModel = source === "local" ? localModelName : (remoteModel || probeResult?.activeModel || "");
  const effectiveApiKey = source === "local" ? "ese-local" : remoteApiKey.trim();

  const endpointReady = source === "local" ? localReady : Boolean(probeResult?.reachable || remoteUrl.trim());

  // Persist key preferences cleanly in localStorage
  useEffect(() => {
    writeStorage(STORAGE_KEYS.source, source);
  }, [source]);
  useEffect(() => {
    writeStorage(STORAGE_KEYS.remoteUrl, remoteUrl);
  }, [remoteUrl]);
  useEffect(() => {
    writeStorage(STORAGE_KEYS.remoteModel, remoteModel);
  }, [remoteModel]);
  useEffect(() => {
    writeStorage(STORAGE_KEYS.mode, mode);
  }, [mode]);
  useEffect(() => {
    writeStorage(STORAGE_KEYS.approval, approval);
  }, [approval]);
  useEffect(() => {
    writeStorage(STORAGE_KEYS.swarmWorkers, String(swarmWorkers));
  }, [swarmWorkers]);
  useEffect(() => {
    writeStorage(STORAGE_KEYS.workspace, workspace);
  }, [workspace]);

  const pushConfigure = useCallback(
    async (force = false) => {
      if (!native) return;
      const req: AgentConfigureRequest = {
        endpoint: effectiveEndpoint || "http://127.0.0.1:8080/v1",
        model: effectiveModel || undefined,
        apiKey: effectiveApiKey || undefined,
        workspace: workspace.trim() || undefined,
        mode,
        approval,
        swarmWorkers,
      };
      const key = JSON.stringify(req);
      if (!force && key === lastConfiguredKeyRef.current) {
        return;
      }
      try {
        await invoke("agent_configure", { request: req });
        lastConfiguredKeyRef.current = key;
      } catch (error) {
        setBannerError(String(error));
      }
    },
    [approval, effectiveApiKey, effectiveEndpoint, effectiveModel, mode, native, swarmWorkers, workspace],
  );

  // Sync configuration to the Python bridge whenever settings change (debounced for text inputs)
  useEffect(() => {
    if (!native) return;
    const handle = window.setTimeout(() => {
      void pushConfigure(false);
    }, 240);
    return () => window.clearTimeout(handle);
  }, [native, pushConfigure]);

  // Listen to NDJSON bridge events forwarded from Tauri Rust backend
  useEffect(() => {
    if (!native || typeof window === "undefined" || !("__TAURI_INTERNALS__" in window)) {
      return;
    }
    let disposed = false;
    let unlisten: (() => void) | undefined;

    void listen<AgentBridgeEvent>("agent-event", ({ payload }) => {
      if (disposed || !payload || typeof payload !== "object") return;

      switch (payload.type) {
        case "ready": {
          setBridgeReady(true);
          setBridgeVersion(payload.version || "");
          setMemoryCount(payload.memory_count ?? 0);
          if (payload.workspace) {
            setWorkspace((curr) => (curr.trim() ? curr : payload.workspace));
          }
          break;
        }
        case "user_message": {
          setMessages((prev) => {
            if (prev.some((m) => m.id === payload.turn_id)) {
              return prev;
            }
            return [
              ...prev,
              {
                id: payload.id || nextId("user"),
                role: "user",
                mode: payload.mode,
                content: payload.prompt,
                reasoning: "",
                tools: [],
              },
              {
                id: payload.turn_id,
                role: "assistant",
                mode: payload.mode,
                content: "",
                reasoning: "",
                tools: [],
              },
            ];
          });
          setRunning(true);
          setActiveTurnId(payload.turn_id);
          break;
        }
        case "tool_approval_resolved": {
          setMessages((prev) =>
            prev.map((m) => ({
              ...m,
              tools: m.tools.map((t) =>
                t.id === payload.id ? { ...t, status: payload.allow ? "running" : "denied" } : t,
              ),
            })),
          );
          break;
        }
        case "turn_start": {
          setRunning(true);
          setActiveTurnId(payload.id);
          setBannerError(undefined);
          if (payload.mode === "swarm") {
            setSwarmState({
              turnId: payload.id,
              workers: [],
              board: [],
              tasks: [],
              progress: 0,
              phase: "planning",
            });
          }
          break;
        }
        case "thinking_delta": {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === payload.id ? { ...m, reasoning: m.reasoning + payload.delta } : m,
            ),
          );
          break;
        }
        case "content_delta": {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === payload.id ? { ...m, content: m.content + payload.delta } : m,
            ),
          );
          break;
        }
        case "tool_approval_request": {
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id !== payload.turn_id) return m;
              const existingIdx = m.tools.findIndex((t) => t.id === payload.id);
              const nextTool: AgentToolCallEntry = {
                id: payload.id,
                turnId: payload.turn_id,
                tool: payload.tool,
                args: payload.args ?? {},
                summary: payload.summary || summarizeToolTarget(payload.tool, payload.args ?? {}),
                risk: payload.risk || inferToolRisk(payload.tool),
                status: "pending",
              };
              const tools =
                existingIdx >= 0
                  ? m.tools.map((t, i) => (i === existingIdx ? nextTool : t))
                  : [...m.tools, nextTool];
              return { ...m, tools };
            }),
          );
          break;
        }
        case "tool_start": {
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id !== payload.turn_id) return m;
              const existingIdx = m.tools.findIndex((t) => t.id === payload.id);
              if (existingIdx >= 0) {
                return {
                  ...m,
                  tools: m.tools.map((t, i) =>
                    i === existingIdx ? { ...t, status: "running", args: payload.args ?? t.args } : t,
                  ),
                };
              }
              return {
                ...m,
                tools: [
                  ...m.tools,
                  {
                    id: payload.id,
                    turnId: payload.turn_id,
                    tool: payload.tool,
                    args: payload.args ?? {},
                    summary: summarizeToolTarget(payload.tool, payload.args ?? {}),
                    risk: inferToolRisk(payload.tool),
                    status: "running",
                  },
                ],
              };
            }),
          );
          break;
        }
        case "tool_result": {
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id !== payload.turn_id) return m;
              const isDenied = !payload.ok && payload.output.toLowerCase().includes("declined");
              const nextStatus: AgentToolCallEntry["status"] = payload.ok
                ? "done"
                : isDenied
                  ? "denied"
                  : "error";
              const existingIdx = m.tools.findIndex((t) => t.id === payload.id);
              if (existingIdx >= 0) {
                return {
                  ...m,
                  tools: m.tools.map((t, i) =>
                    i === existingIdx
                      ? {
                          ...t,
                          status: nextStatus,
                          output: payload.output,
                          diff: payload.diff || t.diff,
                          exitCode: payload.exit_code,
                        }
                      : t,
                  ),
                };
              }
              return {
                ...m,
                tools: [
                  ...m.tools,
                  {
                    id: payload.id,
                    turnId: payload.turn_id,
                    tool: payload.tool,
                    args: {},
                    summary: payload.tool,
                    risk: inferToolRisk(payload.tool),
                    status: nextStatus,
                    output: payload.output,
                    diff: payload.diff,
                    exitCode: payload.exit_code,
                  },
                ],
              };
            }),
          );
          break;
        }
        case "swarm_status": {
          setSwarmState({
            turnId: payload.turn_id,
            workers: payload.workers ?? [],
            board: payload.board ?? [],
            tasks: payload.tasks ?? [],
            progress: Math.max(0, Math.min(1, Number(payload.progress ?? 0))),
            phase: payload.phase || "running",
          });
          break;
        }
        case "memory_list": {
          const items = Array.isArray(payload.items) ? payload.items : [];
          setMemoryItems(items);
          setMemoryCount(items.length);
          setMemoryLoading(false);
          break;
        }
        case "turn_done": {
          setRunning(false);
          setActiveTurnId(undefined);
          setLastTelemetry({
            tokens: payload.tokens ?? 0,
            tokPerSec: payload.tok_per_sec ?? 0,
            elapsedS: payload.elapsed_s ?? 0,
          });
          setMessages((prev) =>
            prev.map((m) =>
              m.id === payload.id
                ? {
                    ...m,
                    tokens: payload.tokens,
                    tokPerSec: payload.tok_per_sec,
                    elapsedS: payload.elapsed_s,
                    cancelled: payload.cancelled,
                  }
                : m,
            ),
          );
          break;
        }
        case "error": {
          if (payload.id) {
            setMessages((prev) =>
              prev.map((m) => (m.id === payload.id ? { ...m, error: payload.message } : m)),
            );
          } else {
            setBannerError(payload.message);
          }
          break;
        }
      }
    }).then((fn) => {
      if (disposed) {
        fn();
      } else {
        unlisten = fn;
      }
    });

    return () => {
      disposed = true;
      unlisten?.();
    };
  }, [native]);

  useEffect(() => {
    timelineEndRef.current?.scrollIntoView({ behavior: running ? "auto" : "smooth", block: "end" });
  }, [messages, running, swarmState?.progress]);

  const probeRemote = async () => {
    if (!remoteUrl.trim()) return;
    setProbing(true);
    setBannerError(undefined);
    try {
      if (!native) {
        setBannerError("Probing remote LAN servers requires the ESE Studio desktop app.");
        return;
      }
      const res = await invoke<RemoteProbeResult>("probe_remote_endpoint", {
        baseUrl: remoteUrl.trim(),
        apiKey: remoteApiKey.trim() || null,
      });
      setProbeResult(res);
      if (res.reachable) {
        if (res.baseUrl) setRemoteUrl(res.baseUrl);
        if (res.models.length > 0 && !res.models.includes(remoteModel)) {
          setRemoteModel(res.activeModel || res.models[0]);
        }
      }
    } catch (error) {
      setProbeResult({
        reachable: false,
        baseUrl: remoteUrl.trim(),
        models: [],
        latencyMs: 0,
        error: String(error),
      });
    } finally {
      setProbing(false);
    }
  };

  const browseWorkspace = async () => {
    if (!native) return;
    setBannerError(undefined);
    try {
      const picked = await invoke<string | null>("pick_agent_workspace");
      if (picked) {
        setWorkspace(picked);
      }
    } catch (error) {
      setBannerError(String(error));
    }
  };

  const refreshMemory = async () => {
    if (!native) return;
    setMemoryLoading(true);
    try {
      await pushConfigure(false);
      await invoke("agent_list_memory");
    } catch (error) {
      setMemoryLoading(false);
      setBannerError(String(error));
    }
  };

  const toggleMemoryDrawer = () => {
    const nextOpen = !memoryOpen;
    setMemoryOpen(nextOpen);
    if (nextOpen && native) {
      void refreshMemory();
    }
  };

  const clearMemory = async () => {
    if (!native) return;
    try {
      await invoke("agent_clear_memory");
      setMemoryItems([]);
      setMemoryCount(0);
    } catch (error) {
      setBannerError(String(error));
    }
  };

  const startNewSession = async () => {
    setMessages([]);
    setSwarmState(undefined);
    setBannerError(undefined);
    setLastTelemetry({ tokens: 0, tokPerSec: 0, elapsedS: 0 });
    if (native) {
      await invoke("agent_clear").catch((error) => setBannerError(String(error)));
    }
  };

  const handleApprove = async (callId: string, allow: boolean) => {
    setMessages((prev) =>
      prev.map((m) => ({
        ...m,
        tools: m.tools.map((t) =>
          t.id === callId ? { ...t, status: allow ? "running" : "denied" } : t,
        ),
      })),
    );
    if (!native) return;
    try {
      await invoke("agent_approve", { id: callId, allow });
    } catch (error) {
      setBannerError(String(error));
    }
  };

  const sendPrompt = async (rawPrompt: string, overrideMode?: AgentMode) => {
    const prompt = rawPrompt.trim();
    if (!prompt || running) return;
    if (!native) {
      setBannerError("ESE Agent execution requires the installed ESE Studio desktop app.");
      return;
    }

    const effectiveMode = overrideMode ?? mode;
    if (overrideMode && overrideMode !== mode) {
      setMode(overrideMode);
    }

    setBannerError(undefined);
    const turnId = nextId("turn");
    const userMsg: AgentTurnMessage = {
      id: nextId("user"),
      role: "user",
      mode: effectiveMode,
      content: prompt,
      reasoning: "",
      tools: [],
    };
    const assistantMsg: AgentTurnMessage = {
      id: turnId,
      role: "assistant",
      mode: effectiveMode,
      content: "",
      reasoning: "",
      tools: [],
    };
    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setDraft("");
    setRunning(true);
    setActiveTurnId(turnId);

    try {
      const req: AgentConfigureRequest = {
        endpoint: effectiveEndpoint || "http://127.0.0.1:8080/v1",
        model: effectiveModel || undefined,
        apiKey: effectiveApiKey || undefined,
        workspace: workspace.trim() || undefined,
        mode: effectiveMode,
        approval,
        swarmWorkers,
      };
      const reqKey = JSON.stringify(req);
      if (reqKey !== lastConfiguredKeyRef.current) {
        await invoke("agent_configure", { request: req });
        lastConfiguredKeyRef.current = reqKey;
      }
      await invoke("agent_send", { id: turnId, prompt });
    } catch (error) {
      setRunning(false);
      setActiveTurnId(undefined);
      setMessages((prev) =>
        prev.map((m) => (m.id === turnId ? { ...m, error: String(error) } : m)),
      );
    }
  };

  const cancelTurn = async () => {
    if (!native || !running) return;
    await invoke("agent_cancel").catch(() => undefined);
  };

  const pendingApprovalsCount = useMemo(
    () => messages.reduce((sum, m) => sum + m.tools.filter((t) => t.status === "pending").length, 0),
    [messages],
  );

  const showSwarmPanel = mode === "swarm" || Boolean(swarmState);
  const displayWorkspace = workspace ? formatDisplayPath(workspace) : "";
  const workspacePlaceholder =
    platform === "windows" ? "C:\\Users\\you\\project" : "/path/to/your/workspace";

  return (
    <div className="agent-pane">
      {/* Connection Bar: Local Model vs Remote LAN Workstation */}
      <section className="agent-connection-bar" aria-label="Model connection">
        <div className="agent-segmented" role="tablist" aria-label="Model source">
          <button
            type="button"
            role="tab"
            aria-selected={source === "local"}
            className={source === "local" ? "active" : ""}
            onClick={() => setSource("local")}
          >
            <Cpu size={14} /> Local Model
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={source === "remote"}
            className={source === "remote" ? "active" : ""}
            onClick={() => setSource("remote")}
          >
            <Wifi size={14} /> Remote LAN
          </button>
        </div>

        {source === "local" ? (
          <div className="agent-local-status">
            <span
              className={`agent-conn-pill ${localReady ? "online" : localStarting ? "starting" : "offline"}`}
            >
              <i />
              {chatStatus.ready
                ? "Local Model Live"
                : hotspotStatus?.ready
                  ? "LAN Server Live"
                  : localStarting
                    ? "Starting…"
                    : "No Local Model"}
            </span>
            <code className="agent-endpoint-code" title={effectiveEndpoint}>
              {effectiveModel ? `${effectiveModel} · ${effectiveEndpoint}` : effectiveEndpoint}
            </code>
            {!localReady && (
              <div className="agent-local-actions">
                {onNavigateToModels && (
                  <button type="button" onClick={onNavigateToModels}>
                    <Play size={13} /> Choose Model
                  </button>
                )}
                {onNavigateToLanServer && (
                  <button type="button" onClick={onNavigateToLanServer}>
                    <Network size={13} /> LAN Server
                  </button>
                )}
              </div>
            )}
          </div>
        ) : (
          <div className="agent-remote-controls">
            <input
              className="agent-remote-url"
              value={remoteUrl}
              onChange={(event) => setRemoteUrl(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") {
                  event.preventDefault();
                  void probeRemote();
                }
              }}
              placeholder="http://workstation.local:8080/v1"
              aria-label="Remote LAN endpoint URL"
            />
            <label className="agent-key-input" title="Optional Bearer API key">
              <KeyRound size={13} />
              <input
                type="password"
                value={remoteApiKey}
                onChange={(event) => setRemoteApiKey(event.target.value)}
                placeholder="API key (optional)"
                aria-label="Remote API key"
              />
            </label>
            <button
              type="button"
              className="primary"
              onClick={() => void probeRemote()}
              disabled={probing || !remoteUrl.trim()}
            >
              {probing ? <RefreshCw size={13} className="spin" /> : <Wifi size={13} />}
              {probing ? "Testing…" : "Connect / Test"}
            </button>

            {probeResult && (
              <span
                className={`agent-conn-pill ${probeResult.reachable ? "online" : "offline"}`}
                title={probeResult.error ?? probeResult.baseUrl}
              >
                <i />
                {probeResult.reachable ? `Connected · ${probeResult.latencyMs}ms` : "Unreachable"}
              </span>
            )}

            {probeResult?.reachable && probeResult.models.length > 0 && (
              <select
                className="agent-model-select"
                value={remoteModel || probeResult.models[0]}
                onChange={(event) => setRemoteModel(event.target.value)}
                aria-label="Remote model"
              >
                {probeResult.models.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            )}
          </div>
        )}
      </section>

      {probeResult && !probeResult.reachable && source === "remote" && probeResult.error && (
        <div className="agent-inline-alert" role="alert">
          <AlertTriangle size={14} />
          <span>{probeResult.error}</span>
        </div>
      )}

      {/* Agent Toolbar: Mode Pills · Workspace · Approval · Memory · New Session */}
      <section className="agent-toolbar" aria-label="Agent controls">
        <div className="agent-segmented" role="radiogroup" aria-label="Agent execution mode">
          <button
            type="button"
            role="radio"
            aria-checked={mode === "agent"}
            className={mode === "agent" ? "active" : ""}
            onClick={() => setMode("agent")}
            disabled={running}
          >
            <Bot size={14} /> Agent
          </button>
          <button
            type="button"
            role="radio"
            aria-checked={mode === "swarm"}
            className={mode === "swarm" ? "active" : ""}
            onClick={() => setMode("swarm")}
            disabled={running}
          >
            <Users size={14} /> Swarm
          </button>
          <button
            type="button"
            role="radio"
            aria-checked={mode === "chat"}
            className={mode === "chat" ? "active" : ""}
            onClick={() => setMode("chat")}
            disabled={running}
          >
            <MessageSquare size={14} /> Chat
          </button>
        </div>

        {mode === "swarm" && (
          <label className="agent-workers-control" title="Parallel swarm builder workers">
            <span>Workers</span>
            <select
              value={swarmWorkers}
              onChange={(event) => setSwarmWorkers(Number(event.target.value))}
              disabled={running}
              aria-label="Swarm worker count"
            >
              {[2, 3, 4, 5, 6, 7, 8].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
        )}

        <div className="agent-workspace-field">
          <FolderOpen size={14} className="agent-ws-icon" aria-hidden="true" />
          <input
            value={displayWorkspace}
            onChange={(event) => setWorkspace(event.target.value)}
            placeholder={workspacePlaceholder}
            aria-label="Workspace directory"
            title={displayWorkspace || "Workspace directory"}
            disabled={running}
          />
          <button
            type="button"
            onClick={() => void browseWorkspace()}
            disabled={!native || running}
            title="Browse for workspace folder"
          >
            Browse
          </button>
        </div>

        <label className="agent-approval-select" title="Tool approval policy">
          <ShieldCheck size={14} aria-hidden="true" />
          <select
            value={approval}
            onChange={(event) => setApproval(event.target.value as AgentApprovalMode)}
            aria-label="Tool approval policy"
          >
            <option value="auto_read">Ask on Writes</option>
            <option value="autonomous">Autonomous</option>
            <option value="ask_all">Ask All</option>
          </select>
        </label>

        <div className="agent-toolbar-actions">
          <button
            type="button"
            className={memoryOpen ? "active-filter" : ""}
            onClick={toggleMemoryDrawer}
            aria-expanded={memoryOpen}
            title="View learned workspace & global memories"
          >
            <Brain size={14} />
            Memory
            <span className="agent-count-badge">{memoryCount}</span>
          </button>
          <button
            type="button"
            onClick={() => void startNewSession()}
            disabled={running}
            title="Start a new agent session"
          >
            <RotateCcw size={14} /> New Session
          </button>
        </div>
      </section>

      {bannerError && (
        <div className="agent-inline-alert" role="alert">
          <AlertTriangle size={14} />
          <span>{bannerError}</span>
          <button
            type="button"
            className="dismiss-notice"
            onClick={() => setBannerError(undefined)}
            aria-label="Dismiss error"
          >
            <X size={13} />
          </button>
        </div>
      )}

      {/* Collapsible Memory Drawer */}
      {memoryOpen && (
        <section className="agent-memory-drawer" aria-label="Learned memories">
          <div className="agent-drawer-head">
            <div>
              <strong>
                <Brain size={14} /> Learned Memories ({memoryCount})
              </strong>
              <small>Continuous workspace &amp; global skills, error reflexes, and episodes.</small>
            </div>
            <div className="agent-drawer-actions">
              <button
                type="button"
                onClick={() => void refreshMemory()}
                disabled={!native || memoryLoading}
              >
                <RefreshCw size={13} className={memoryLoading ? "spin" : ""} /> Refresh
              </button>
              <button
                type="button"
                onClick={() => void clearMemory()}
                disabled={!native || memoryItems.length === 0}
              >
                <Trash2 size={13} /> Clear
              </button>
              <button
                type="button"
                className="icon-button"
                onClick={() => setMemoryOpen(false)}
                aria-label="Close memory drawer"
              >
                <X size={14} />
              </button>
            </div>
          </div>
          {memoryItems.length > 0 ? (
            <div className="agent-memory-list">
              {memoryItems.map((item) => (
                <article key={item.id} className="agent-memory-item">
                  <div className="agent-memory-item-head">
                    <span className={`agent-scope-pill scope-${item.scope}`}>{item.scope}</span>
                    <span className="agent-kind-pill">{item.kind}</span>
                    <strong>{item.title}</strong>
                    <small>{item.hits}x</small>
                  </div>
                  <p>{item.detail}</p>
                </article>
              ))}
            </div>
          ) : (
            <div className="agent-memory-empty">
              <span>No workspace memories learned yet. Verified agent runs automatically distill skills and error reflexes here.</span>
            </div>
          )}
        </section>
      )}

      {/* Swarm Board Panel */}
      {showSwarmPanel && (
        <section className="agent-swarm-panel" aria-label="Swarm board">
          <div className="agent-swarm-head">
            <div className="agent-swarm-title">
              <Layers size={14} />
              <strong>Swarm Board</strong>
              <span className={`agent-phase-pill phase-${swarmState?.phase ?? "idle"}`}>
                {swarmState?.phase ?? "ready"}
              </span>
            </div>
            <span className="agent-swarm-pct">
              {swarmState ? `${Math.round(swarmState.progress * 100)}%` : `${swarmWorkers} workers configured`}
            </span>
          </div>
          <div
            className="progress-track agent-swarm-progress"
            role="progressbar"
            aria-label="Swarm progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round((swarmState?.progress ?? 0) * 100)}
          >
            <span style={{ width: `${Math.max(swarmState ? 4 : 0, Math.round((swarmState?.progress ?? 0) * 100))}%` }} />
          </div>

          {swarmState && swarmState.workers.length > 0 && (
            <div className="agent-worker-grid">
              {swarmState.workers.map((worker) => (
                <div key={worker.name} className={`agent-worker-card state-${worker.status}`}>
                  <div className="agent-worker-head">
                    <span className={`agent-worker-dot state-${worker.status}`} />
                    <strong>{worker.name}</strong>
                    <span className="agent-worker-role">{worker.role}</span>
                    {worker.tok_s > 0 && <small>{worker.tok_s.toFixed(1)} tok/s</small>}
                  </div>
                  <div className="agent-worker-body">
                    <span>{worker.current_task || worker.status}</span>
                    {worker.current_tool && <code>{worker.current_tool}</code>}
                  </div>
                </div>
              ))}
            </div>
          )}

          {swarmState && swarmState.board.length > 0 && (
            <div className="agent-board-feed" aria-label="Swarm blackboard messages">
              {swarmState.board.slice(-6).map((msg) => (
                <div key={msg.id} className="agent-board-msg">
                  <strong>{msg.sender}</strong>
                  <span>→ {msg.recipient}</span>
                  <p>{msg.body}</p>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Streaming Timeline */}
      <div className="agent-timeline" role="log" aria-live="polite" aria-label="ESE Agent timeline">
        {messages.length > 0 ? (
          messages.map((message) => (
            <article key={message.id} className={`agent-message ${message.role}`}>
              <span className="chat-avatar" aria-hidden="true">
                {message.role === "user" ? (
                  <User size={16} />
                ) : message.mode === "swarm" ? (
                  <Users size={16} />
                ) : (
                  <Bot size={16} />
                )}
              </span>
              <div className="agent-message-body">
                <div className="agent-message-header">
                  <strong>
                    {message.role === "user"
                      ? "You"
                      : message.mode === "swarm"
                        ? "ESE Swarm"
                        : message.mode === "chat"
                          ? "ESE Chat"
                          : "ESE Agent"}
                  </strong>
                  {message.role === "assistant" && message.elapsedS !== undefined && (
                    <small className="agent-turn-meta">
                      {message.cancelled
                        ? "Cancelled"
                        : `${message.tokens ?? 0} tok · ${(message.tokPerSec ?? 0).toFixed(1)} tok/s · ${message.elapsedS.toFixed(1)}s`}
                    </small>
                  )}
                </div>

                {message.reasoning && (
                  <details className="chat-reasoning">
                    <summary>
                      <ChevronRight size={13} />
                      <span>Thinking</span>
                    </summary>
                    <p>{message.reasoning}</p>
                  </details>
                )}

                {message.tools.length > 0 && (
                  <div className="agent-tool-list">
                    {message.tools.map((tool) => (
                      <ToolCallCard key={tool.id} entry={tool} onApprove={(id, allow) => void handleApprove(id, allow)} />
                    ))}
                  </div>
                )}

                {message.error && (
                  <div className="agent-turn-error" role="alert">
                    <AlertTriangle size={14} />
                    <span>{message.error}</span>
                  </div>
                )}

                {message.content ? (
                  <p className="agent-message-text">{message.content}</p>
                ) : message.role === "assistant" &&
                  running &&
                  message.id === activeTurnId &&
                  !message.reasoning &&
                  message.tools.length === 0 ? (
                  <span className="typing-indicator">
                    <i />
                    <i />
                    <i />
                    <span className="sr-only">ESE Agent working</span>
                  </span>
                ) : null}
              </div>
            </article>
          ))
        ) : (
          <div className="agent-empty">
            <span className="agent-empty-emblem">
              <Sparkles size={22} />
            </span>
            <h2>ESE Agent Workspace</h2>
            <p>
              Run local-first coding, shell verification, and multi-worker swarms against your
              active ESE model or a remote LAN workstation.
            </p>
            <div className="agent-starter-chips">
              {STARTER_CHIPS.map((chip) => (
                <button
                  key={chip.label}
                  type="button"
                  className="agent-starter-chip"
                  onClick={() => {
                    if (chip.mode) setMode(chip.mode);
                    setDraft(chip.prompt);
                  }}
                >
                  <Sparkles size={12} />
                  {chip.label}
                </button>
              ))}
            </div>
          </div>
        )}
        <div ref={timelineEndRef} />
      </div>

      {/* Composer + Live Telemetry Footer */}
      <form
        className="agent-composer"
        onSubmit={(event) => {
          event.preventDefault();
          void sendPrompt(draft);
        }}
      >
        <textarea
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              void sendPrompt(draft);
            }
          }}
          placeholder={
            mode === "swarm"
              ? `Describe a task for the ${swarmWorkers}-worker ESE Swarm…`
              : mode === "chat"
                ? "Message the connected ESE model (no tools)…"
                : "Ask ESE Agent to inspect files, edit code, or run tests…"
          }
          aria-label="ESE Agent prompt"
          rows={2}
          disabled={running}
        />
        <div className="agent-composer-footer">
          <div className="agent-telemetry-readout">
            <span>{effectiveModel || (source === "local" ? "Active local model" : "Remote model")}</span>
            <span>·</span>
            <span>{lastTelemetry.tokPerSec.toFixed(1)} tok/s</span>
            <span>·</span>
            <span>{lastTelemetry.tokens} tokens</span>
            {bridgeReady && bridgeVersion && (
              <>
                <span>·</span>
                <span>v{bridgeVersion}</span>
              </>
            )}
            {pendingApprovalsCount > 0 && (
              <span className="agent-pending-pill">
                {pendingApprovalsCount} awaiting approval
              </span>
            )}
          </div>
          <div className="agent-composer-actions">
            <small>Enter to send · Shift+Enter newline</small>
            {running ? (
              <button
                type="button"
                className="chat-stop"
                onClick={() => void cancelTurn()}
              >
                <StopCircle size={15} /> Stop
              </button>
            ) : (
              <button
                type="submit"
                className="primary"
                disabled={!draft.trim() || (!endpointReady && native)}
              >
                <Send size={15} /> Send
              </button>
            )}
          </div>
        </div>
      </form>
    </div>
  );
}
