import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Bot,
  Check,
  CheckCircle2,
  ChevronRight,
  Cpu,
  Database,
  FileCode2,
  FolderOpen,
  GitBranch,
  Globe,
  HardDrive,
  History,
  KeyRound,
  Layers,
  Link2,
  Loader2,
  MessageSquare,
  Monitor,
  Plus,
  RefreshCw,
  Search,
  Send,
  Settings2,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  StopCircle,
  Terminal,
  Unplug,
  User,
  Users,
  Wifi,
  WifiOff,
  X,
  XCircle,
} from "lucide-react";
import {
  activateLanAgentSession,
  approveLanAgentTool,
  configureLanAgent,
  createLanAgentSession,
  DEFAULT_LAN_REMOTE_PORT,
  fetchLanAgentStatus,
  fetchLanTelemetry,
  getLanAgentSession,
  listLanAgentSessions,
  normalizeLanControlUrl,
  pairLanHost,
  parseLanPairingInput,
  pingLanHost,
  runLanAgentTask,
  setLanAgentWorkspace,
  stopLanAgentTask,
  subscribeLanAgentEvents,
  type LanConnectionCredentials,
} from "../lan-remote-client";
import { formatDisplayPath } from "../platform-ui";
import type {
  AgentApprovalMode,
  AgentMode,
  AgentSwarmState,
  AgentToolCallEntry,
  LanAgentSessionMessage,
  LanAgentSessionSummary,
  LanAgentStatusResponse,
  LanPendingApproval,
  LanRemotePingResult,
  LanSequencedEvent,
  LanTelemetryResponse,
} from "../types";

export interface RemotePcSummary {
  connected: boolean;
  running: boolean;
  pcName?: string;
  modelName?: string;
  gpuSummary?: string;
  pendingApprovals: number;
}

export interface RemoteAgentPaneProps {
  native: boolean;
  platform: string;
  onConnectionChange?: (summary: RemotePcSummary) => void;
}

interface StoredRemoteProfile {
  baseUrl: string;
  token: string;
  pcName: string;
  clientId?: string;
  mode?: AgentMode;
  approval?: AgentApprovalMode;
  swarmWorkers?: number;
}

const STORAGE_KEY = "ese-remote-pc-agent-v1";

const MOBILE_STARTER_CHIPS: ReadonlyArray<{ label: string; prompt: string; mode?: AgentMode }> = [
  {
    label: "Summarize PC workspace",
    prompt: "Inspect the current workspace and summarize the repository architecture, active changes, and test commands.",
    mode: "agent",
  },
  {
    label: "Run tests on PC",
    prompt: "Run the project test suite, report results clearly, and propose minimal fixes for any failures.",
    mode: "agent",
  },
  {
    label: "Launch Swarm audit",
    prompt: "Run a multi-worker swarm audit of code quality and performance hotspots in this repository.",
    mode: "swarm",
  },
];

function readStoredProfile(): StoredRemoteProfile | null {
  try {
    const raw = globalThis.localStorage?.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredRemoteProfile>;
    if (typeof parsed.baseUrl === "string" && parsed.baseUrl.trim() && typeof parsed.token === "string" && parsed.token.trim()) {
      return {
        baseUrl: parsed.baseUrl.trim(),
        token: parsed.token.trim(),
        pcName: typeof parsed.pcName === "string" && parsed.pcName.trim() ? parsed.pcName.trim() : "Desktop PC",
        clientId: typeof parsed.clientId === "string" ? parsed.clientId : undefined,
        mode: parsed.mode === "swarm" || parsed.mode === "chat" ? parsed.mode : "agent",
        approval: parsed.approval === "autonomous" || parsed.approval === "ask_all" ? parsed.approval : "auto_read",
        swarmWorkers: typeof parsed.swarmWorkers === "number" && parsed.swarmWorkers >= 2 && parsed.swarmWorkers <= 8 ? parsed.swarmWorkers : 4,
      };
    }
    return null;
  } catch {
    return null;
  }
}

function writeStoredProfile(profile: StoredRemoteProfile | null): void {
  try {
    if (!profile) {
      globalThis.localStorage?.removeItem(STORAGE_KEY);
    } else {
      globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(profile));
    }
  } catch {
    // Ignore storage quota or SSR errors
  }
}

function fmtGib(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0.0 GiB";
  return `${(bytes / 1024 ** 3).toFixed(1)} GiB`;
}

function fmtMibAsGib(mib: number): string {
  if (!Number.isFinite(mib) || mib <= 0) return "0.0 GB";
  return `${(mib / 1024).toFixed(1)} GB`;
}

function fmtPct(ratio: number): string {
  if (!Number.isFinite(ratio) || ratio <= 0) return "0.0%";
  return `${(Math.min(1, ratio) * 100).toFixed(1)}%`;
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

function inferToolRisk(tool: string): "read" | "write" | "exec" {
  if (tool === "edit_file" || tool === "multi_edit" || tool === "write_file" || tool === "git_checkpoint") {
    return "write";
  }
  if (tool === "run_shell" || tool === "bg_job" || tool === "run_verifier" || tool === "web_fetch") {
    return "exec";
  }
  return "read";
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

function RemoteDiffBlock({ diff }: { diff: string }) {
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

function RemoteToolCallCard({
  entry,
  onApprove,
}: {
  entry: AgentToolCallEntry;
  onApprove: (id: string, allow: boolean) => void;
}) {
  const target = entry.summary || summarizeToolTarget(entry.tool, entry.args);
  const hasBody = Boolean(entry.diff || entry.output || Object.keys(entry.args ?? {}).length > 0);
  const statusLabel =
    entry.status === "pending"
      ? "Pending"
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
        <div className="agent-approval-bar remote-approval-bar" role="group" aria-label={`Approve ${entry.tool}`}>
          <span className="agent-approval-hint">
            Allow this {entry.risk} action on your Desktop PC?
          </span>
          <div className="agent-approval-actions">
            <button
              type="button"
              className="agent-deny-btn"
              onClick={() => onApprove(entry.id, false)}
            >
              <X size={14} /> Deny
            </button>
            <button
              type="button"
              className="primary"
              onClick={() => onApprove(entry.id, true)}
            >
              <Check size={14} /> Approve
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
            {entry.diff && <RemoteDiffBlock diff={entry.diff} />}
            {entry.output && <pre className="agent-tool-output">{entry.output}</pre>}
            {!entry.output && !entry.diff && Object.keys(entry.args ?? {}).length > 0 && (
              <pre className="agent-tool-output">{JSON.stringify(entry.args, null, 2)}</pre>
            )}
          </div>
        </details>
      )}
    </div>
  );
}

export function RemoteAgentPane({ native, platform, onConnectionChange }: RemoteAgentPaneProps) {
  const initialProfile = useMemo(() => readStoredProfile(), []);

  // Pairing / Connection Form State
  const [profile, setProfile] = useState<StoredRemoteProfile | null>(initialProfile);
  const [pairingInput, setPairingInput] = useState<string>("");
  const [hostInput, setHostInput] = useState<string>(() => {
    if (!initialProfile?.baseUrl) return "";
    try {
      const u = new URL(initialProfile.baseUrl);
      return u.hostname;
    } catch {
      return initialProfile.baseUrl;
    }
  });
  const [portInput, setPortInput] = useState<string>(() => {
    if (!initialProfile?.baseUrl) return String(DEFAULT_LAN_REMOTE_PORT);
    try {
      const u = new URL(initialProfile.baseUrl);
      return u.port || String(DEFAULT_LAN_REMOTE_PORT);
    } catch {
      return String(DEFAULT_LAN_REMOTE_PORT);
    }
  });
  const [pinInput, setPinInput] = useState<string>("");
  const [directTokenInput, setDirectTokenInput] = useState<string>("");
  const [showTokenAuth, setShowTokenAuth] = useState<boolean>(false);
  const [deviceLabel, setDeviceLabel] = useState<string>(() =>
    platform === "android" ? "Android Phone" : "ESE Companion",
  );
  const [pingResult, setPingResult] = useState<LanRemotePingResult>();
  const [pairingBusy, setPairingBusy] = useState<boolean>(false);
  const [pairError, setPairError] = useState<string>();

  // Connected Remote Agent State
  const [streamConnected, setStreamConnected] = useState<boolean>(false);
  const [unauthorized, setUnauthorized] = useState<boolean>(false);
  const [bannerError, setBannerError] = useState<string>();
  const [statusData, setStatusData] = useState<LanAgentStatusResponse>();
  const [telemetryData, setTelemetryData] = useState<LanTelemetryResponse>();
  const [sessions, setSessions] = useState<LanAgentSessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string>("");
  const [messages, setMessages] = useState<LanAgentSessionMessage[]>([]);
  const [pendingApprovals, setPendingApprovals] = useState<LanPendingApproval[]>([]);
  const [swarmState, setSwarmState] = useState<AgentSwarmState | undefined>();
  const [running, setRunning] = useState<boolean>(false);
  const [activeTurnId, setActiveTurnId] = useState<string | undefined>();

  // Controls
  const [mode, setMode] = useState<AgentMode>(initialProfile?.mode ?? "agent");
  const [approval, setApproval] = useState<AgentApprovalMode>(initialProfile?.approval ?? "auto_read");
  const [swarmWorkers, setSwarmWorkers] = useState<number>(initialProfile?.swarmWorkers ?? 4);
  const [workspaceInput, setWorkspaceInput] = useState<string>("");
  const [workspaceBusy, setWorkspaceBusy] = useState<boolean>(false);
  const [workspaceNotice, setWorkspaceNotice] = useState<string>();
  const [draft, setDraft] = useState<string>("");
  const [sending, setSending] = useState<boolean>(false);

  // Mobile Drawers
  const [activeDrawer, setActiveDrawer] = useState<"none" | "telemetry" | "sessions" | "settings">("none");

  const lastSeqRef = useRef<number>(0);
  const timelineEndRef = useRef<HTMLDivElement>(null);

  const creds: LanConnectionCredentials | null = useMemo(
    () => (profile ? { baseUrl: profile.baseUrl, token: profile.token } : null),
    [profile],
  );

  // Persist preference updates alongside stored credentials
  useEffect(() => {
    if (!profile) return;
    writeStoredProfile({
      ...profile,
      mode,
      approval,
      swarmWorkers,
    });
  }, [profile, mode, approval, swarmWorkers]);

  const applySessionDetail = useCallback((session: LanAgentSessionMessage[], swarm?: AgentSwarmState | null) => {
    setMessages(Array.isArray(session) ? session : []);
    setSwarmState(swarm ?? undefined);
  }, []);

  const syncFullState = useCallback(
    async (conn: LanConnectionCredentials) => {
      try {
        const [st, sessList] = await Promise.all([
          fetchLanAgentStatus(native, conn),
          listLanAgentSessions(native, conn),
        ]);
        setStatusData(st);
        setSessions(sessList.sessions ?? []);
        setActiveSessionId(st.agent.activeSessionId);
        setRunning(Boolean(st.agent.running));
        setActiveTurnId(st.agent.activeTurnId ?? undefined);
        setPendingApprovals(st.agent.pendingApprovals ?? []);
        setMode(st.agent.mode);
        setApproval(st.agent.approval);
        setSwarmWorkers(st.agent.swarmWorkers || 4);
        if (st.agent.workspace) {
          setWorkspaceInput(st.agent.workspace);
        }
        if (st.agent.latestSeq > lastSeqRef.current) {
          lastSeqRef.current = st.agent.latestSeq;
        }
        setUnauthorized(false);
        setBannerError(undefined);

        if (st.agent.activeSessionId) {
          const detail = await getLanAgentSession(native, conn, st.agent.activeSessionId);
          applySessionDetail(detail.session.messages, detail.session.swarm ?? st.agent.swarm);
          if (detail.pendingApprovals) {
            setPendingApprovals(detail.pendingApprovals);
          }
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (msg.includes("HTTP 401")) {
          setUnauthorized(true);
          setStreamConnected(false);
        }
        setBannerError(msg);
      }
    },
    [applySessionDetail, native],
  );

  // Handle incoming live SSE events from Desktop Agent
  const handleStreamEvent = useCallback(
    (seqEv: LanSequencedEvent) => {
      if (seqEv.seq > lastSeqRef.current) {
        lastSeqRef.current = seqEv.seq;
      }
      const payload = seqEv.event;
      if (!payload || typeof payload !== "object") return;

      switch (payload.type) {
        case "ready": {
          if (payload.workspace) {
            setWorkspaceInput(payload.workspace);
          }
          break;
        }
        case "session_changed": {
          setActiveSessionId(payload.session_id);
          if (creds) {
            void getLanAgentSession(native, creds, payload.session_id)
              .then((detail) => {
                applySessionDetail(detail.session.messages, detail.session.swarm);
              })
              .catch(() => undefined);
            void listLanAgentSessions(native, creds)
              .then((res) => setSessions(res.sessions ?? []))
              .catch(() => undefined);
          }
          break;
        }
        case "user_message": {
          setRunning(true);
          setActiveTurnId(payload.turn_id);
          setBannerError(undefined);
          setMessages((prev) => {
            if (prev.some((m) => m.id === payload.turn_id)) {
              return prev;
            }
            return [
              ...prev,
              {
                id: payload.id || `user-${seqEv.seq}`,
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
          break;
        }
        case "turn_start": {
          setRunning(true);
          setActiveTurnId(payload.id);
          setBannerError(undefined);
          setMessages((prev) => {
            if (prev.some((m) => m.id === payload.id)) {
              return prev;
            }
            return [
              ...prev,
              {
                id: payload.id,
                role: "assistant",
                mode: payload.mode,
                content: "",
                reasoning: "",
                tools: [],
              },
            ];
          });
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
              m.id === payload.id ? { ...m, reasoning: (m.reasoning ?? "") + payload.delta } : m,
            ),
          );
          break;
        }
        case "content_delta": {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === payload.id ? { ...m, content: (m.content ?? "") + payload.delta } : m,
            ),
          );
          break;
        }
        case "tool_approval_request": {
          const nextPending: LanPendingApproval = {
            id: payload.id,
            turnId: payload.turn_id,
            sessionId: seqEv.sessionId || activeSessionId,
            tool: payload.tool,
            args: payload.args ?? {},
            summary: payload.summary || summarizeToolTarget(payload.tool, payload.args ?? {}),
            risk: payload.risk || inferToolRisk(payload.tool),
            requestedAtMs: seqEv.timestampMs,
          };
          setPendingApprovals((prev) => [...prev.filter((p) => p.id !== payload.id), nextPending]);
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id !== payload.turn_id) return m;
              const entry: AgentToolCallEntry = {
                id: payload.id,
                turnId: payload.turn_id,
                tool: payload.tool,
                args: payload.args ?? {},
                summary: nextPending.summary,
                risk: nextPending.risk,
                status: "pending",
              };
              const idx = m.tools.findIndex((t) => t.id === payload.id);
              return {
                ...m,
                tools: idx >= 0 ? m.tools.map((t, i) => (i === idx ? entry : t)) : [...m.tools, entry],
              };
            }),
          );
          break;
        }
        case "tool_approval_resolved": {
          setPendingApprovals((prev) => prev.filter((p) => p.id !== payload.id));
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
        case "tool_start": {
          setPendingApprovals((prev) => prev.filter((p) => p.id !== payload.id));
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id !== payload.turn_id) return m;
              const idx = m.tools.findIndex((t) => t.id === payload.id);
              if (idx >= 0) {
                return {
                  ...m,
                  tools: m.tools.map((t, i) =>
                    i === idx ? { ...t, status: "running", args: payload.args ?? t.args } : t,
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
          setPendingApprovals((prev) => prev.filter((p) => p.id !== payload.id));
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id !== payload.turn_id) return m;
              const isDenied = !payload.ok && payload.output.toLowerCase().includes("declined");
              const nextStatus: AgentToolCallEntry["status"] = payload.ok
                ? "done"
                : isDenied
                  ? "denied"
                  : "error";
              const idx = m.tools.findIndex((t) => t.id === payload.id);
              if (idx >= 0) {
                return {
                  ...m,
                  tools: m.tools.map((t, i) =>
                    i === idx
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
        case "turn_done": {
          setRunning(false);
          setActiveTurnId(undefined);
          setPendingApprovals((prev) => prev.filter((p) => p.turnId !== payload.id));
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
          if (creds) {
            void listLanAgentSessions(native, creds)
              .then((res) => setSessions(res.sessions ?? []))
              .catch(() => undefined);
          }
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
    },
    [activeSessionId, applySessionDetail, creds, native],
  );

  // Sync full status & subscribe to live SSE stream whenever paired credentials exist
  useEffect(() => {
    if (!creds) {
      setStreamConnected(false);
      return;
    }
    let cancelled = false;
    let unsub: (() => void) | undefined;

    void syncFullState(creds).then(() => {
      if (cancelled) return;
      unsub = subscribeLanAgentEvents(native, creds, lastSeqRef.current, {
        onEvent: handleStreamEvent,
        onStateChange: (state) => {
          setStreamConnected(state.connected);
          if (state.unauthorized) {
            setUnauthorized(true);
            setBannerError(state.error || "Session revoked on Desktop PC. Re-pair with PIN.");
          } else if (!state.connected && state.error) {
            setBannerError(state.error);
          } else if (state.connected) {
            setBannerError(undefined);
          }
        },
      });
    });

    return () => {
      cancelled = true;
      unsub?.();
    };
  }, [creds, handleStreamEvent, native, syncFullState]);

  // Periodically refresh PC GPU & server telemetry
  useEffect(() => {
    if (!creds || unauthorized) return;
    let active = true;
    const poll = async () => {
      try {
        const t = await fetchLanTelemetry(native, creds);
        if (!active) return;
        setTelemetryData(t);
        setStatusData((prev) =>
          prev
            ? {
                ...prev,
                pcName: t.pcName,
                server: t.server,
                hardware: t.hardware,
                eseTelemetry: t.eseTelemetry,
              }
            : prev,
        );
      } catch {
        // Ignore transient poll errors
      }
    };
    void poll();
    const intervalMs = activeDrawer === "telemetry" ? 2000 : 5000;
    const timer = window.setInterval(() => void poll(), intervalMs);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [creds, native, activeDrawer, unauthorized]);

  // Auto-scroll timeline on new streaming deltas
  useEffect(() => {
    timelineEndRef.current?.scrollIntoView({ behavior: running ? "auto" : "smooth", block: "end" });
  }, [messages, running, swarmState?.progress]);

  // Notify App.tsx of connection/status badge for mobile header & nav dot
  const gpuPrimary = telemetryData?.hardware.gpus[0] ?? statusData?.hardware.gpus[0];
  const activeServer = telemetryData?.server ?? statusData?.server;
  const liveEseTelemetry = telemetryData?.eseTelemetry ?? statusData?.eseTelemetry;
  const liveDecodeTps = useMemo(() => {
    const slots = liveEseTelemetry?.slots ?? [];
    const slotAgg = slots.reduce((sum, s) => sum + (s.state > 0 ? s.tps : 0), 0);
    return slotAgg > 0 ? slotAgg : (liveEseTelemetry?.throughput?.decode_tps ?? 0);
  }, [liveEseTelemetry]);

  const gpuBadgeText = useMemo(() => {
    if (!gpuPrimary) return undefined;
    const shortName = gpuPrimary.name.replace(/^NVIDIA\s+GeForce\s+/i, "").replace(/^NVIDIA\s+/i, "");
    return `${shortName} · ${fmtMibAsGib(gpuPrimary.vramUsedMib)}/${fmtMibAsGib(gpuPrimary.vramTotalMib)}`;
  }, [gpuPrimary]);

  useEffect(() => {
    onConnectionChange?.({
      connected: Boolean(creds && streamConnected && !unauthorized),
      running,
      pcName: statusData?.pcName ?? profile?.pcName,
      modelName: activeServer?.modelName ?? statusData?.agent.model ?? undefined,
      gpuSummary: gpuBadgeText,
      pendingApprovals: pendingApprovals.length,
    });
  }, [
    activeServer?.modelName,
    creds,
    gpuBadgeText,
    onConnectionChange,
    pendingApprovals.length,
    profile?.pcName,
    running,
    statusData?.agent.model,
    statusData?.pcName,
    streamConnected,
    unauthorized,
  ]);

  const buildCandidateUrl = (): string => {
    const host = hostInput.trim();
    if (!host) throw new Error("Enter your Desktop PC LAN IP or hostname.");
    const portNum = Number(portInput.trim() || DEFAULT_LAN_REMOTE_PORT);
    const port = Number.isFinite(portNum) && portNum > 0 && portNum <= 65535 ? Math.round(portNum) : DEFAULT_LAN_REMOTE_PORT;
    if (host.includes("://") || host.includes(":")) {
      return normalizeLanControlUrl(host, port);
    }
    return normalizeLanControlUrl(`${host}:${port}`, port);
  };

  const handlePairingCodeChange = (raw: string) => {
    setPairingInput(raw);
    const parsed = parseLanPairingInput(raw);
    if (parsed) {
      setHostInput(parsed.host);
      setPortInput(String(parsed.port));
      if (parsed.pin) setPinInput(parsed.pin);
      if (parsed.token) {
        setDirectTokenInput(parsed.token);
        setShowTokenAuth(true);
      }
      setPairError(undefined);
    }
  };

  const handleTestPing = async () => {
    setPairError(undefined);
    setPingResult(undefined);
    setPairingBusy(true);
    try {
      const url = buildCandidateUrl();
      const res = await pingLanHost(native, url);
      setPingResult(res);
    } catch (err) {
      setPairError(err instanceof Error ? err.message : String(err));
    } finally {
      setPairingBusy(false);
    }
  };

  const handlePairAndConnect = async () => {
    setPairError(undefined);
    setPairingBusy(true);
    try {
      const url = buildCandidateUrl();
      let token = directTokenInput.trim();
      let pcName = pingResult?.pcName || "Desktop PC";
      let clientId: string | undefined;

      if (showTokenAuth && token) {
        const st = await fetchLanAgentStatus(native, { baseUrl: url, token });
        pcName = st.pcName || pcName;
      } else {
        const cleanPin = pinInput.replace(/\s+/g, "");
        if (!cleanPin) {
          throw new Error("Enter the 6-digit Pairing PIN shown on Desktop ESE Studio.");
        }
        const paired = await pairLanHost(native, url, cleanPin, deviceLabel);
        token = paired.token;
        pcName = paired.pcName || pcName;
        clientId = paired.clientId;
      }

      const nextProfile: StoredRemoteProfile = {
        baseUrl: url,
        token,
        pcName,
        clientId,
        mode,
        approval,
        swarmWorkers,
      };
      writeStoredProfile(nextProfile);
      lastSeqRef.current = 0;
      setUnauthorized(false);
      setPinInput("");
      setProfile(nextProfile);
      setActiveDrawer("none");
    } catch (err) {
      setPairError(err instanceof Error ? err.message : String(err));
    } finally {
      setPairingBusy(false);
    }
  };

  const disconnectPc = (forget: boolean) => {
    if (forget) {
      writeStoredProfile(null);
    }
    setProfile(null);
    setStreamConnected(false);
    setStatusData(undefined);
    setTelemetryData(undefined);
    setMessages([]);
    setSessions([]);
    setPendingApprovals([]);
    setSwarmState(undefined);
    setRunning(false);
    setUnauthorized(false);
    setBannerError(undefined);
    setActiveDrawer("none");
  };

  const syncControlPatch = async (patch: { mode?: AgentMode; approval?: AgentApprovalMode; swarmWorkers?: number }) => {
    if (!creds) return;
    try {
      await configureLanAgent(native, creds, patch);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSendPrompt = async (rawPrompt: string, overrideMode?: AgentMode) => {
    const prompt = rawPrompt.trim();
    if (!prompt || !creds || running || sending) return;
    const effectiveMode = overrideMode ?? mode;
    if (overrideMode && overrideMode !== mode) {
      setMode(overrideMode);
    }

    setSending(true);
    setBannerError(undefined);
    try {
      const res = await runLanAgentTask(native, creds, {
        prompt,
        mode: effectiveMode,
        approval,
        swarmWorkers,
        workspace: workspaceInput.trim() || undefined,
        sessionId: activeSessionId || undefined,
      });
      setDraft("");
      setRunning(true);
      setActiveTurnId(res.turnId);
      setActiveSessionId(res.sessionId);
      setMessages((prev) => {
        if (prev.some((m) => m.id === res.turnId)) {
          return prev;
        }
        return [
          ...prev,
          {
            id: `user-${res.turnId}`,
            role: "user",
            mode: effectiveMode,
            content: prompt,
            reasoning: "",
            tools: [],
          },
          {
            id: res.turnId,
            role: "assistant",
            mode: effectiveMode,
            content: "",
            reasoning: "",
            tools: [],
          },
        ];
      });
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    } finally {
      setSending(false);
    }
  };

  const handleStopRun = async () => {
    if (!creds) return;
    try {
      await stopLanAgentTask(native, creds);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleApproveTool = async (callId: string, allow: boolean) => {
    if (!creds) return;
    setPendingApprovals((prev) => prev.filter((p) => p.id !== callId));
    setMessages((prev) =>
      prev.map((m) => ({
        ...m,
        tools: m.tools.map((t) =>
          t.id === callId ? { ...t, status: allow ? "running" : "denied" } : t,
        ),
      })),
    );
    try {
      await approveLanAgentTool(native, creds, callId, allow);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleNewSession = async () => {
    if (!creds || running) return;
    try {
      const res = await createLanAgentSession(native, creds);
      setActiveSessionId(res.session.id);
      setMessages([]);
      setSwarmState(undefined);
      setPendingApprovals([]);
      const list = await listLanAgentSessions(native, creds);
      setSessions(list.sessions ?? []);
      setActiveDrawer("none");
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSwitchSession = async (sessionId: string) => {
    if (!creds || running) return;
    try {
      const res = await activateLanAgentSession(native, creds, sessionId);
      setActiveSessionId(res.session.id);
      applySessionDetail(res.session.messages, res.session.swarm);
      if (res.session.workspace) {
        setWorkspaceInput(res.session.workspace);
      }
      setMode(res.session.mode);
      const list = await listLanAgentSessions(native, creds);
      setSessions(list.sessions ?? []);
      setActiveDrawer("none");
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleApplyWorkspace = async () => {
    if (!creds || !workspaceInput.trim()) return;
    setWorkspaceBusy(true);
    setWorkspaceNotice(undefined);
    try {
      const res = await setLanAgentWorkspace(native, creds, workspaceInput.trim());
      setWorkspaceInput(res.workspace);
      setWorkspaceNotice(`Switched PC workspace to ${formatDisplayPath(res.workspace)}`);
      window.setTimeout(() => setWorkspaceNotice(undefined), 2800);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : String(err));
    } finally {
      setWorkspaceBusy(false);
    }
  };

  // Unpaired / Pairing Screen
  if (!profile || unauthorized) {
    return (
      <div className="remote-agent-pair-wrap">
        <section className="panel remote-pair-card">
          <div className="remote-pair-hero">
            <span className="remote-pair-emblem">
              <Monitor size={22} />
            </span>
            <div>
              <h2>Connect to Desktop ESE Agent</h2>
              <p>
                Pair over Wi-Fi LAN with Desktop ESE Studio (open <strong>LAN Server → Remote Agent Control</strong> on your PC for the 6-digit PIN). Your on-device local models &amp; AI Hotspot stay untouched.
              </p>
            </div>
          </div>

          {unauthorized && (
            <div className="hotspot-error" role="alert">
              Previous Desktop pairing expired or was revoked. Enter the current 6-digit PIN on your PC to reconnect.
            </div>
          )}

          {pairError && (
            <div className="hotspot-error" role="alert">
              {pairError}
            </div>
          )}

          {pingResult && (
            <div className="remote-ping-ok" role="status">
              <CheckCircle2 size={15} />
              <span>
                Found <strong>{pingResult.pcName}</strong> ({pingResult.platform} · v{pingResult.version}) — ready to pair!
              </span>
            </div>
          )}

          <label className="field">
            <span>
              <Link2 size={12} /> Quick Paste Pairing Code (optional)
            </span>
            <input
              value={pairingInput}
              onChange={(e) => handlePairingCodeChange(e.target.value)}
              placeholder="ese-lan://pair?host=pc.local&port=8765&pin=123456"
              aria-label="Paste Desktop pairing code"
            />
          </label>

          <div className="remote-pair-host-row">
            <label className="field">
              <span>PC LAN IP or Hostname</span>
              <input
                value={hostInput}
                onChange={(e) => setHostInput(e.target.value)}
                placeholder="pc.local or LAN IP"
                aria-label="Desktop PC IP or hostname"
                autoCapitalize="none"
                autoCorrect="off"
              />
            </label>
            <label className="field">
              <span>Control Port</span>
              <input
                type="number"
                min={1024}
                max={65535}
                value={portInput}
                onChange={(e) => setPortInput(e.target.value)}
                aria-label="Desktop control port"
              />
            </label>
          </div>

          {!showTokenAuth ? (
            <div className="remote-pair-host-row">
              <label className="field">
                <span>
                  <KeyRound size={12} /> 6-Digit Pairing PIN
                </span>
                <input
                  value={pinInput}
                  onChange={(e) => setPinInput(e.target.value)}
                  placeholder="482 915"
                  inputMode="numeric"
                  maxLength={7}
                  aria-label="6-digit pairing PIN"
                  className="remote-pin-input"
                />
              </label>
              <label className="field">
                <span>This Device Name</span>
                <input
                  value={deviceLabel}
                  onChange={(e) => setDeviceLabel(e.target.value)}
                  placeholder="Android Phone"
                  aria-label="Device name"
                />
              </label>
            </div>
          ) : (
            <label className="field">
              <span>
                <KeyRound size={12} /> Direct Bearer Token / LAN API Key
              </span>
              <input
                type="password"
                value={directTokenInput}
                onChange={(e) => setDirectTokenInput(e.target.value)}
                placeholder="Paste Bearer token or LAN Server API key"
                aria-label="Bearer token or API key"
              />
            </label>
          )}

          <div className="remote-pair-actions">
            <button
              type="button"
              onClick={() => void handleTestPing()}
              disabled={pairingBusy || !hostInput.trim()}
            >
              {pairingBusy ? <RefreshCw size={14} className="spin" /> : <Wifi size={14} />}
              Test PC
            </button>
            <button
              type="button"
              className="primary"
              onClick={() => void handlePairAndConnect()}
              disabled={pairingBusy || !hostInput.trim()}
            >
              {pairingBusy ? <Loader2 size={14} className="spin" /> : <Link2 size={14} />}
              {showTokenAuth ? "Connect with Key" : "Pair & Connect"}
            </button>
          </div>

          <div className="remote-pair-footer-toggle">
            <button
              type="button"
              className="flash-kv-link"
              onClick={() => setShowTokenAuth((v) => !v)}
            >
              {showTokenAuth ? "Use 6-digit Pairing PIN instead" : "Have a LAN API Key / Bearer token instead?"}
            </button>
          </div>
        </section>
      </div>
    );
  }

  const pcName = statusData?.pcName ?? profile.pcName;
  const activeModelLabel = activeServer?.modelName || statusData?.agent.model || "No active PC model";
  const showSwarm = mode === "swarm" || Boolean(swarmState);

  return (
    <div className="remote-agent-pane">
      {/* Live PC Connection & GPU/Model Header */}
      <section className="remote-pc-topbar" aria-label="Remote Desktop PC status">
        <div className="remote-pc-identity">
          <span className={`agent-conn-pill ${streamConnected ? "online" : "starting"}`}>
            <i />
            {streamConnected ? pcName : "Reconnecting…"}
          </span>
          <span className="remote-pc-model-badge" title={activeModelLabel}>
            <Cpu size={12} />
            {activeModelLabel}
            {liveDecodeTps > 0 && <em>{liveDecodeTps.toFixed(1)} tok/s</em>}
          </span>
          {gpuBadgeText && (
            <span className="remote-pc-gpu-badge" title={gpuBadgeText}>
              <Activity size={12} />
              {gpuBadgeText}
              {gpuPrimary?.temperatureC !== undefined && gpuPrimary?.temperatureC !== null && (
                <em>{gpuPrimary.temperatureC}°C</em>
              )}
            </span>
          )}
        </div>

        <div className="remote-pc-drawer-btns">
          <button
            type="button"
            className={activeDrawer === "telemetry" ? "active-filter" : ""}
            onClick={() => setActiveDrawer((d) => (d === "telemetry" ? "none" : "telemetry"))}
            aria-expanded={activeDrawer === "telemetry"}
            title="Live PC GPU & ESE telemetry"
          >
            <Activity size={14} />
            <span>GPU</span>
          </button>
          <button
            type="button"
            className={activeDrawer === "sessions" ? "active-filter" : ""}
            onClick={() => {
              const next = activeDrawer === "sessions" ? "none" : "sessions";
              setActiveDrawer(next);
              if (next === "sessions" && creds) {
                void listLanAgentSessions(native, creds)
                  .then((res) => setSessions(res.sessions ?? []))
                  .catch(() => undefined);
              }
            }}
            aria-expanded={activeDrawer === "sessions"}
            title="Switch or create PC agent sessions"
          >
            <History size={14} />
            <span>Sessions</span>
            {sessions.length > 0 && <em className="agent-count-badge">{sessions.length}</em>}
          </button>
          <button
            type="button"
            className={activeDrawer === "settings" ? "active-filter" : ""}
            onClick={() => setActiveDrawer((d) => (d === "settings" ? "none" : "settings"))}
            aria-expanded={activeDrawer === "settings"}
            title="Workspace & PC connection"
          >
            <Settings2 size={14} />
          </button>
        </div>
      </section>

      {/* Expandable Live PC GPU & Server Telemetry Drawer */}
      {activeDrawer === "telemetry" && (
        <section className="remote-drawer" aria-label="Live PC GPU and server telemetry">
          <div className="remote-drawer-head">
            <strong>
              <Activity size={14} /> Live PC Telemetry · {pcName}
            </strong>
            <div className="remote-drawer-actions">
              <button
                type="button"
                onClick={() => creds && void fetchLanTelemetry(native, creds).then(setTelemetryData).catch(() => undefined)}
              >
                <RefreshCw size={12} /> Refresh
              </button>
              <button type="button" className="icon-button" onClick={() => setActiveDrawer("none")} aria-label="Close telemetry">
                <X size={14} />
              </button>
            </div>
          </div>

          <div className="remote-telem-grid">
            {(telemetryData?.hardware.gpus ?? statusData?.hardware.gpus ?? []).length > 0 ? (
              (telemetryData?.hardware.gpus ?? statusData?.hardware.gpus ?? []).map((gpu, idx) => {
                const vramPct = gpu.vramTotalMib > 0 ? Math.min(100, (gpu.vramUsedMib / gpu.vramTotalMib) * 100) : 0;
                return (
                  <div key={`${gpu.name}-${idx}`} className="remote-telem-card">
                    <div className="remote-telem-card-top">
                      <strong>{gpu.name}</strong>
                      <span>
                        {gpu.utilizationPct !== undefined && gpu.utilizationPct !== null ? `${gpu.utilizationPct}%` : ""}
                        {gpu.temperatureC !== undefined && gpu.temperatureC !== null ? ` · ${gpu.temperatureC}°C` : ""}
                      </span>
                    </div>
                    <div className="mc-bar">
                      <span className="bar-sky" style={{ width: `${vramPct}%` }} />
                    </div>
                    <small>
                      VRAM {fmtMibAsGib(gpu.vramUsedMib)} / {fmtMibAsGib(gpu.vramTotalMib)} ({vramPct.toFixed(0)}%)
                    </small>
                  </div>
                );
              })
            ) : (
              <div className="remote-telem-card">
                <div className="remote-telem-card-top">
                  <strong>Host Compute</strong>
                  <span>{statusData?.hardware.logicalCpus ?? 0} threads</span>
                </div>
                <small>No NVIDIA GPU telemetry reported (CPU / Vulkan / Apple Silicon mode).</small>
              </div>
            )}

            <div className="remote-telem-card">
              <div className="remote-telem-card-top">
                <strong>
                  <HardDrive size={12} /> PC Server &amp; RAM
                </strong>
                <span className={`agent-conn-pill ${activeServer?.ready ? "online" : "offline"}`}>
                  <i />
                  {activeServer?.ready ? "Ready" : activeServer?.active ? "Starting" : "Idle"}
                </span>
              </div>
              <small>
                Model: <b>{activeModelLabel}</b>
                {activeServer?.context ? ` · ctx ${activeServer.context.toLocaleString()}` : ""}
              </small>
              <small>
                Host RAM: {fmtGib((telemetryData?.hardware.ramTotalBytes ?? statusData?.hardware.ramTotalBytes ?? 0) - (telemetryData?.hardware.ramAvailableBytes ?? statusData?.hardware.ramAvailableBytes ?? 0))} / {fmtGib(telemetryData?.hardware.ramTotalBytes ?? statusData?.hardware.ramTotalBytes ?? 0)}
              </small>
            </div>
          </div>

          {liveEseTelemetry && (
            <div className="remote-ese-metrics">
              <div>
                <dt>Decode</dt>
                <dd>{liveDecodeTps.toFixed(1)} tok/s</dd>
              </div>
              <div>
                <dt>Prefill</dt>
                <dd>{(liveEseTelemetry.throughput?.prompt_tps ?? 0).toFixed(0)} tok/s</dd>
              </div>
              <div>
                <dt>MoE L1 / L2</dt>
                <dd>
                  {liveEseTelemetry.experts?.active
                    ? `${fmtPct(liveEseTelemetry.experts.l1_hit_ratio)} / ${fmtPct(liveEseTelemetry.experts.l2_hit_ratio)}`
                    : "Dense"}
                </dd>
              </div>
              <div>
                <dt>Radix Saved</dt>
                <dd>{(liveEseTelemetry.radix?.cow_tokens_saved ?? 0).toLocaleString()} tok</dd>
              </div>
              <div>
                <dt>Slots</dt>
                <dd>
                  <Database size={11} /> {liveEseTelemetry.counts?.processing ?? 0}/{(liveEseTelemetry.slots ?? []).length}
                </dd>
              </div>
              <div>
                <dt>Peak RSS</dt>
                <dd>{fmtGib(liveEseTelemetry.process?.peak_rss_bytes ?? 0)}</dd>
              </div>
            </div>
          )}
        </section>
      )}

      {/* Expandable Sessions Switcher Drawer */}
      {activeDrawer === "sessions" && (
        <section className="remote-drawer" aria-label="PC agent sessions">
          <div className="remote-drawer-head">
            <strong>
              <History size={14} /> Desktop Agent Sessions
            </strong>
            <div className="remote-drawer-actions">
              <button type="button" className="primary" onClick={() => void handleNewSession()} disabled={running}>
                <Plus size={13} /> New Session
              </button>
              <button type="button" className="icon-button" onClick={() => setActiveDrawer("none")} aria-label="Close sessions">
                <X size={14} />
              </button>
            </div>
          </div>
          <div className="remote-sessions-list">
            {sessions.length > 0 ? (
              sessions.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className={`remote-session-row ${s.id === activeSessionId ? "active" : ""}`}
                  onClick={() => void handleSwitchSession(s.id)}
                  disabled={running}
                >
                  <div className="remote-session-main">
                    <strong>{s.title}</strong>
                    <small>
                      {s.mode.toUpperCase()} · {s.messageCount} msgs
                      {s.workspace ? ` · ${formatDisplayPath(s.workspace)}` : ""}
                    </small>
                  </div>
                  {s.running && <span className="agent-phase-pill">running</span>}
                  {s.id === activeSessionId && !s.running && <span className="agent-phase-pill phase-done">active</span>}
                </button>
              ))
            ) : (
              <div className="agent-memory-empty">No Desktop sessions yet. Send a prompt below to start one.</div>
            )}
          </div>
        </section>
      )}

      {/* Expandable Workspace & Connection Settings Drawer */}
      {activeDrawer === "settings" && (
        <section className="remote-drawer" aria-label="PC workspace and connection settings">
          <div className="remote-drawer-head">
            <strong>
              <FolderOpen size={14} /> PC Workspace &amp; Connection
            </strong>
            <button type="button" className="icon-button" onClick={() => setActiveDrawer("none")} aria-label="Close settings">
              <X size={14} />
            </button>
          </div>
          <div className="remote-ws-row">
            <input
              value={workspaceInput}
              onChange={(e) => setWorkspaceInput(e.target.value)}
              placeholder="/path/to/pc/workspace"
              aria-label="Desktop workspace path"
              disabled={running || workspaceBusy}
            />
            <button
              type="button"
              className="primary"
              onClick={() => void handleApplyWorkspace()}
              disabled={running || workspaceBusy || !workspaceInput.trim()}
            >
              {workspaceBusy ? <Loader2 size={13} className="spin" /> : <Check size={13} />}
              Apply
            </button>
          </div>
          {workspaceNotice && <div className="hotspot-profile-notice">{workspaceNotice}</div>}
          {(statusData?.agent.recentWorkspaces ?? []).length > 0 && (
            <div className="hotspot-profile-chips">
              {(statusData?.agent.recentWorkspaces ?? []).map((ws) => (
                <button
                  key={ws}
                  type="button"
                  className={`profile-chip ${ws === workspaceInput ? "active" : ""}`}
                  onClick={() => setWorkspaceInput(ws)}
                  disabled={running}
                >
                  {formatDisplayPath(ws)}
                </button>
              ))}
            </div>
          )}
          <div className="remote-conn-footer">
            <code>{profile.baseUrl}</code>
            <div className="remote-drawer-actions">
              <button type="button" onClick={() => creds && void syncFullState(creds)}>
                <RefreshCw size={12} /> Sync
              </button>
              <button type="button" className="agent-deny-btn" onClick={() => disconnectPc(true)}>
                <Unplug size={12} /> Unpair PC
              </button>
            </div>
          </div>
        </section>
      )}

      {/* Compact Controls Strip: Mode · Swarm Workers · Approval */}
      <section className="remote-controls-bar" aria-label="Remote agent mode and approval">
        <div className="agent-segmented" role="radiogroup" aria-label="Execution mode">
          <button
            type="button"
            role="radio"
            aria-checked={mode === "agent"}
            className={mode === "agent" ? "active" : ""}
            onClick={() => {
              setMode("agent");
              void syncControlPatch({ mode: "agent" });
            }}
            disabled={running}
          >
            <Bot size={13} /> Agent
          </button>
          <button
            type="button"
            role="radio"
            aria-checked={mode === "swarm"}
            className={mode === "swarm" ? "active" : ""}
            onClick={() => {
              setMode("swarm");
              void syncControlPatch({ mode: "swarm" });
            }}
            disabled={running}
          >
            <Users size={13} /> Swarm
          </button>
          <button
            type="button"
            role="radio"
            aria-checked={mode === "chat"}
            className={mode === "chat" ? "active" : ""}
            onClick={() => {
              setMode("chat");
              void syncControlPatch({ mode: "chat" });
            }}
            disabled={running}
          >
            <MessageSquare size={13} /> Chat
          </button>
        </div>

        {mode === "swarm" && (
          <label className="agent-workers-control">
            <span>W</span>
            <select
              value={swarmWorkers}
              onChange={(e) => {
                const n = Number(e.target.value);
                setSwarmWorkers(n);
                void syncControlPatch({ swarmWorkers: n });
              }}
              disabled={running}
              aria-label="Swarm worker count"
            >
              {[2, 3, 4, 5, 6, 7, 8].map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </label>
        )}

        <label className="agent-approval-select">
          <ShieldCheck size={13} aria-hidden="true" />
          <select
            value={approval}
            onChange={(e) => {
              const next = e.target.value as AgentApprovalMode;
              setApproval(next);
              void syncControlPatch({ approval: next });
            }}
            aria-label="PC tool approval policy"
          >
            <option value="auto_read">Ask Writes</option>
            <option value="autonomous">Autonomous</option>
            <option value="ask_all">Ask All</option>
          </select>
        </label>
      </section>

      {bannerError && (
        <div className="agent-inline-alert" role="alert">
          {streamConnected ? <AlertTriangle size={14} /> : <WifiOff size={14} />}
          <span>{bannerError}</span>
          <button type="button" className="dismiss-notice" onClick={() => setBannerError(undefined)} aria-label="Dismiss error">
            <X size={13} />
          </button>
        </div>
      )}

      {/* Sticky Pending Approvals Banner for Mobile */}
      {pendingApprovals.length > 0 && (
        <section className="remote-pending-banner" aria-label="Pending PC tool approvals">
          {pendingApprovals.slice(0, 2).map((p) => (
            <div key={p.id} className="remote-pending-row">
              <div className="remote-pending-info">
                <ShieldAlert size={14} />
                <div>
                  <strong>{p.tool}</strong>
                  <small>{p.summary}</small>
                </div>
              </div>
              <div className="agent-approval-actions">
                <button type="button" className="agent-deny-btn" onClick={() => void handleApproveTool(p.id, false)}>
                  <X size={13} /> Deny
                </button>
                <button type="button" className="primary" onClick={() => void handleApproveTool(p.id, true)}>
                  <Check size={13} /> Approve
                </button>
              </div>
            </div>
          ))}
        </section>
      )}

      {/* Dynamic Swarm Board */}
      {showSwarm && (
        <section className="agent-swarm-panel" aria-label="Desktop swarm board">
          <div className="agent-swarm-head">
            <div className="agent-swarm-title">
              <Layers size={14} />
              <strong>PC Swarm</strong>
              <span className={`agent-phase-pill phase-${swarmState?.phase ?? "idle"}`}>
                {swarmState?.phase ?? "ready"}
              </span>
            </div>
            <span className="agent-swarm-pct">
              {swarmState ? `${Math.round(swarmState.progress * 100)}%` : `${swarmWorkers} workers`}
            </span>
          </div>
          <div className="progress-track agent-swarm-progress">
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
                    {worker.tok_s > 0 && <small>{worker.tok_s.toFixed(1)} t/s</small>}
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
            <div className="agent-board-feed">
              {swarmState.board.slice(-4).map((msg) => (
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
      <div className="agent-timeline remote-timeline" role="log" aria-live="polite" aria-label="Remote PC Agent timeline">
        {messages.length > 0 ? (
          messages.map((message) => (
            <article key={message.id} className={`agent-message ${message.role}`}>
              <span className="chat-avatar" aria-hidden="true">
                {message.role === "user" ? (
                  <User size={15} />
                ) : message.mode === "swarm" ? (
                  <Users size={15} />
                ) : (
                  <Bot size={15} />
                )}
              </span>
              <div className="agent-message-body">
                <div className="agent-message-header">
                  <strong>
                    {message.role === "user"
                      ? "You"
                      : message.mode === "swarm"
                        ? `${pcName} Swarm`
                        : message.mode === "chat"
                          ? `${pcName} Chat`
                          : `${pcName} Agent`}
                  </strong>
                  {message.role === "assistant" && message.elapsedS !== undefined && (
                    <small className="agent-turn-meta">
                      {message.cancelled
                        ? "Stopped"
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

                {message.tools && message.tools.length > 0 && (
                  <div className="agent-tool-list">
                    {message.tools.map((tool) => (
                      <RemoteToolCallCard
                        key={tool.id}
                        entry={tool}
                        onApprove={(id, allow) => void handleApproveTool(id, allow)}
                      />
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
                  (!message.tools || message.tools.length === 0) ? (
                  <span className="typing-indicator">
                    <i />
                    <i />
                    <i />
                    <span className="sr-only">Desktop PC Agent working</span>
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
            <h2>Connected to {pcName}</h2>
            <p>
              Dispatch coding tasks, shell checks, and multi-worker swarms directly to your Desktop PC GPU over LAN.
              {workspaceInput && (
                <>
                  <br />
                  <code>{formatDisplayPath(workspaceInput)}</code>
                </>
              )}
            </p>
            <div className="agent-starter-chips">
              {MOBILE_STARTER_CHIPS.map((chip) => (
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

      {/* Mobile-First Bottom Composer */}
      <form
        className="agent-composer remote-composer"
        onSubmit={(event) => {
          event.preventDefault();
          void handleSendPrompt(draft);
        }}
      >
        <textarea
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              void handleSendPrompt(draft);
            }
          }}
          placeholder={
            mode === "swarm"
              ? `Send a ${swarmWorkers}-worker Swarm task to ${pcName}…`
              : mode === "chat"
                ? `Message ${pcName}…`
                : `Send an ESE Agent task to ${pcName}…`
          }
          aria-label="Remote PC Agent prompt"
          rows={2}
          disabled={running || sending}
        />
        <div className="agent-composer-footer">
          <div className="agent-telemetry-readout">
            <span>{workspaceInput ? formatDisplayPath(workspaceInput).split(/[\\/]/).pop() || pcName : pcName}</span>
            {pendingApprovals.length > 0 && (
              <span className="agent-pending-pill">{pendingApprovals.length} awaiting approval</span>
            )}
          </div>
          <div className="agent-composer-actions">
            {running ? (
              <button
                type="button"
                className="chat-stop"
                onClick={() => void handleStopRun()}
              >
                <StopCircle size={15} /> Stop
              </button>
            ) : (
              <button
                type="submit"
                className="primary"
                disabled={sending || !draft.trim() || !streamConnected}
              >
                {sending ? <Loader2 size={15} className="spin" /> : <Send size={15} />}
                Send
              </button>
            )}
          </div>
        </div>
      </form>
    </div>
  );
}
