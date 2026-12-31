import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type {
  AgentApprovalMode,
  AgentMode,
  LanAgentSessionDetail,
  LanAgentSessionSummary,
  LanAgentStatusResponse,
  LanPendingApproval,
  LanRemotePairResult,
  LanRemotePingResult,
  LanSequencedEvent,
  LanTelemetryResponse,
} from "./types";

export const DEFAULT_LAN_REMOTE_PORT = 8765;

export interface ParsedLanPairing {
  host: string;
  port: number;
  baseUrl: string;
  pin?: string;
  token?: string;
}

export interface LanRunTaskPayload {
  prompt: string;
  mode?: AgentMode;
  approval?: AgentApprovalMode;
  swarmWorkers?: number;
  workspace?: string;
  model?: string;
  sessionId?: string;
  turnId?: string;
}

export interface LanRunTaskResult {
  ok: boolean;
  sessionId: string;
  turnId: string;
  mode: AgentMode;
  workspace: string;
  model: string;
  latestSeq: number;
}

export interface LanPollEventsResult {
  ok: boolean;
  latestSeq: number;
  running: boolean;
  activeSessionId: string;
  activeTurnId?: string | null;
  events: LanSequencedEvent[];
}

export interface LanSessionDetailResponse {
  ok: boolean;
  active: boolean;
  running: boolean;
  pendingApprovals: LanPendingApproval[];
  session: LanAgentSessionDetail;
}

export interface LanConnectionCredentials {
  baseUrl: string;
  token: string;
}

/**
 * Normalize a Desktop LAN Control host/URL into `http://<host>:<port>` (or `https://<host>`).
 */
export function normalizeLanControlUrl(raw: string, defaultPort = DEFAULT_LAN_REMOTE_PORT): string {
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new Error("Desktop PC address cannot be empty.");
  }

  let withScheme = trimmed;
  if (trimmed.includes("://")) {
    const lower = trimmed.toLowerCase();
    if (!lower.startsWith("http://") && !lower.startsWith("https://")) {
      throw new Error("Desktop PC address must use http:// or https://.");
    }
  } else {
    withScheme = `http://${trimmed}`;
  }

  const noTrailing = withScheme.replace(/\/+$/, "");
  const schemeEnd = noTrailing.indexOf("://") + 3;
  const scheme = noTrailing.slice(0, schemeEnd);
  const rest = noTrailing.slice(schemeEnd);
  const authority = (rest.split("/")[0] ?? "").trim();
  if (!authority) {
    throw new Error("Desktop PC address is missing a hostname or IP.");
  }

  const hasPort = authority.startsWith("[")
    ? authority.includes("]:")
    : authority.includes(":");
  if (hasPort || scheme.toLowerCase() === "https://") {
    return `${scheme}${authority}`;
  }
  return `${scheme}${authority}:${defaultPort}`;
}

export function buildLanPairingCode(host: string, port: number, pin: string): string {
  const cleanHost = host.trim();
  const cleanPin = pin.replace(/\s+/g, "");
  return `ese-lan://pair?host=${encodeURIComponent(cleanHost)}&port=${encodeURIComponent(String(port))}&pin=${encodeURIComponent(cleanPin)}`;
}

/**
 * Parse a copied pairing URI (`ese-lan://pair?host=...&port=8765&pin=123456`),
 * JSON pairing payload, or `host:port#pin` shorthand into structured connection fields.
 */
export function parseLanPairingInput(raw: string): ParsedLanPairing | null {
  const text = raw.trim();
  if (!text) return null;

  // 1. ese-lan://pair?host=...&port=...&pin=...
  if (text.toLowerCase().startsWith("ese-lan://")) {
    try {
      const normalized = text.replace(/^ese-lan:\/\//i, "http://");
      const url = new URL(normalized);
      const host = (url.searchParams.get("host") || "").trim();
      const portNum = Number(url.searchParams.get("port") || DEFAULT_LAN_REMOTE_PORT);
      const port = Number.isFinite(portNum) && portNum > 0 && portNum <= 65535 ? Math.round(portNum) : DEFAULT_LAN_REMOTE_PORT;
      const pin = (url.searchParams.get("pin") || "").trim() || undefined;
      const token = (url.searchParams.get("token") || "").trim() || undefined;
      if (!host) return null;
      return {
        host,
        port,
        baseUrl: normalizeLanControlUrl(`${host}:${port}`, port),
        pin,
        token,
      };
    } catch {
      return null;
    }
  }

  // 2. JSON object: {"host":"...","port":8765,"pin":"123456"}
  if (text.startsWith("{") && text.endsWith("}")) {
    try {
      const obj = JSON.parse(text) as Record<string, unknown>;
      const host = typeof obj.host === "string" ? obj.host.trim() : "";
      const portNum = Number(obj.port ?? DEFAULT_LAN_REMOTE_PORT);
      const port = Number.isFinite(portNum) && portNum > 0 && portNum <= 65535 ? Math.round(portNum) : DEFAULT_LAN_REMOTE_PORT;
      const pin = typeof obj.pin === "string" ? obj.pin.trim() : undefined;
      const token = typeof obj.token === "string" ? obj.token.trim() : undefined;
      if (!host) return null;
      return {
        host,
        port,
        baseUrl: normalizeLanControlUrl(`${host}:${port}`, port),
        pin,
        token,
      };
    } catch {
      return null;
    }
  }

  // 3. host:port#pin
  const hashIdx = text.indexOf("#");
  if (hashIdx > 0) {
    const left = text.slice(0, hashIdx).trim();
    const pin = text.slice(hashIdx + 1).trim();
    try {
      const baseUrl = normalizeLanControlUrl(left, DEFAULT_LAN_REMOTE_PORT);
      const url = new URL(baseUrl);
      const port = Number(url.port || DEFAULT_LAN_REMOTE_PORT);
      return {
        host: url.hostname,
        port,
        baseUrl,
        pin: pin || undefined,
      };
    } catch {
      return null;
    }
  }

  return null;
}

function isTauriNative(native: boolean): boolean {
  return native && typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

async function httpJson<T>(
  native: boolean,
  baseUrl: string,
  path: string,
  method: "GET" | "POST",
  token?: string,
  body?: Record<string, unknown>,
): Promise<T> {
  const root = normalizeLanControlUrl(baseUrl);
  if (isTauriNative(native)) {
    return invoke<T>("lan_remote_request", {
      baseUrl: root,
      path,
      method,
      token: token?.trim() || null,
      body: body ?? null,
    });
  }

  const headers: Record<string, string> = { Accept: "application/json" };
  if (token?.trim()) {
    headers.Authorization = `Bearer ${token.trim()}`;
  }
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  const resp = await fetch(`${root}${path}`, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
    cache: "no-store",
  });
  const text = await resp.text();
  let parsed: Record<string, unknown> = {};
  try {
    parsed = text ? (JSON.parse(text) as Record<string, unknown>) : {};
  } catch {
    // Non-JSON error body
  }
  if (!resp.ok) {
    const errMsg = typeof parsed.error === "string" && parsed.error.trim()
      ? parsed.error.trim()
      : text.slice(0, 200) || resp.statusText;
    throw new Error(`HTTP ${resp.status}: ${errMsg}`);
  }
  return parsed as T;
}

export async function pingLanHost(native: boolean, baseUrl: string): Promise<LanRemotePingResult> {
  const root = normalizeLanControlUrl(baseUrl);
  if (isTauriNative(native)) {
    return invoke<LanRemotePingResult>("lan_remote_ping", { baseUrl: root });
  }
  return httpJson<LanRemotePingResult>(false, root, "/api/lan/ping", "GET");
}

export async function pairLanHost(
  native: boolean,
  baseUrl: string,
  pin: string,
  deviceName: string,
): Promise<LanRemotePairResult> {
  const root = normalizeLanControlUrl(baseUrl);
  if (isTauriNative(native)) {
    return invoke<LanRemotePairResult>("lan_remote_pair", {
      baseUrl: root,
      pin: pin.trim(),
      deviceName: deviceName.trim() || "Android Studio",
    });
  }
  return httpJson<LanRemotePairResult>(false, root, "/api/lan/pair", "POST", undefined, {
    pin: pin.trim(),
    deviceName: deviceName.trim() || "Android Studio",
  });
}

export function fetchLanAgentStatus(
  native: boolean,
  creds: LanConnectionCredentials,
): Promise<LanAgentStatusResponse> {
  return httpJson<LanAgentStatusResponse>(native, creds.baseUrl, "/api/lan/agent/status", "GET", creds.token);
}

export function fetchLanTelemetry(
  native: boolean,
  creds: LanConnectionCredentials,
): Promise<LanTelemetryResponse> {
  return httpJson<LanTelemetryResponse>(native, creds.baseUrl, "/api/lan/telemetry", "GET", creds.token);
}

export function listLanAgentSessions(
  native: boolean,
  creds: LanConnectionCredentials,
): Promise<{ ok: boolean; activeSessionId: string; sessions: LanAgentSessionSummary[] }> {
  return httpJson(native, creds.baseUrl, "/api/lan/agent/sessions", "GET", creds.token);
}

export function getLanAgentSession(
  native: boolean,
  creds: LanConnectionCredentials,
  sessionId: string,
): Promise<LanSessionDetailResponse> {
  return httpJson(
    native,
    creds.baseUrl,
    `/api/lan/agent/sessions/${encodeURIComponent(sessionId)}`,
    "GET",
    creds.token,
  );
}

export function createLanAgentSession(
  native: boolean,
  creds: LanConnectionCredentials,
  title?: string,
): Promise<{ ok: boolean; session: LanAgentSessionSummary }> {
  return httpJson(native, creds.baseUrl, "/api/lan/agent/sessions", "POST", creds.token, title ? { title } : {});
}

export function activateLanAgentSession(
  native: boolean,
  creds: LanConnectionCredentials,
  sessionId: string,
): Promise<{ ok: boolean; session: LanAgentSessionDetail }> {
  return httpJson(
    native,
    creds.baseUrl,
    `/api/lan/agent/sessions/${encodeURIComponent(sessionId)}/activate`,
    "POST",
    creds.token,
    {},
  );
}

export function runLanAgentTask(
  native: boolean,
  creds: LanConnectionCredentials,
  payload: LanRunTaskPayload,
): Promise<LanRunTaskResult> {
  return httpJson(
    native,
    creds.baseUrl,
    "/api/lan/agent/run",
    "POST",
    creds.token,
    payload as unknown as Record<string, unknown>,
  );
}

export function stopLanAgentTask(
  native: boolean,
  creds: LanConnectionCredentials,
): Promise<{ ok: boolean; stopped: boolean }> {
  return httpJson(native, creds.baseUrl, "/api/lan/agent/stop", "POST", creds.token, {});
}

export function approveLanAgentTool(
  native: boolean,
  creds: LanConnectionCredentials,
  id: string,
  allow: boolean,
): Promise<{ ok: boolean; id: string; allow: boolean }> {
  return httpJson(native, creds.baseUrl, "/api/lan/agent/approve", "POST", creds.token, { id, allow });
}

export function setLanAgentWorkspace(
  native: boolean,
  creds: LanConnectionCredentials,
  path: string,
): Promise<{ ok: boolean; workspace: string; recentWorkspaces: string[] }> {
  return httpJson(native, creds.baseUrl, "/api/lan/agent/workspace", "POST", creds.token, { path });
}

export function configureLanAgent(
  native: boolean,
  creds: LanConnectionCredentials,
  patch: {
    mode?: AgentMode;
    approval?: AgentApprovalMode;
    swarmWorkers?: number;
    workspace?: string;
    model?: string;
  },
): Promise<{ ok: boolean }> {
  return httpJson(
    native,
    creds.baseUrl,
    "/api/lan/agent/configure",
    "POST",
    creds.token,
    patch as Record<string, unknown>,
  );
}

export function pollLanAgentEvents(
  native: boolean,
  creds: LanConnectionCredentials,
  since: number,
): Promise<LanPollEventsResult> {
  return httpJson(
    native,
    creds.baseUrl,
    `/api/lan/agent/events?mode=poll&since=${Math.max(0, Math.floor(since))}`,
    "GET",
    creds.token,
  );
}

export interface LanEventSubscriptionHandlers {
  onEvent: (ev: LanSequencedEvent) => void;
  onStateChange: (state: { connected: boolean; unauthorized: boolean; error?: string }) => void;
}

/**
 * Subscribe to live Desktop Agent SSE events with automatic reconnection and sequence replay.
 * Uses Rust reqwest SSE bridge on native Tauri (Android + Desktop) and browser EventSource when `!native`.
 */
export function subscribeLanAgentEvents(
  native: boolean,
  creds: LanConnectionCredentials,
  initialSince: number,
  handlers: LanEventSubscriptionHandlers,
): () => void {
  let disposed = false;
  let lastSeq = Math.max(0, Math.floor(initialSince));
  let reconnectTimer: number | undefined;

  if (isTauriNative(native)) {
    const streamId = `lan-${Math.random().toString(36).slice(2, 10)}`;
    const cleanups: Array<() => void> = [];

    const startNative = () => {
      if (disposed) return;
      void invoke("lan_remote_stream_start", {
        streamId,
        baseUrl: normalizeLanControlUrl(creds.baseUrl),
        token: creds.token,
        since: lastSeq,
      }).catch((err) => {
        if (disposed) return;
        handlers.onStateChange({ connected: false, unauthorized: false, error: String(err) });
        reconnectTimer = window.setTimeout(startNative, 2500);
      });
    };

    void listen<{
      streamId: string;
      seq: number;
      timestampMs: number;
      sessionId: string;
      event: LanSequencedEvent["event"];
    }>("lan-remote-event", ({ payload }) => {
      if (disposed || payload.streamId !== streamId) return;
      if (payload.seq > lastSeq) {
        lastSeq = payload.seq;
      }
      handlers.onEvent({
        seq: payload.seq,
        timestampMs: payload.timestampMs,
        sessionId: payload.sessionId,
        event: payload.event,
      });
    }).then((fn) => {
      if (disposed) fn();
      else cleanups.push(fn);
    });

    void listen<{
      streamId: string;
      connected: boolean;
      unauthorized: boolean;
      error?: string;
    }>("lan-remote-stream-state", ({ payload }) => {
      if (disposed || payload.streamId !== streamId) return;
      handlers.onStateChange({
        connected: payload.connected,
        unauthorized: payload.unauthorized,
        error: payload.error,
      });
      if (!payload.connected && !payload.unauthorized && !disposed) {
        window.clearTimeout(reconnectTimer);
        reconnectTimer = window.setTimeout(startNative, 2200);
      }
    }).then((fn) => {
      if (disposed) fn();
      else cleanups.push(fn);
    });

    startNative();

    return () => {
      disposed = true;
      window.clearTimeout(reconnectTimer);
      cleanups.forEach((fn) => fn());
      void invoke("lan_remote_stream_stop", { streamId }).catch(() => undefined);
    };
  }

  // Browser EventSource fallback for non-Tauri preview/dev mode
  let source: EventSource | null = null;
  const connectBrowser = () => {
    if (disposed) return;
    try {
      const root = normalizeLanControlUrl(creds.baseUrl);
      const url = `${root}/api/lan/agent/events?since=${lastSeq}&token=${encodeURIComponent(creds.token)}`;
      source = new EventSource(url);
      source.addEventListener("connected", () => {
        if (!disposed) {
          handlers.onStateChange({ connected: true, unauthorized: false });
        }
      });
      source.addEventListener("agent", (msg) => {
        if (disposed) return;
        try {
          const parsed = JSON.parse((msg as MessageEvent).data) as LanSequencedEvent;
          if (parsed.seq > lastSeq) {
            lastSeq = parsed.seq;
          }
          handlers.onEvent(parsed);
        } catch {
          // Ignore malformed event
        }
      });
      source.onerror = () => {
        if (disposed) return;
        source?.close();
        source = null;
        handlers.onStateChange({ connected: false, unauthorized: false, error: "Reconnecting to Desktop PC…" });
        reconnectTimer = window.setTimeout(connectBrowser, 2500);
      };
    } catch (err) {
      handlers.onStateChange({ connected: false, unauthorized: false, error: String(err) });
    }
  };

  connectBrowser();

  return () => {
    disposed = true;
    window.clearTimeout(reconnectTimer);
    source?.close();
    source = null;
  };
}
