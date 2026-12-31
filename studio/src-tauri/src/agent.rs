#![cfg_attr(target_os = "android", allow(dead_code))]

use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Emitter};
use uuid::Uuid;

const MAX_EVENT_LOG: usize = 2000;
const MAX_STORED_SESSIONS: usize = 30;
const MAX_MESSAGES_PER_SESSION: usize = 200;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentConfigureRequest {
    pub endpoint: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub workspace: Option<String>,
    #[serde(default = "default_agent_mode")]
    pub mode: String,
    #[serde(default = "default_approval_mode")]
    pub approval: String,
    #[serde(default)]
    pub swarm_workers: Option<u32>,
}

fn default_agent_mode() -> String {
    "agent".into()
}

fn default_approval_mode() -> String {
    "auto_read".into()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RemoteProbeResult {
    pub reachable: bool,
    pub base_url: String,
    pub models: Vec<String>,
    pub active_model: Option<String>,
    pub latency_ms: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct AgentTurnTelemetry {
    pub tokens: u64,
    pub tok_per_sec: f64,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentToolCallRecord {
    pub id: String,
    pub turn_id: String,
    pub tool: String,
    #[serde(default)]
    pub args: serde_json::Value,
    pub summary: String,
    pub risk: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentSessionMessage {
    pub id: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub tools: Vec<AgentToolCallRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tok_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancelled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default)]
    pub created_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PendingApprovalRecord {
    pub id: String,
    pub turn_id: String,
    pub session_id: String,
    pub tool: String,
    #[serde(default)]
    pub args: serde_json::Value,
    pub summary: String,
    pub risk: String,
    pub requested_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentSessionRecord {
    pub id: String,
    pub title: String,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    #[serde(default)]
    pub workspace: String,
    #[serde(default = "default_agent_mode")]
    pub mode: String,
    #[serde(default = "default_approval_mode")]
    pub approval: String,
    #[serde(default = "default_swarm_workers")]
    pub swarm_workers: u32,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub endpoint: String,
    #[serde(default)]
    pub messages: Vec<AgentSessionMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swarm: Option<serde_json::Value>,
    #[serde(default)]
    pub last_telemetry: AgentTurnTelemetry,
}

fn default_swarm_workers() -> u32 {
    4
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentSessionSummary {
    pub id: String,
    pub title: String,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub workspace: String,
    pub mode: String,
    pub model: String,
    pub message_count: usize,
    pub running: bool,
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SequencedAgentEvent {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub session_id: String,
    pub event: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentSnapshotStatus {
    pub bridge_ready: bool,
    pub bridge_version: String,
    pub running: bool,
    pub active_turn_id: Option<String>,
    pub active_session_id: String,
    pub workspace: String,
    pub recent_workspaces: Vec<String>,
    pub endpoint: String,
    pub model: String,
    pub mode: String,
    pub approval: String,
    pub swarm_workers: u32,
    pub memory_count: u64,
    pub pending_approvals: Vec<PendingApprovalRecord>,
    pub last_telemetry: AgentTurnTelemetry,
    pub swarm: Option<serde_json::Value>,
    pub latest_seq: u64,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn summarize_tool_target(tool: &str, args: &serde_json::Value) -> String {
    if let Some(obj) = args.as_object() {
        for key in ["path", "command", "url", "pattern"] {
            if let Some(val) = obj.get(key).and_then(|v| v.as_str()) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return trimmed.chars().take(120).collect();
                }
            }
        }
    }
    tool.to_owned()
}

fn infer_tool_risk(tool: &str) -> &'static str {
    match tool {
        "edit_file" | "multi_edit" | "write_file" | "git_checkpoint" => "write",
        "run_shell" | "bg_job" | "run_verifier" | "web_fetch" => "exec",
        _ => "read",
    }
}

fn derive_session_title(prompt: &str) -> String {
    let single_line = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = single_line.trim();
    if trimmed.is_empty() {
        return "New Session".into();
    }
    let mut title: String = trimmed.chars().take(64).collect();
    if trimmed.chars().count() > 64 {
        title.push('…');
    }
    title
}

struct AgentHubState {
    bridge_ready: bool,
    bridge_version: String,
    running: bool,
    active_turn_id: Option<String>,
    active_session_id: String,
    workspace: String,
    recent_workspaces: Vec<String>,
    endpoint: String,
    model: String,
    api_key: String,
    mode: String,
    approval: String,
    swarm_workers: u32,
    memory_count: u64,
    pending_approvals: Vec<PendingApprovalRecord>,
    last_telemetry: AgentTurnTelemetry,
    last_swarm: Option<serde_json::Value>,
    sessions: Vec<AgentSessionRecord>,
    event_log: VecDeque<SequencedAgentEvent>,
    next_seq: u64,
    loaded_from_disk: bool,
    persist_enabled: bool,
}

impl AgentHubState {
    fn new(persist_enabled: bool) -> Self {
        let mut state = Self {
            bridge_ready: false,
            bridge_version: String::new(),
            running: false,
            active_turn_id: None,
            active_session_id: String::new(),
            workspace: String::new(),
            recent_workspaces: Vec::new(),
            endpoint: String::new(),
            model: String::new(),
            api_key: String::new(),
            mode: default_agent_mode(),
            approval: default_approval_mode(),
            swarm_workers: default_swarm_workers(),
            memory_count: 0,
            pending_approvals: Vec::new(),
            last_telemetry: AgentTurnTelemetry::default(),
            last_swarm: None,
            sessions: Vec::new(),
            event_log: VecDeque::with_capacity(256),
            next_seq: 1,
            loaded_from_disk: !persist_enabled,
            persist_enabled,
        };
        state.ensure_active_session();
        state
    }

    fn ensure_loaded(&mut self) {
        if self.loaded_from_disk {
            return;
        }
        self.loaded_from_disk = true;
        if !self.persist_enabled {
            return;
        }
        if let Ok(path) = agent_sessions_file_path() {
            let loaded = load_sessions_from_path(&path);
            if !loaded.is_empty() {
                if let Some(first) = loaded.first() {
                    self.active_session_id = first.id.clone();
                    if self.workspace.is_empty() && !first.workspace.is_empty() {
                        self.workspace = first.workspace.clone();
                    }
                    for s in &loaded {
                        self.remember_workspace(&s.workspace);
                    }
                }
                self.sessions = loaded;
            }
        }
        self.ensure_active_session();
    }

    fn remember_workspace(&mut self, path: &str) {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return;
        }
        self.recent_workspaces
            .retain(|existing| existing != trimmed);
        self.recent_workspaces.insert(0, trimmed.to_owned());
        if self.recent_workspaces.len() > 8 {
            self.recent_workspaces.truncate(8);
        }
    }

    fn ensure_active_session(&mut self) -> usize {
        if let Some(idx) = self
            .sessions
            .iter()
            .position(|s| s.id == self.active_session_id)
        {
            return idx;
        }
        if !self.sessions.is_empty() {
            self.active_session_id = self.sessions[0].id.clone();
            return 0;
        }
        let now = now_ms();
        let id = format!("sess-{}", &Uuid::new_v4().to_string()[..8]);
        let session = AgentSessionRecord {
            id: id.clone(),
            title: "New Session".into(),
            created_at_ms: now,
            updated_at_ms: now,
            workspace: self.workspace.clone(),
            mode: self.mode.clone(),
            approval: self.approval.clone(),
            swarm_workers: self.swarm_workers,
            model: self.model.clone(),
            endpoint: self.endpoint.clone(),
            messages: Vec::new(),
            swarm: None,
            last_telemetry: AgentTurnTelemetry::default(),
        };
        self.sessions.insert(0, session);
        self.active_session_id = id;
        0
    }

    fn create_new_session(&mut self, custom_id: Option<String>, title: Option<String>) -> usize {
        let now = now_ms();
        let id = custom_id
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("sess-{}", &Uuid::new_v4().to_string()[..8]));
        let title = title
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "New Session".into());
        let session = AgentSessionRecord {
            id: id.clone(),
            title,
            created_at_ms: now,
            updated_at_ms: now,
            workspace: self.workspace.clone(),
            mode: self.mode.clone(),
            approval: self.approval.clone(),
            swarm_workers: self.swarm_workers,
            model: self.model.clone(),
            endpoint: self.endpoint.clone(),
            messages: Vec::new(),
            swarm: None,
            last_telemetry: AgentTurnTelemetry::default(),
        };
        self.sessions.insert(0, session);
        if self.sessions.len() > MAX_STORED_SESSIONS {
            self.sessions.truncate(MAX_STORED_SESSIONS);
        }
        self.active_session_id = id;
        self.last_swarm = None;
        self.pending_approvals.clear();
        0
    }

    fn push_event(&mut self, event: serde_json::Value) -> SequencedAgentEvent {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let item = SequencedAgentEvent {
            seq,
            timestamp_ms: now_ms(),
            session_id: self.active_session_id.clone(),
            event,
        };
        if self.event_log.len() >= MAX_EVENT_LOG {
            self.event_log.pop_front();
        }
        self.event_log.push_back(item.clone());
        item
    }

    fn persist_snapshot_if_enabled(&self) {
        if !self.persist_enabled {
            return;
        }
        if let Ok(path) = agent_sessions_file_path() {
            let _ = write_sessions_to_path(&path, &self.sessions);
        }
    }

    fn apply_bridge_event(&mut self, event: &serde_json::Value) -> bool {
        self.ensure_loaded();
        let Some(event_type) = event.get("type").and_then(|v| v.as_str()) else {
            return false;
        };
        let mut should_persist = false;
        let idx = self.ensure_active_session();

        match event_type {
            "ready" => {
                self.bridge_ready = true;
                if let Some(v) = event.get("version").and_then(|v| v.as_str()) {
                    self.bridge_version = v.to_owned();
                }
                if let Some(ws) = event.get("workspace").and_then(|v| v.as_str()) {
                    if !ws.trim().is_empty() {
                        let cleaned = ws.trim().to_owned();
                        self.workspace = cleaned.clone();
                        self.remember_workspace(&cleaned);
                        if self.sessions[idx].workspace.is_empty() {
                            self.sessions[idx].workspace = cleaned;
                        }
                    }
                }
                if let Some(ep) = event.get("endpoint").and_then(|v| v.as_str()) {
                    if !ep.trim().is_empty() {
                        self.endpoint = ep.trim().to_owned();
                        self.sessions[idx].endpoint = self.endpoint.clone();
                    }
                }
                if let Some(mode) = event.get("mode").and_then(|v| v.as_str()) {
                    if matches!(mode, "agent" | "swarm" | "chat") {
                        self.mode = mode.to_owned();
                        self.sessions[idx].mode = self.mode.clone();
                    }
                }
                if let Some(mc) = event.get("memory_count").and_then(|v| v.as_u64()) {
                    self.memory_count = mc;
                }
            }
            "turn_start" => {
                let turn_id = event
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let mode = event
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or(self.mode.as_str())
                    .to_owned();
                self.running = true;
                if !turn_id.is_empty() {
                    self.active_turn_id = Some(turn_id.clone());
                }
                let session = &mut self.sessions[idx];
                session.updated_at_ms = now_ms();
                session.mode = mode.clone();
                if !turn_id.is_empty() && !session.messages.iter().any(|m| m.id == turn_id) {
                    session.messages.push(AgentSessionMessage {
                        id: turn_id.clone(),
                        role: "assistant".into(),
                        mode: Some(mode.clone()),
                        content: String::new(),
                        reasoning: String::new(),
                        tools: Vec::new(),
                        tokens: None,
                        tok_per_sec: None,
                        elapsed_s: None,
                        cancelled: None,
                        error: None,
                        created_at_ms: now_ms(),
                    });
                    if session.messages.len() > MAX_MESSAGES_PER_SESSION {
                        let excess = session.messages.len() - MAX_MESSAGES_PER_SESSION;
                        session.messages.drain(0..excess);
                    }
                }
                if mode == "swarm" {
                    let initial = serde_json::json!({
                        "turnId": turn_id,
                        "workers": [],
                        "board": [],
                        "tasks": [],
                        "progress": 0.0,
                        "phase": "planning",
                    });
                    self.last_swarm = Some(initial.clone());
                    session.swarm = Some(initial);
                }
            }
            "thinking_delta" => {
                let turn_id = event.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let delta = event.get("delta").and_then(|v| v.as_str()).unwrap_or("");
                if !turn_id.is_empty() && !delta.is_empty() {
                    let session = &mut self.sessions[idx];
                    if let Some(msg) = session.messages.iter_mut().rev().find(|m| m.id == turn_id) {
                        msg.reasoning.push_str(delta);
                        session.updated_at_ms = now_ms();
                    }
                }
            }
            "content_delta" => {
                let turn_id = event.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let delta = event.get("delta").and_then(|v| v.as_str()).unwrap_or("");
                if !turn_id.is_empty() && !delta.is_empty() {
                    let session = &mut self.sessions[idx];
                    if let Some(msg) = session.messages.iter_mut().rev().find(|m| m.id == turn_id) {
                        msg.content.push_str(delta);
                        session.updated_at_ms = now_ms();
                    }
                }
            }
            "tool_approval_request" => {
                let call_id = event
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let turn_id = event
                    .get("turn_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let tool = event
                    .get("tool")
                    .and_then(|v| v.as_str())
                    .unwrap_or("tool")
                    .to_owned();
                let args = event
                    .get("args")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                let summary = event
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| summarize_tool_target(&tool, &args));
                let risk = event
                    .get("risk")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| infer_tool_risk(&tool))
                    .to_owned();

                if !call_id.is_empty() {
                    self.pending_approvals.retain(|p| p.id != call_id);
                    self.pending_approvals.push(PendingApprovalRecord {
                        id: call_id.clone(),
                        turn_id: turn_id.clone(),
                        session_id: self.active_session_id.clone(),
                        tool: tool.clone(),
                        args: args.clone(),
                        summary: summary.clone(),
                        risk: risk.clone(),
                        requested_at_ms: now_ms(),
                    });

                    let session = &mut self.sessions[idx];
                    if let Some(msg) = session.messages.iter_mut().rev().find(|m| m.id == turn_id) {
                        let next_tool = AgentToolCallRecord {
                            id: call_id.clone(),
                            turn_id: turn_id.clone(),
                            tool,
                            args,
                            summary,
                            risk,
                            status: "pending".into(),
                            output: None,
                            diff: None,
                            exit_code: None,
                        };
                        if let Some(existing) = msg.tools.iter_mut().find(|t| t.id == call_id) {
                            *existing = next_tool;
                        } else {
                            msg.tools.push(next_tool);
                        }
                        session.updated_at_ms = now_ms();
                    }
                }
            }
            "tool_start" => {
                let call_id = event
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let turn_id = event
                    .get("turn_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let tool = event
                    .get("tool")
                    .and_then(|v| v.as_str())
                    .unwrap_or("tool")
                    .to_owned();
                let args = event
                    .get("args")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));

                self.pending_approvals.retain(|p| p.id != call_id);
                let session = &mut self.sessions[idx];
                if let Some(msg) = session.messages.iter_mut().rev().find(|m| m.id == turn_id) {
                    if let Some(existing) = msg.tools.iter_mut().find(|t| t.id == call_id) {
                        existing.status = "running".into();
                        if args.is_object() {
                            existing.args = args;
                        }
                    } else {
                        let summary = summarize_tool_target(&tool, &args);
                        let risk = infer_tool_risk(&tool).to_owned();
                        msg.tools.push(AgentToolCallRecord {
                            id: call_id,
                            turn_id,
                            tool,
                            args,
                            summary,
                            risk,
                            status: "running".into(),
                            output: None,
                            diff: None,
                            exit_code: None,
                        });
                    }
                    session.updated_at_ms = now_ms();
                }
            }
            "tool_result" => {
                let call_id = event
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let turn_id = event
                    .get("turn_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let tool = event
                    .get("tool")
                    .and_then(|v| v.as_str())
                    .unwrap_or("tool")
                    .to_owned();
                let ok = event.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                let output = event
                    .get("output")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let diff = event
                    .get("diff")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let exit_code = event.get("exit_code").and_then(|v| v.as_i64());

                let is_denied = !ok && output.to_ascii_lowercase().contains("declined");
                let status = if ok {
                    "done"
                } else if is_denied {
                    "denied"
                } else {
                    "error"
                };

                self.pending_approvals.retain(|p| p.id != call_id);
                let session = &mut self.sessions[idx];
                if let Some(msg) = session.messages.iter_mut().rev().find(|m| m.id == turn_id) {
                    if let Some(existing) = msg.tools.iter_mut().find(|t| t.id == call_id) {
                        existing.status = status.into();
                        existing.output = Some(output);
                        if diff.is_some() {
                            existing.diff = diff;
                        }
                        existing.exit_code = exit_code;
                    } else {
                        let risk = infer_tool_risk(&tool).to_owned();
                        msg.tools.push(AgentToolCallRecord {
                            id: call_id,
                            turn_id,
                            summary: tool.clone(),
                            tool,
                            args: serde_json::json!({}),
                            risk,
                            status: status.into(),
                            output: Some(output),
                            diff,
                            exit_code,
                        });
                    }
                    session.updated_at_ms = now_ms();
                }
            }
            "swarm_status" => {
                let normalized = serde_json::json!({
                    "turnId": event.get("turn_id").and_then(|v| v.as_str()).unwrap_or(""),
                    "workers": event.get("workers").cloned().unwrap_or_else(|| serde_json::json!([])),
                    "board": event.get("board").cloned().unwrap_or_else(|| serde_json::json!([])),
                    "tasks": event.get("tasks").cloned().unwrap_or_else(|| serde_json::json!([])),
                    "progress": event.get("progress").and_then(|v| v.as_f64()).unwrap_or(0.0).clamp(0.0, 1.0),
                    "phase": event.get("phase").and_then(|v| v.as_str()).unwrap_or("running"),
                });
                self.last_swarm = Some(normalized.clone());
                self.sessions[idx].swarm = Some(normalized);
                self.sessions[idx].updated_at_ms = now_ms();
            }
            "memory_list" => {
                if let Some(items) = event.get("items").and_then(|v| v.as_array()) {
                    self.memory_count = items.len() as u64;
                }
            }
            "turn_done" => {
                let turn_id = event.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let tokens = event.get("tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                let tok_per_sec = event
                    .get("tok_per_sec")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let elapsed_s = event
                    .get("elapsed_s")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let cancelled = event
                    .get("cancelled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);

                self.running = false;
                self.active_turn_id = None;
                self.pending_approvals.retain(|p| p.turn_id != turn_id);
                let telemetry = AgentTurnTelemetry {
                    tokens,
                    tok_per_sec,
                    elapsed_s,
                };
                self.last_telemetry = telemetry.clone();
                let session = &mut self.sessions[idx];
                session.last_telemetry = telemetry;
                session.updated_at_ms = now_ms();
                if let Some(msg) = session.messages.iter_mut().rev().find(|m| m.id == turn_id) {
                    msg.tokens = Some(tokens);
                    msg.tok_per_sec = Some(tok_per_sec);
                    msg.elapsed_s = Some(elapsed_s);
                    msg.cancelled = Some(cancelled);
                }
                should_persist = true;
            }
            "error" => {
                let turn_id = event.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let message = event
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Unknown agent error")
                    .to_owned();
                if turn_id.is_empty() && message.contains("stopped unexpectedly") {
                    self.running = false;
                    self.bridge_ready = false;
                    self.active_turn_id = None;
                    self.pending_approvals.clear();
                } else if !turn_id.is_empty() {
                    let session = &mut self.sessions[idx];
                    if let Some(msg) = session.messages.iter_mut().rev().find(|m| m.id == turn_id) {
                        msg.error = Some(message);
                        session.updated_at_ms = now_ms();
                    }
                }
                should_persist = true;
            }
            _ => {}
        }

        should_persist
    }
}

fn agent_sessions_file_path() -> Result<PathBuf, String> {
    Ok(crate::app_data_local_dir()?.join("agent_sessions.json"))
}

pub fn load_sessions_from_path(path: &Path) -> Vec<AgentSessionRecord> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<AgentSessionRecord>>(&raw).unwrap_or_default()
}

pub fn write_sessions_to_path(path: &Path, sessions: &[AgentSessionRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create session dir: {e}"))?;
    }
    let tmp = path.with_extension("json.tmp");
    let json = serde_json::to_string_pretty(sessions)
        .map_err(|e| format!("failed to serialize agent sessions: {e}"))?;
    fs::write(&tmp, json).map_err(|e| format!("failed to write temp agent sessions: {e}"))?;
    if fs::rename(&tmp, path).is_err() {
        let _ = fs::remove_file(path);
        fs::rename(&tmp, path).map_err(|e| format!("failed to commit agent sessions: {e}"))?;
    }
    Ok(())
}

struct AgentBridgeProcess {
    child: Child,
    stdin: ChildStdin,
    pid: u32,
    stopping: Arc<AtomicBool>,
}

pub struct AgentBridgeManager {
    inner: Mutex<Option<AgentBridgeProcess>>,
    hub: Arc<Mutex<AgentHubState>>,
    subscribers: Arc<Mutex<Vec<mpsc::Sender<SequencedAgentEvent>>>>,
}

impl Default for AgentBridgeManager {
    fn default() -> Self {
        Self {
            inner: Mutex::new(None),
            hub: Arc::new(Mutex::new(AgentHubState::new(true))),
            subscribers: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl AgentBridgeManager {
    #[cfg(test)]
    pub(crate) fn new_in_memory() -> Self {
        Self {
            inner: Mutex::new(None),
            hub: Arc::new(Mutex::new(AgentHubState::new(false))),
            subscribers: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn fanout_event(
        subscribers: &Arc<Mutex<Vec<mpsc::Sender<SequencedAgentEvent>>>>,
        item: &SequencedAgentEvent,
    ) {
        if let Ok(mut subs) = subscribers.lock() {
            subs.retain(|tx| tx.send(item.clone()).is_ok());
        }
    }

    fn record_and_broadcast(
        hub: &Arc<Mutex<AgentHubState>>,
        subscribers: &Arc<Mutex<Vec<mpsc::Sender<SequencedAgentEvent>>>>,
        app: Option<&AppHandle>,
        event: serde_json::Value,
    ) -> SequencedAgentEvent {
        let sequenced = {
            let mut guard = hub.lock().expect("agent hub mutex poisoned");
            let should_persist = guard.apply_bridge_event(&event);
            let seq_event = guard.push_event(event.clone());
            if should_persist {
                guard.persist_snapshot_if_enabled();
            }
            seq_event
        };
        Self::fanout_event(subscribers, &sequenced);
        if let Some(handle) = app {
            let _ = handle.emit("agent-event", event);
        }
        sequenced
    }

    fn record_synthetic_event(
        &self,
        app: Option<&AppHandle>,
        event: serde_json::Value,
    ) -> SequencedAgentEvent {
        let sequenced = {
            let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
            guard.ensure_loaded();
            guard.push_event(event.clone())
        };
        Self::fanout_event(&self.subscribers, &sequenced);
        if let Some(handle) = app {
            let _ = handle.emit("agent-event", event);
        }
        sequenced
    }

    #[cfg(test)]
    pub(crate) fn inject_event_for_test(&self, event: serde_json::Value) -> SequencedAgentEvent {
        Self::record_and_broadcast(&self.hub, &self.subscribers, None, event)
    }

    #[cfg(test)]
    pub(crate) fn record_turn_for_test(
        &self,
        session_id: Option<String>,
        turn_id: Option<String>,
        prompt: String,
        mode_override: Option<String>,
    ) -> Result<(String, String), String> {
        self.prepare_turn_state(session_id, turn_id, prompt, mode_override, None)
    }

    pub fn status_snapshot(&self) -> AgentSnapshotStatus {
        let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
        guard.ensure_loaded();
        let latest_seq = guard.next_seq.saturating_sub(1);
        AgentSnapshotStatus {
            bridge_ready: guard.bridge_ready,
            bridge_version: guard.bridge_version.clone(),
            running: guard.running,
            active_turn_id: guard.active_turn_id.clone(),
            active_session_id: guard.active_session_id.clone(),
            workspace: guard.workspace.clone(),
            recent_workspaces: guard.recent_workspaces.clone(),
            endpoint: guard.endpoint.clone(),
            model: guard.model.clone(),
            mode: guard.mode.clone(),
            approval: guard.approval.clone(),
            swarm_workers: guard.swarm_workers,
            memory_count: guard.memory_count,
            pending_approvals: guard.pending_approvals.clone(),
            last_telemetry: guard.last_telemetry.clone(),
            swarm: guard.last_swarm.clone(),
            latest_seq,
        }
    }

    pub fn list_sessions(&self) -> Vec<AgentSessionSummary> {
        let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
        guard.ensure_loaded();
        let active_id = guard.active_session_id.clone();
        let running = guard.running;
        guard
            .sessions
            .iter()
            .map(|s| AgentSessionSummary {
                id: s.id.clone(),
                title: s.title.clone(),
                created_at_ms: s.created_at_ms,
                updated_at_ms: s.updated_at_ms,
                workspace: s.workspace.clone(),
                mode: s.mode.clone(),
                model: s.model.clone(),
                message_count: s.messages.len(),
                running: running && s.id == active_id,
                active: s.id == active_id,
            })
            .collect()
    }

    pub fn get_session(&self, session_id: &str) -> Option<AgentSessionRecord> {
        let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
        guard.ensure_loaded();
        guard.sessions.iter().find(|s| s.id == session_id).cloned()
    }

    pub fn events_since(&self, since_seq: u64, limit: usize) -> (u64, Vec<SequencedAgentEvent>) {
        let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
        guard.ensure_loaded();
        let latest = guard.next_seq.saturating_sub(1);
        let events = guard
            .event_log
            .iter()
            .filter(|e| e.seq > since_seq)
            .take(limit.clamp(1, MAX_EVENT_LOG))
            .cloned()
            .collect();
        (latest, events)
    }

    pub fn subscribe_events(
        &self,
        since_seq: u64,
    ) -> (
        Vec<SequencedAgentEvent>,
        mpsc::Receiver<SequencedAgentEvent>,
    ) {
        let (tx, rx) = mpsc::channel();
        // Register subscriber before snapshotting backlog so no event is missed between replay and live stream
        if let Ok(mut subs) = self.subscribers.lock() {
            subs.push(tx);
        }
        let backlog = {
            let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
            guard.ensure_loaded();
            guard
                .event_log
                .iter()
                .filter(|e| e.seq > since_seq)
                .cloned()
                .collect()
        };
        (backlog, rx)
    }

    pub fn configure(
        &self,
        app: &AppHandle,
        request: &AgentConfigureRequest,
    ) -> Result<(), String> {
        let normalized_endpoint = normalize_remote_endpoint(&request.endpoint)
            .map(|(_, api_v1)| api_v1)
            .unwrap_or_else(|_| request.endpoint.trim().to_owned());
        let mode = match request.mode.trim().to_ascii_lowercase().as_str() {
            "swarm" => "swarm",
            "chat" => "chat",
            _ => "agent",
        };
        let approval = match request.approval.trim().to_ascii_lowercase().as_str() {
            "ask_all" => "ask_all",
            "autonomous" => "autonomous",
            _ => "auto_read",
        };
        let workers = request.swarm_workers.unwrap_or(4).clamp(1, 8);

        {
            let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
            guard.ensure_loaded();
            if !normalized_endpoint.is_empty() {
                guard.endpoint = normalized_endpoint;
            }
            if let Some(model) = request.model.as_deref().map(str::trim) {
                if !model.is_empty() {
                    guard.model = model.to_owned();
                }
            }
            if let Some(key) = request.api_key.as_deref().map(str::trim) {
                if !key.is_empty() {
                    guard.api_key = key.to_owned();
                }
            }
            if let Some(ws) = request.workspace.as_deref().map(str::trim) {
                if !ws.is_empty() {
                    guard.workspace = ws.to_owned();
                    guard.remember_workspace(ws);
                }
            }
            guard.mode = mode.to_owned();
            guard.approval = approval.to_owned();
            guard.swarm_workers = workers;

            let idx = guard.ensure_active_session();
            let ws_val = guard.workspace.clone();
            let ep_val = guard.endpoint.clone();
            let model_val = guard.model.clone();
            let mode_val = guard.mode.clone();
            let approval_val = guard.approval.clone();
            let session = &mut guard.sessions[idx];
            if !ws_val.is_empty() {
                session.workspace = ws_val;
            }
            if !ep_val.is_empty() {
                session.endpoint = ep_val;
            }
            if !model_val.is_empty() {
                session.model = model_val;
            }
            session.mode = mode_val;
            session.approval = approval_val;
            session.swarm_workers = workers;
        }

        let command = build_configure_command(request);
        self.send_command(app, &command)
    }

    pub fn current_configure_request(
        &self,
        fallback_endpoint: Option<String>,
        fallback_model: Option<String>,
        fallback_api_key: Option<String>,
    ) -> AgentConfigureRequest {
        let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
        guard.ensure_loaded();
        let endpoint = if !guard.endpoint.trim().is_empty() {
            guard.endpoint.clone()
        } else {
            fallback_endpoint.unwrap_or_else(|| "http://127.0.0.1:8080/v1".into())
        };
        let model = if !guard.model.trim().is_empty() {
            Some(guard.model.clone())
        } else {
            fallback_model
        };
        let api_key = if !guard.api_key.trim().is_empty() {
            Some(guard.api_key.clone())
        } else {
            fallback_api_key
        };
        let workspace = if !guard.workspace.trim().is_empty() {
            Some(guard.workspace.clone())
        } else {
            None
        };
        AgentConfigureRequest {
            endpoint,
            model,
            api_key,
            workspace,
            mode: guard.mode.clone(),
            approval: guard.approval.clone(),
            swarm_workers: Some(guard.swarm_workers),
        }
    }

    fn prepare_turn_state(
        &self,
        session_id: Option<String>,
        turn_id: Option<String>,
        prompt: String,
        mode_override: Option<String>,
        app: Option<&AppHandle>,
    ) -> Result<(String, String), String> {
        let trimmed = prompt.trim();
        if trimmed.is_empty() {
            return Err("Agent prompt cannot be empty.".into());
        }

        let (resolved_session_id, resolved_turn_id, user_msg_id, effective_mode) = {
            let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
            guard.ensure_loaded();
            if guard.running {
                return Err(
                    "Another agent turn is already running. Stop it before sending a new prompt."
                        .into(),
                );
            }
            let effective_mode = mode_override
                .as_deref()
                .map(|m| m.trim().to_ascii_lowercase())
                .filter(|m| matches!(m.as_str(), "agent" | "swarm" | "chat"))
                .unwrap_or_else(|| guard.mode.clone());
            guard.mode = effective_mode.clone();

            let idx = if let Some(req_sid) = session_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if let Some(pos) = guard.sessions.iter().position(|s| s.id == req_sid) {
                    guard.active_session_id = req_sid.to_owned();
                    pos
                } else {
                    guard.create_new_session(Some(req_sid.to_owned()), None)
                }
            } else {
                guard.ensure_active_session()
            };

            let turn_id = turn_id
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("turn-{}", &Uuid::new_v4().to_string()[..8]));
            let user_msg_id = format!("user-{}", &Uuid::new_v4().to_string()[..8]);
            let now = now_ms();

            let workspace_val = guard.workspace.clone();
            let model_val = guard.model.clone();
            let endpoint_val = guard.endpoint.clone();
            let session = &mut guard.sessions[idx];
            if session.title == "New Session" || session.messages.is_empty() {
                session.title = derive_session_title(trimmed);
            }
            session.mode = effective_mode.clone();
            if !workspace_val.is_empty() {
                session.workspace = workspace_val;
            }
            if !model_val.is_empty() {
                session.model = model_val;
            }
            if !endpoint_val.is_empty() {
                session.endpoint = endpoint_val;
            }
            session.updated_at_ms = now;
            session.messages.push(AgentSessionMessage {
                id: user_msg_id.clone(),
                role: "user".into(),
                mode: Some(effective_mode.clone()),
                content: trimmed.to_owned(),
                reasoning: String::new(),
                tools: Vec::new(),
                tokens: None,
                tok_per_sec: None,
                elapsed_s: None,
                cancelled: None,
                error: None,
                created_at_ms: now,
            });
            session.messages.push(AgentSessionMessage {
                id: turn_id.clone(),
                role: "assistant".into(),
                mode: Some(effective_mode.clone()),
                content: String::new(),
                reasoning: String::new(),
                tools: Vec::new(),
                tokens: None,
                tok_per_sec: None,
                elapsed_s: None,
                cancelled: None,
                error: None,
                created_at_ms: now,
            });
            if session.messages.len() > MAX_MESSAGES_PER_SESSION {
                let excess = session.messages.len() - MAX_MESSAGES_PER_SESSION;
                session.messages.drain(0..excess);
            }
            guard.running = true;
            guard.active_turn_id = Some(turn_id.clone());
            guard.persist_snapshot_if_enabled();
            (
                guard.active_session_id.clone(),
                turn_id,
                user_msg_id,
                effective_mode,
            )
        };

        self.record_synthetic_event(
            app,
            serde_json::json!({
                "type": "user_message",
                "id": user_msg_id,
                "turn_id": resolved_turn_id,
                "session_id": resolved_session_id,
                "prompt": trimmed,
                "mode": effective_mode,
            }),
        );

        Ok((resolved_session_id, resolved_turn_id))
    }

    pub fn start_turn(
        &self,
        app: &AppHandle,
        session_id: Option<String>,
        turn_id: Option<String>,
        prompt: String,
        mode_override: Option<String>,
    ) -> Result<(String, String), String> {
        let switched_session = {
            let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
            guard.ensure_loaded();
            session_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_some_and(|req_sid| req_sid != guard.active_session_id)
        };

        if switched_session {
            let _ = self.send_command(app, &build_simple_command("clear"));
        }

        let (resolved_session_id, resolved_turn_id) = self.prepare_turn_state(
            session_id,
            turn_id,
            prompt.clone(),
            mode_override,
            Some(app),
        )?;

        let command = build_send_command(&resolved_turn_id, prompt.trim());
        if let Err(err) = self.send_command(app, &command) {
            {
                let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
                guard.running = false;
                guard.active_turn_id = None;
                let idx = guard.ensure_active_session();
                if let Some(msg) = guard.sessions[idx]
                    .messages
                    .iter_mut()
                    .rev()
                    .find(|m| m.id == resolved_turn_id)
                {
                    msg.error = Some(err.clone());
                }
                guard.persist_snapshot_if_enabled();
            }
            self.record_synthetic_event(
                Some(app),
                serde_json::json!({
                    "type": "error",
                    "id": resolved_turn_id,
                    "message": err,
                }),
            );
            return Err(err);
        }

        Ok((resolved_session_id, resolved_turn_id))
    }

    pub fn approve_tool(&self, app: &AppHandle, call_id: &str, allow: bool) -> Result<(), String> {
        let trimmed_id = call_id.trim();
        if trimmed_id.is_empty() {
            return Err("Tool call ID cannot be empty.".into());
        }
        let command = build_approve_command(trimmed_id, allow);
        self.send_command(app, &command)?;

        self.apply_approval_resolution(trimmed_id, allow, Some(app));
        Ok(())
    }

    pub(crate) fn apply_approval_resolution(
        &self,
        call_id: &str,
        allow: bool,
        app: Option<&AppHandle>,
    ) {
        let turn_id = {
            let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
            guard.ensure_loaded();
            let mut found_turn_id = String::new();
            if let Some(pos) = guard.pending_approvals.iter().position(|p| p.id == call_id) {
                found_turn_id = guard.pending_approvals[pos].turn_id.clone();
                guard.pending_approvals.remove(pos);
            }
            let idx = guard.ensure_active_session();
            let next_status = if allow { "running" } else { "denied" };
            for msg in guard.sessions[idx].messages.iter_mut().rev() {
                if let Some(tool) = msg.tools.iter_mut().find(|t| t.id == call_id) {
                    tool.status = next_status.into();
                    if found_turn_id.is_empty() {
                        found_turn_id = msg.id.clone();
                    }
                    break;
                }
            }
            found_turn_id
        };

        self.record_synthetic_event(
            app,
            serde_json::json!({
                "type": "tool_approval_resolved",
                "id": call_id,
                "turn_id": turn_id,
                "allow": allow,
            }),
        );
    }

    pub fn cancel_turn(&self, app: &AppHandle) -> Result<(), String> {
        let command = build_simple_command("cancel");
        let is_running_bridge = self.inner.lock().ok().is_some_and(|g| g.is_some());
        if is_running_bridge {
            self.send_command(app, &command)?;
        } else {
            let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
            guard.running = false;
            guard.active_turn_id = None;
            guard.pending_approvals.clear();
        }
        Ok(())
    }

    pub fn new_session(
        &self,
        app: &AppHandle,
        title: Option<String>,
    ) -> Result<AgentSessionSummary, String> {
        let is_running_bridge = self.inner.lock().ok().is_some_and(|g| g.is_some());
        if is_running_bridge {
            let _ = self.send_command(app, &build_simple_command("clear"));
        }

        let summary = self.create_session_local(title);
        self.record_synthetic_event(
            Some(app),
            serde_json::json!({
                "type": "session_changed",
                "session_id": summary.id,
                "title": summary.title,
            }),
        );
        Ok(summary)
    }

    pub(crate) fn create_session_local(&self, title: Option<String>) -> AgentSessionSummary {
        let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
        guard.ensure_loaded();
        guard.running = false;
        guard.active_turn_id = None;
        let idx = guard.create_new_session(None, title);
        guard.persist_snapshot_if_enabled();
        let s = &guard.sessions[idx];
        AgentSessionSummary {
            id: s.id.clone(),
            title: s.title.clone(),
            created_at_ms: s.created_at_ms,
            updated_at_ms: s.updated_at_ms,
            workspace: s.workspace.clone(),
            mode: s.mode.clone(),
            model: s.model.clone(),
            message_count: s.messages.len(),
            running: false,
            active: true,
        }
    }

    pub fn activate_session(
        &self,
        app: &AppHandle,
        session_id: &str,
    ) -> Result<AgentSessionRecord, String> {
        let record = self.activate_session_local(session_id)?;
        let is_running_bridge = self.inner.lock().ok().is_some_and(|g| g.is_some());
        if is_running_bridge {
            let _ = self.send_command(app, &build_simple_command("clear"));
        }
        self.record_synthetic_event(
            Some(app),
            serde_json::json!({
                "type": "session_changed",
                "session_id": record.id,
                "title": record.title,
            }),
        );
        Ok(record)
    }

    pub(crate) fn activate_session_local(
        &self,
        session_id: &str,
    ) -> Result<AgentSessionRecord, String> {
        let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
        guard.ensure_loaded();
        if guard.running {
            return Err("Stop the active agent turn before switching sessions.".into());
        }
        let pos = guard
            .sessions
            .iter()
            .position(|s| s.id == session_id)
            .ok_or_else(|| format!("Session not found: {session_id}"))?;
        guard.active_session_id = session_id.to_owned();
        guard.last_swarm = guard.sessions[pos].swarm.clone();
        guard.last_telemetry = guard.sessions[pos].last_telemetry.clone();
        if !guard.sessions[pos].workspace.is_empty() {
            guard.workspace = guard.sessions[pos].workspace.clone();
        }
        guard.mode = guard.sessions[pos].mode.clone();
        Ok(guard.sessions[pos].clone())
    }

    pub fn set_workspace(&self, app: &AppHandle, raw_path: &str) -> Result<String, String> {
        let canonical_str = validate_workspace_dir(raw_path)?;
        let req = {
            let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
            guard.ensure_loaded();
            guard.workspace = canonical_str.clone();
            guard.remember_workspace(&canonical_str);
            let idx = guard.ensure_active_session();
            guard.sessions[idx].workspace = canonical_str.clone();
            guard.persist_snapshot_if_enabled();
            AgentConfigureRequest {
                endpoint: if guard.endpoint.trim().is_empty() {
                    "http://127.0.0.1:8080/v1".into()
                } else {
                    guard.endpoint.clone()
                },
                model: (!guard.model.trim().is_empty()).then(|| guard.model.clone()),
                api_key: (!guard.api_key.trim().is_empty()).then(|| guard.api_key.clone()),
                workspace: Some(canonical_str.clone()),
                mode: guard.mode.clone(),
                approval: guard.approval.clone(),
                swarm_workers: Some(guard.swarm_workers),
            }
        };
        let _ = self.configure(app, &req);
        Ok(canonical_str)
    }

    #[cfg(test)]
    pub(crate) fn set_workspace_local(&self, raw_path: &str) -> Result<String, String> {
        let canonical_str = validate_workspace_dir(raw_path)?;
        let mut guard = self.hub.lock().expect("agent hub mutex poisoned");
        guard.ensure_loaded();
        guard.workspace = canonical_str.clone();
        guard.remember_workspace(&canonical_str);
        let idx = guard.ensure_active_session();
        guard.sessions[idx].workspace = canonical_str.clone();
        Ok(canonical_str)
    }

    fn spawn_process(&self, app: &AppHandle) -> Result<AgentBridgeProcess, String> {
        let mut command = build_bridge_command(app)?;
        let mut child = command
            .spawn()
            .map_err(|error| format!("Failed to start ESE Agent bridge: {error}"))?;
        let pid = child.id();
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "ESE Agent bridge stdin pipe unavailable.".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "ESE Agent bridge stdout pipe unavailable.".to_string())?;
        let stderr = child.stderr.take();

        let stopping = Arc::new(AtomicBool::new(false));
        let stderr_tail: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        if let Some(err_pipe) = stderr {
            let tail_clone = stderr_tail.clone();
            thread::spawn(move || {
                let reader = BufReader::new(err_pipe);
                for line in reader.lines().map_while(Result::ok) {
                    let trimmed = line.trim().to_owned();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(mut buf) = tail_clone.lock() {
                        buf.push(trimmed);
                        if buf.len() > 24 {
                            let excess = buf.len() - 24;
                            buf.drain(0..excess);
                        }
                    }
                }
            });
        }

        let app_handle = app.clone();
        let stopping_clone = stopping.clone();
        let tail_for_stdout = stderr_tail;
        let hub_clone = Arc::clone(&self.hub);
        let subs_clone = Arc::clone(&self.subscribers);
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(event) = parse_bridge_event_line(&line) {
                    Self::record_and_broadcast(&hub_clone, &subs_clone, Some(&app_handle), event);
                }
            }
            if !stopping_clone.load(Ordering::Relaxed) {
                let detail = tail_for_stdout
                    .lock()
                    .ok()
                    .and_then(|lines| lines.last().cloned())
                    .filter(|last| !last.is_empty());
                let message = match detail {
                    Some(last) => format!("ESE Agent bridge stopped unexpectedly: {last}"),
                    None => "ESE Agent bridge stopped unexpectedly.".into(),
                };
                Self::record_and_broadcast(
                    &hub_clone,
                    &subs_clone,
                    Some(&app_handle),
                    serde_json::json!({
                        "type": "error",
                        "id": "",
                        "message": message,
                    }),
                );
            }
        });

        Ok(AgentBridgeProcess {
            child,
            stdin,
            pid,
            stopping,
        })
    }

    fn write_command_locked(
        proc: &mut AgentBridgeProcess,
        payload: &serde_json::Value,
    ) -> Result<(), String> {
        let serialized = serde_json::to_string(payload)
            .map_err(|error| format!("Failed to encode agent command: {error}"))?;
        proc.stdin
            .write_all(serialized.as_bytes())
            .and_then(|_| proc.stdin.write_all(b"\n"))
            .and_then(|_| proc.stdin.flush())
            .map_err(|error| format!("Failed to write to ESE Agent bridge: {error}"))
    }

    pub fn send_command(&self, app: &AppHandle, payload: &serde_json::Value) -> Result<(), String> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| "agent bridge state is poisoned".to_string())?;

        let needs_spawn = match guard.as_mut() {
            None => true,
            Some(proc) => match proc.child.try_wait() {
                Ok(None) => false,
                Ok(Some(_)) | Err(_) => true,
            },
        };

        if needs_spawn {
            if let Some(mut stale) = guard.take() {
                stale.stopping.store(true, Ordering::Relaxed);
                crate::kill_process_tree(stale.pid);
                let _ = stale.child.kill();
                let _ = stale.child.wait();
            }
            *guard = Some(self.spawn_process(app)?);
        }

        if let Some(proc) = guard.as_mut() {
            if Self::write_command_locked(proc, payload).is_ok() {
                return Ok(());
            }
            // Retry once if the child just exited before our write landed
            proc.stopping.store(true, Ordering::Relaxed);
            crate::kill_process_tree(proc.pid);
            let _ = proc.child.kill();
            let _ = proc.child.wait();
            let mut fresh = self.spawn_process(app)?;
            Self::write_command_locked(&mut fresh, payload)?;
            *guard = Some(fresh);
            return Ok(());
        }

        Err("ESE Agent bridge is not running.".into())
    }

    pub fn stop(&self) -> Result<(), String> {
        let taken = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| "agent bridge state is poisoned".to_string())?;
            guard.take()
        };

        if let Ok(mut hub) = self.hub.lock() {
            hub.running = false;
            hub.bridge_ready = false;
            hub.active_turn_id = None;
            hub.pending_approvals.clear();
        }

        if let Some(mut proc) = taken {
            proc.stopping.store(true, Ordering::Relaxed);
            let shutdown = build_simple_command("shutdown");
            let _ = Self::write_command_locked(&mut proc, &shutdown);
            drop(proc.stdin);

            let deadline = Instant::now() + Duration::from_millis(250);
            loop {
                match proc.child.try_wait() {
                    Ok(Some(_)) => return Ok(()),
                    Ok(None) if Instant::now() < deadline => {
                        thread::sleep(Duration::from_millis(20));
                    }
                    _ => break,
                }
            }

            crate::kill_process_tree(proc.pid);
            let _ = proc.child.kill();
            let _ = proc.child.wait();
        }
        Ok(())
    }
}

/// Validate and canonicalize a workspace directory path safely.
pub fn validate_workspace_dir(raw_path: &str) -> Result<String, String> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err("Workspace path cannot be empty.".into());
    }
    if trimmed.contains('\0') {
        return Err("Workspace path contains invalid null byte.".into());
    }
    let path = PathBuf::from(trimmed);
    let canonical = path
        .canonicalize()
        .map_err(|err| format!("Workspace directory not found ({trimmed}): {err}"))?;
    if !canonical.is_dir() {
        return Err(format!(
            "Workspace path is not a directory: {}",
            canonical.display()
        ));
    }
    let cleaned = crate::clean_windows_path(canonical);
    Ok(cleaned.to_string_lossy().into_owned())
}

/// Normalize any user-entered local or LAN endpoint URL into `(root_url, api_v1_url)`.
///
/// Examples:
/// - `http://198.51.100.10:8080/v1` -> `("http://198.51.100.10:8080", "http://198.51.100.10:8080/v1")`
/// - `198.51.100.10:8080` -> `("http://198.51.100.10:8080", "http://198.51.100.10:8080/v1")`
/// - `https://host.local/v1/chat/completions` -> `("https://host.local", "https://host.local/v1")`
pub fn normalize_remote_endpoint(raw: &str) -> Result<(String, String), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Endpoint URL cannot be empty.".into());
    }

    let with_scheme = if trimmed.contains("://") {
        let lower = trimmed.to_ascii_lowercase();
        if !lower.starts_with("http://") && !lower.starts_with("https://") {
            return Err("Endpoint URL must use http:// or https://.".into());
        }
        trimmed.to_owned()
    } else {
        format!("http://{trimmed}")
    };

    let without_trailing = with_scheme.trim_end_matches('/');
    let scheme_end = without_trailing.find("://").map(|idx| idx + 3).unwrap_or(0);
    let authority_and_path = &without_trailing[scheme_end..];
    let host_part = authority_and_path.split('/').next().unwrap_or("").trim();
    if host_part.is_empty() {
        return Err("Endpoint URL is missing a hostname or IP address.".into());
    }

    let mut root = without_trailing.to_owned();
    for suffix in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/models",
        "/v1",
        "/health",
    ] {
        if root.len() > scheme_end + suffix.len()
            && root[root.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
        {
            root.truncate(root.len() - suffix.len());
            root = root.trim_end_matches('/').to_owned();
            break;
        }
    }

    let api_v1 = format!("{root}/v1");
    Ok((root, api_v1))
}

/// Parse one NDJSON stdout line from the Python bridge into a JSON event object.
pub fn parse_bridge_event_line(line: &str) -> Option<serde_json::Value> {
    let trimmed = line.trim();
    if trimmed.is_empty() || !trimmed.starts_with('{') {
        return None;
    }
    let parsed: serde_json::Value = serde_json::from_str(trimmed).ok()?;
    let obj = parsed.as_object()?;
    let event_type = obj.get("type")?.as_str()?;
    if event_type.trim().is_empty() {
        return None;
    }
    Some(parsed)
}

/// Extract model identifiers from `/v1/models` JSON responses (OpenAI & llama-server formats).
pub fn extract_model_ids(payload: &serde_json::Value) -> Vec<String> {
    fn push_unique(models: &mut Vec<String>, candidate: &str) {
        let cleaned = candidate.trim();
        if !cleaned.is_empty() && !models.iter().any(|existing| existing == cleaned) {
            models.push(cleaned.to_owned());
        }
    }

    let mut models = Vec::new();

    if let Some(items) = payload.get("data").and_then(|value| value.as_array()) {
        for item in items {
            if let Some(id) = item.get("id").and_then(|value| value.as_str()) {
                push_unique(&mut models, id);
            } else if let Some(name) = item.get("name").and_then(|value| value.as_str()) {
                push_unique(&mut models, name);
            }
        }
    }
    if models.is_empty() {
        if let Some(items) = payload.get("models").and_then(|value| value.as_array()) {
            for item in items {
                if let Some(id) = item
                    .get("id")
                    .or_else(|| item.get("model"))
                    .or_else(|| item.get("name"))
                    .and_then(|value| value.as_str())
                {
                    push_unique(&mut models, id);
                }
            }
        }
    }
    models
}

pub fn build_configure_command(request: &AgentConfigureRequest) -> serde_json::Value {
    let normalized_endpoint = normalize_remote_endpoint(&request.endpoint)
        .map(|(_, api_v1)| api_v1)
        .unwrap_or_else(|_| request.endpoint.trim().to_owned());
    let mode = match request.mode.trim().to_ascii_lowercase().as_str() {
        "swarm" => "swarm",
        "chat" => "chat",
        _ => "agent",
    };
    let approval = match request.approval.trim().to_ascii_lowercase().as_str() {
        "ask_all" => "ask_all",
        "autonomous" => "autonomous",
        _ => "auto_read",
    };
    let workers = request.swarm_workers.unwrap_or(4).clamp(1, 8);
    serde_json::json!({
        "type": "configure",
        "endpoint": normalized_endpoint,
        "model": request.model.as_deref().unwrap_or("").trim(),
        "api_key": request.api_key.as_deref().unwrap_or("").trim(),
        "workspace": request.workspace.as_deref().unwrap_or("").trim(),
        "mode": mode,
        "approval": approval,
        "swarm_workers": workers,
    })
}

pub fn build_send_command(id: &str, prompt: &str) -> serde_json::Value {
    serde_json::json!({
        "type": "send",
        "id": id.trim(),
        "prompt": prompt,
    })
}

pub fn build_approve_command(id: &str, allow: bool) -> serde_json::Value {
    serde_json::json!({
        "type": "approve",
        "id": id.trim(),
        "allow": allow,
    })
}

pub fn build_simple_command(command_type: &str) -> serde_json::Value {
    serde_json::json!({
        "type": command_type,
    })
}

fn prepend_pythonpath(existing: Option<std::ffi::OsString>, extra: &PathBuf) -> std::ffi::OsString {
    let mut paths = vec![extra.clone()];
    if let Some(raw) = existing {
        for entry in std::env::split_paths(&raw) {
            if entry != *extra {
                paths.push(entry);
            }
        }
    }
    std::env::join_paths(paths).unwrap_or_else(|_| extra.clone().into_os_string())
}

fn build_bridge_command(app: &AppHandle) -> Result<std::process::Command, String> {
    let agent_pkg_dir = crate::locate_ese_agent_package_dir();

    let mut command = if let Some(ese_binary) = crate::locate_ese(Some(app)) {
        let ese_str = ese_binary.to_string_lossy().into_owned();
        crate::process_command(&ese_str, &["agent", "--studio-json"])
    } else if let (Some(python), Some(_pkg_dir)) = (
        crate::resolve_python_for_ese_agent(),
        agent_pkg_dir.as_ref(),
    ) {
        let python_str = python.to_string_lossy().into_owned();
        crate::process_command(&python_str, &["-m", "ese_agent", "--studio-json"])
    } else {
        return Err(
            "Could not locate the `ese` launcher or Python ESE Agent runtime. Ensure `ese` is installed or on PATH."
                .into(),
        );
    };

    if let Some(pkg_dir) = agent_pkg_dir {
        let merged = prepend_pythonpath(std::env::var_os("PYTHONPATH"), &pkg_dir);
        command.env("PYTHONPATH", merged);
    }
    command
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1")
        .env("NO_COLOR", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    Ok(command)
}

/// Probe a local or remote LAN ESE / OpenAI-compatible server via `/v1/models` and `/health`.
pub async fn probe_remote_endpoint_async(
    base_url: String,
    api_key: Option<String>,
) -> RemoteProbeResult {
    let (root_url, api_v1_url) = match normalize_remote_endpoint(&base_url) {
        Ok(urls) => urls,
        Err(error) => {
            return RemoteProbeResult {
                reachable: false,
                base_url: base_url.trim().to_owned(),
                models: Vec::new(),
                active_model: None,
                latency_ms: 0,
                error: Some(error),
            };
        }
    };

    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(4))
        .connect_timeout(Duration::from_secs(3))
        .build()
    {
        Ok(client) => client,
        Err(error) => {
            return RemoteProbeResult {
                reachable: false,
                base_url: api_v1_url,
                models: Vec::new(),
                active_model: None,
                latency_ms: 0,
                error: Some(format!("Failed to initialize HTTP client: {error}")),
            };
        }
    };

    let key = api_key
        .map(|k| k.trim().to_owned())
        .filter(|k| !k.is_empty());

    let started = Instant::now();
    let models_url = format!("{api_v1_url}/models");
    let mut models_req = client.get(&models_url);
    if let Some(ref token) = key {
        models_req = models_req.bearer_auth(token);
    }

    let mut models = Vec::new();
    let mut models_ok = false;
    let mut last_error: Option<String> = None;

    match models_req.send().await {
        Ok(resp) => {
            let status = resp.status();
            if status.is_success() {
                models_ok = true;
                if let Ok(json) = resp.json::<serde_json::Value>().await {
                    models = extract_model_ids(&json);
                }
            } else {
                last_error = Some(format!("HTTP {} from {models_url}", status.as_u16()));
            }
        }
        Err(error) => {
            last_error = Some(error.to_string());
        }
    }

    let health_url = format!("{root_url}/health");
    let mut health_req = client.get(&health_url);
    if let Some(ref token) = key {
        health_req = health_req.bearer_auth(token);
    }
    let health_ok = match health_req.send().await {
        Ok(resp) => resp.status().is_success(),
        Err(error) => {
            if last_error.is_none() {
                last_error = Some(error.to_string());
            }
            false
        }
    };

    let latency_ms = started.elapsed().as_millis() as u64;
    let reachable = models_ok || health_ok;
    let active_model = models.first().cloned();

    RemoteProbeResult {
        reachable,
        base_url: api_v1_url,
        models,
        active_model,
        latency_ms,
        error: if reachable { None } else { last_error },
    }
}

/// Open a native OS directory picker without adding external Cargo dependencies.
pub fn pick_workspace_directory_blocking() -> Result<Option<String>, String> {
    #[cfg(target_os = "android")]
    {
        Ok(None)
    }

    #[cfg(target_os = "windows")]
    {
        let script = concat!(
            "Add-Type -AssemblyName System.Windows.Forms; ",
            "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog; ",
            "$dlg.Description = 'Select workspace folder for ESE Agent'; ",
            "$dlg.UseDescriptionForTitle = $true; ",
            "if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { ",
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; ",
            "Write-Output $dlg.SelectedPath }"
        );
        let output = crate::process_command(
            "powershell.exe",
            &["-NoProfile", "-STA", "-Command", script],
        )
        .stdin(Stdio::null())
        .output()
        .map_err(|error| format!("Could not launch Windows folder picker: {error}"))?;
        if !output.status.success() {
            return Ok(None);
        }
        let selected = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        if selected.is_empty() {
            return Ok(None);
        }
        let cleaned = crate::clean_windows_path(PathBuf::from(selected));
        Ok(Some(cleaned.to_string_lossy().into_owned()))
    }

    #[cfg(target_os = "macos")]
    {
        let output = crate::process_command(
            "osascript",
            &[
                "-e",
                r#"POSIX path of (choose folder with prompt "Select workspace folder for ESE Agent")"#,
            ],
        )
        .stdin(Stdio::null())
        .output()
        .map_err(|error| format!("Could not launch macOS folder picker: {error}"))?;
        if !output.status.success() {
            return Ok(None);
        }
        let selected = String::from_utf8_lossy(&output.stdout)
            .trim()
            .trim_end_matches('/')
            .to_owned();
        Ok((!selected.is_empty()).then_some(selected))
    }

    #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
    {
        let candidates: [(&str, &[&str]); 2] = [
            (
                "zenity",
                &[
                    "--file-selection",
                    "--directory",
                    "--title=Select workspace folder for ESE Agent",
                ],
            ),
            (
                "kdialog",
                &[
                    "--getexistingdirectory",
                    ".",
                    "--title",
                    "Select workspace folder for ESE Agent",
                ],
            ),
        ];

        for (bin, args) in candidates {
            let Ok(output) = crate::process_command(bin, args)
                .stdin(Stdio::null())
                .output()
            else {
                continue;
            };
            if output.status.success() {
                let selected = String::from_utf8_lossy(&output.stdout).trim().to_owned();
                return Ok((!selected.is_empty()).then_some(selected));
            }
            // Exit code 1 means user cancelled the dialog
            if output.status.code() == Some(1) {
                return Ok(None);
            }
        }
        Err("No desktop folder picker (zenity or kdialog) found. Type or paste a workspace path directly.".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_local_and_lan_endpoints_cleanly() {
        assert_eq!(
            normalize_remote_endpoint("http://198.51.100.10:8080/v1").unwrap(),
            (
                "http://198.51.100.10:8080".to_string(),
                "http://198.51.100.10:8080/v1".to_string(),
            )
        );
        assert_eq!(
            normalize_remote_endpoint("http://198.51.100.10:8080/v1/").unwrap(),
            (
                "http://198.51.100.10:8080".to_string(),
                "http://198.51.100.10:8080/v1".to_string(),
            )
        );
        assert_eq!(
            normalize_remote_endpoint("198.51.100.10:8080").unwrap(),
            (
                "http://198.51.100.10:8080".to_string(),
                "http://198.51.100.10:8080/v1".to_string(),
            )
        );
        assert_eq!(
            normalize_remote_endpoint("https://workstation.local/v1/chat/completions").unwrap(),
            (
                "https://workstation.local".to_string(),
                "https://workstation.local/v1".to_string(),
            )
        );
        assert_eq!(
            normalize_remote_endpoint("http://127.0.0.1:8081/v1/models").unwrap(),
            (
                "http://127.0.0.1:8081".to_string(),
                "http://127.0.0.1:8081/v1".to_string(),
            )
        );
        assert!(normalize_remote_endpoint("").is_err());
        assert!(normalize_remote_endpoint("ftp://198.51.100.10:8080").is_err());
        assert!(normalize_remote_endpoint("http:///v1").is_err());
    }

    #[test]
    fn parses_ndjson_bridge_event_lines_and_ignores_noise() {
        let ready = parse_bridge_event_line(
            r#"{"type":"ready","version":"2.18.0","workspace":"/tmp/repo","endpoint":"http://127.0.0.1:8080/v1","mode":"agent","memory_count":3}"#,
        )
        .expect("valid ready event");
        assert_eq!(ready["type"], "ready");
        assert_eq!(ready["memory_count"], 3);

        let approval = parse_bridge_event_line(
            r#"  {"type":"tool_approval_request","id":"call-1","tool":"edit_file","risk":"write"}  "#,
        )
        .expect("valid approval event");
        assert_eq!(approval["id"], "call-1");
        assert_eq!(approval["risk"], "write");

        assert!(parse_bridge_event_line("").is_none());
        assert!(parse_bridge_event_line("plain log line").is_none());
        assert!(parse_bridge_event_line(r#"{"missing_type": true}"#).is_none());
        assert!(parse_bridge_event_line(r#"{"type": ""}"#).is_none());
        assert!(parse_bridge_event_line("[1, 2, 3]").is_none());
    }

    #[test]
    fn extracts_openai_and_fallback_model_lists() {
        let openai = serde_json::json!({
            "object": "list",
            "data": [
                {"id": "qwen3-coder-30b"},
                {"id": "llama-3.1-8b"},
                {"id": "qwen3-coder-30b"}
            ]
        });
        assert_eq!(
            extract_model_ids(&openai),
            vec!["qwen3-coder-30b".to_string(), "llama-3.1-8b".to_string()]
        );

        let fallback = serde_json::json!({
            "models": [
                {"name": "gemma-4-27b"},
                {"model": "mistral-small"}
            ]
        });
        assert_eq!(
            extract_model_ids(&fallback),
            vec!["gemma-4-27b".to_string(), "mistral-small".to_string()]
        );
    }

    #[test]
    fn serializes_bridge_commands_with_clamped_and_normalized_fields() {
        let cfg = build_configure_command(&AgentConfigureRequest {
            endpoint: "198.51.100.10:8080".into(),
            model: Some("qwen3-coder".into()),
            api_key: Some("secret-key".into()),
            workspace: Some(r"C:\Users\dev\My Project".into()),
            mode: "SWARM".into(),
            approval: "autonomous".into(),
            swarm_workers: Some(99),
        });
        assert_eq!(cfg["type"], "configure");
        assert_eq!(cfg["endpoint"], "http://198.51.100.10:8080/v1");
        assert_eq!(cfg["model"], "qwen3-coder");
        assert_eq!(cfg["api_key"], "secret-key");
        assert_eq!(cfg["workspace"], r"C:\Users\dev\My Project");
        assert_eq!(cfg["mode"], "swarm");
        assert_eq!(cfg["approval"], "autonomous");
        assert_eq!(cfg["swarm_workers"], 8);

        let send = build_send_command("turn-7", "Inspect repo");
        assert_eq!(send["type"], "send");
        assert_eq!(send["id"], "turn-7");
        assert_eq!(send["prompt"], "Inspect repo");

        let approve = build_approve_command("call-2", true);
        assert_eq!(approve["type"], "approve");
        assert_eq!(approve["id"], "call-2");
        assert_eq!(approve["allow"], true);

        let cancel = build_simple_command("cancel");
        assert_eq!(cancel["type"], "cancel");
    }

    #[test]
    fn hub_tracks_sessions_streaming_deltas_approvals_and_swarm_events() {
        let mgr = AgentBridgeManager::new_in_memory();
        let (backlog0, rx) = mgr.subscribe_events(0);
        assert!(backlog0.is_empty());

        let (sid, tid) = mgr
            .record_turn_for_test(
                None,
                Some("turn-1".into()),
                "Audit repo tests".into(),
                Some("swarm".into()),
            )
            .expect("turn recorded");
        assert_eq!(tid, "turn-1");

        mgr.inject_event_for_test(serde_json::json!({
            "type": "turn_start",
            "id": "turn-1",
            "mode": "swarm"
        }));
        mgr.inject_event_for_test(serde_json::json!({
            "type": "thinking_delta",
            "id": "turn-1",
            "delta": "Inspecting Cargo.toml..."
        }));
        mgr.inject_event_for_test(serde_json::json!({
            "type": "tool_approval_request",
            "id": "call-9",
            "turn_id": "turn-1",
            "tool": "run_shell",
            "args": { "command": "cargo test" },
            "summary": "Run shell: cargo test",
            "risk": "exec"
        }));

        let snap = mgr.status_snapshot();
        assert!(snap.running);
        assert_eq!(snap.active_turn_id.as_deref(), Some("turn-1"));
        assert_eq!(snap.pending_approvals.len(), 1);
        assert_eq!(snap.pending_approvals[0].id, "call-9");

        mgr.apply_approval_resolution("call-9", true, None);
        assert!(mgr.status_snapshot().pending_approvals.is_empty());

        mgr.inject_event_for_test(serde_json::json!({
            "type": "tool_result",
            "id": "call-9",
            "turn_id": "turn-1",
            "tool": "run_shell",
            "ok": true,
            "output": "test result: ok.",
            "diff": "",
            "exit_code": 0
        }));
        mgr.inject_event_for_test(serde_json::json!({
            "type": "swarm_status",
            "turn_id": "turn-1",
            "workers": [{"name": "builder-1", "role": "builder", "status": "done", "current_task": "Audit", "current_tool": "", "tok_s": 54.2, "tokens": 310, "last_output": "ok"}],
            "board": [],
            "tasks": [],
            "progress": 1.0,
            "phase": "done"
        }));
        mgr.inject_event_for_test(serde_json::json!({
            "type": "content_delta",
            "id": "turn-1",
            "delta": "All tests pass."
        }));
        mgr.inject_event_for_test(serde_json::json!({
            "type": "turn_done",
            "id": "turn-1",
            "tokens": 310,
            "tok_per_sec": 54.2,
            "elapsed_s": 5.7,
            "cancelled": false
        }));

        let final_snap = mgr.status_snapshot();
        assert!(!final_snap.running);
        assert_eq!(final_snap.last_telemetry.tokens, 310);
        assert!(final_snap.swarm.is_some());

        let sess = mgr.get_session(&sid).expect("session exists");
        assert_eq!(sess.title, "Audit repo tests");
        assert_eq!(sess.messages.len(), 2);
        assert_eq!(sess.messages[1].reasoning, "Inspecting Cargo.toml...");
        assert_eq!(sess.messages[1].content, "All tests pass.");
        assert_eq!(sess.messages[1].tools.len(), 1);
        assert_eq!(sess.messages[1].tools[0].status, "done");
        assert_eq!(sess.messages[1].tools[0].exit_code, Some(0));

        // Subscriber received all sequenced events in order
        let mut received = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            received.push(ev);
        }
        assert!(received.len() >= 8);
        assert!(received.windows(2).all(|w| w[1].seq == w[0].seq + 1));

        // Creating a new session switches active session cleanly
        let s2 = mgr.create_session_local(Some("Second".into()));
        assert_ne!(s2.id, sid);
        assert_eq!(mgr.list_sessions().len(), 2);
        let activated = mgr.activate_session_local(&sid).expect("reactivate s1");
        assert_eq!(activated.id, sid);
    }
}
