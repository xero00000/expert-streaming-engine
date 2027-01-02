#![cfg_attr(target_os = "android", allow(dead_code, unused_imports))]

use crate::agent::{
    AgentSessionRecord, AgentSessionSummary, AgentSnapshotStatus, SequencedAgentEvent,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    process::Command,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
#[cfg(target_os = "linux")]
use std::{fs, path::Path};
use tauri::{AppHandle, Manager};
use uuid::Uuid;

pub const DEFAULT_LAN_REMOTE_PORT: u16 = 8765;
const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 2 * 1024 * 1024;
const PAIR_MAX_FAILURES_PER_MINUTE: usize = 5;
const HARDWARE_CACHE_TTL: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LanRemoteStartRequest {
    #[serde(default = "default_lan_remote_port")]
    pub port: u16,
    #[serde(default = "default_lan_remote_host")]
    pub host: String,
    #[serde(default)]
    pub api_key: Option<String>,
}

fn default_lan_remote_port() -> u16 {
    DEFAULT_LAN_REMOTE_PORT
}

fn default_lan_remote_host() -> String {
    "0.0.0.0".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PairedLanClient {
    pub id: String,
    pub device_name: String,
    pub remote_ip: String,
    pub paired_at_ms: u64,
    pub last_seen_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LanRemoteStatus {
    pub active: bool,
    pub host: String,
    pub port: u16,
    pub lan_ips: Vec<String>,
    pub control_url: String,
    pub pairing_pin: String,
    pub pairing_code: String,
    pub paired_clients: Vec<PairedLanClient>,
    pub paired_count: usize,
    pub api_key_linked: bool,
    pub pc_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LanGpuTelemetry {
    pub name: String,
    pub vram_used_mib: u64,
    pub vram_total_mib: u64,
    pub utilization_pct: Option<u64>,
    pub temperature_c: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LanHardwareTelemetry {
    pub hostname: String,
    pub platform: String,
    pub logical_cpus: usize,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub gpus: Vec<LanGpuTelemetry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LanServerSummary {
    pub active: bool,
    pub ready: bool,
    pub model_id: Option<String>,
    pub model_name: Option<String>,
    pub base_url: Option<String>,
    pub lan_base_url: Option<String>,
    pub port: Option<u16>,
    pub context: Option<u64>,
    pub kv_type: Option<String>,
    pub slots: Option<u32>,
    pub backend: Option<String>,
    pub uptime_seconds: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LanRunRequest {
    pub prompt: String,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub approval: Option<String>,
    #[serde(default)]
    pub swarm_workers: Option<u32>,
    #[serde(default)]
    pub workspace: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub endpoint: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub turn_id: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LanConfigurePatch {
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub approval: Option<String>,
    #[serde(default)]
    pub swarm_workers: Option<u32>,
    #[serde(default)]
    pub workspace: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub endpoint: Option<String>,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[allow(unknown_lints, clippy::manual_is_multiple_of)]
pub fn generate_pairing_pin() -> String {
    let bytes = *Uuid::new_v4().as_bytes();
    let raw = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let mut pin = raw % 1_000_000;
    // Avoid trivial repeated digits like 000000 or 111111
    if pin % 111_111 == 0 {
        pin = (pin + 137_953) % 1_000_000;
    }
    format!("{pin:06}")
}

pub fn generate_bearer_token() -> String {
    let mut hasher = Sha256::new();
    hasher.update(Uuid::new_v4().as_bytes());
    hasher.update(Uuid::new_v4().as_bytes());
    format!("ese_lan_{:x}", hasher.finalize())
}

/// Constant-time string comparison to avoid timing leaks on PINs and bearer tokens.
pub fn ct_eq(left: &str, right: &str) -> bool {
    let a = left.as_bytes();
    let b = right.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn detect_pc_name() -> String {
    for key in ["COMPUTERNAME", "HOSTNAME"] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(raw) = fs::read_to_string("/etc/hostname") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    "ESE Desktop PC".into()
}

pub fn parse_nvidia_smi_telemetry(stdout: &str) -> Vec<LanGpuTelemetry> {
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 3 {
            continue;
        }
        let name = parts[0].to_owned();
        if name.is_empty() {
            continue;
        }
        let vram_used_mib = parts[1]
            .parse::<f64>()
            .ok()
            .map(|v| v.max(0.0) as u64)
            .unwrap_or(0);
        let vram_total_mib = parts[2]
            .parse::<f64>()
            .ok()
            .map(|v| v.max(0.0) as u64)
            .unwrap_or(0);
        let utilization_pct = parts
            .get(3)
            .and_then(|s| s.parse::<f64>().ok())
            .map(|v| v.clamp(0.0, 100.0) as u64);
        let temperature_c = parts
            .get(4)
            .and_then(|s| s.parse::<f64>().ok())
            .map(|v| v.max(0.0) as u64);
        gpus.push(LanGpuTelemetry {
            name,
            vram_used_mib,
            vram_total_mib,
            utilization_pct,
            temperature_c,
        });
    }
    gpus
}

fn query_live_gpus() -> Vec<LanGpuTelemetry> {
    #[cfg(target_os = "android")]
    {
        Vec::new()
    }
    #[cfg(not(target_os = "android"))]
    {
        let mut cmd = Command::new(crate::resolve_nvidia_smi());
        crate::sanitize_process_command(&mut cmd);
        let Ok(output) = cmd
            .args([
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ])
            .output()
        else {
            return Vec::new();
        };
        if !output.status.success() {
            return Vec::new();
        }
        parse_nvidia_smi_telemetry(&String::from_utf8_lossy(&output.stdout))
    }
}

fn query_host_ram_bytes() -> (u64, u64) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let Ok(raw) = fs::read_to_string(Path::new("/proc/meminfo")) else {
            return (0, 0);
        };
        let mut total_kib = 0_u64;
        let mut avail_kib = 0_u64;
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(val) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                {
                    total_kib = val;
                }
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(val) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                {
                    avail_kib = val;
                }
            }
        }
        (
            total_kib.saturating_mul(1024),
            avail_kib.saturating_mul(1024),
        )
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        (0, 0)
    }
}

pub fn collect_hardware_telemetry_uncached() -> LanHardwareTelemetry {
    let (ram_total_bytes, ram_available_bytes) = query_host_ram_bytes();
    LanHardwareTelemetry {
        hostname: detect_pc_name(),
        platform: std::env::consts::OS.into(),
        logical_cpus: std::thread::available_parallelism().map_or(1, usize::from),
        ram_total_bytes,
        ram_available_bytes,
        gpus: query_live_gpus(),
    }
}

pub trait LanRemoteBackend: Send + Sync + 'static {
    fn agent_status(&self) -> AgentSnapshotStatus;
    fn list_sessions(&self) -> Vec<AgentSessionSummary>;
    fn get_session(&self, id: &str) -> Option<AgentSessionRecord>;
    fn create_session(&self, title: Option<String>) -> Result<AgentSessionSummary, String>;
    fn activate_session(&self, id: &str) -> Result<AgentSessionRecord, String>;
    fn run_agent(
        &self,
        req: LanRunRequest,
    ) -> Result<(String, String, AgentSnapshotStatus), String>;
    fn stop_agent(&self) -> Result<(), String>;
    fn approve_tool(&self, call_id: &str, allow: bool) -> Result<(), String>;
    fn set_workspace(&self, path: &str) -> Result<String, String>;
    fn configure_agent(&self, patch: LanConfigurePatch) -> Result<AgentSnapshotStatus, String>;
    fn events_since(&self, since_seq: u64, limit: usize) -> (u64, Vec<SequencedAgentEvent>);
    fn subscribe_events(
        &self,
        since_seq: u64,
    ) -> (
        Vec<SequencedAgentEvent>,
        mpsc::Receiver<SequencedAgentEvent>,
    );
    fn server_summary(&self) -> LanServerSummary;
    fn available_models(&self) -> Vec<String>;
    fn ese_telemetry(&self) -> Option<serde_json::Value>;
    fn hardware_telemetry(&self) -> LanHardwareTelemetry;
}

pub struct TauriLanRemoteBackend {
    app: AppHandle,
    hw_cache: Mutex<Option<(Instant, LanHardwareTelemetry)>>,
    ese_cache: Mutex<Option<(Instant, Option<serde_json::Value>)>>,
}

impl TauriLanRemoteBackend {
    pub fn new(app: AppHandle) -> Self {
        Self {
            app,
            hw_cache: Mutex::new(None),
            ese_cache: Mutex::new(None),
        }
    }

    fn resolve_fallback_model_endpoint(&self) -> (Option<String>, Option<String>, Option<String>) {
        let state = self.app.state::<crate::StudioState>();
        if let Ok(active) = state.active_model.lock() {
            if let Some(model) = active.as_ref() {
                return (
                    Some(model.endpoint.base_url.clone()),
                    Some(model.endpoint.model_id.clone()),
                    Some(model.endpoint.api_key.clone()),
                );
            }
        }
        let hs = state.hotspot.status();
        if hs.active {
            return (
                Some(format!("http://127.0.0.1:{}/v1", hs.port)),
                hs.model_name.clone(),
                None,
            );
        }
        (None, None, None)
    }
}

impl LanRemoteBackend for TauriLanRemoteBackend {
    fn agent_status(&self) -> AgentSnapshotStatus {
        let state = self.app.state::<crate::StudioState>();
        let mut snap = state.agent.status_snapshot();
        if snap.endpoint.is_empty() || snap.model.is_empty() {
            let (ep, model, _) = self.resolve_fallback_model_endpoint();
            if snap.endpoint.is_empty() {
                if let Some(e) = ep {
                    snap.endpoint = e;
                }
            }
            if snap.model.is_empty() {
                if let Some(m) = model {
                    snap.model = m;
                }
            }
        }
        snap
    }

    fn list_sessions(&self) -> Vec<AgentSessionSummary> {
        let state = self.app.state::<crate::StudioState>();
        state.agent.list_sessions()
    }

    fn get_session(&self, id: &str) -> Option<AgentSessionRecord> {
        let state = self.app.state::<crate::StudioState>();
        state.agent.get_session(id)
    }

    fn create_session(&self, title: Option<String>) -> Result<AgentSessionSummary, String> {
        let state = self.app.state::<crate::StudioState>();
        state.agent.new_session(&self.app, title)
    }

    fn activate_session(&self, id: &str) -> Result<AgentSessionRecord, String> {
        let state = self.app.state::<crate::StudioState>();
        state.agent.activate_session(&self.app, id)
    }

    fn run_agent(
        &self,
        req: LanRunRequest,
    ) -> Result<(String, String, AgentSnapshotStatus), String> {
        let state = self.app.state::<crate::StudioState>();
        let (fb_ep, fb_model, fb_key) = self.resolve_fallback_model_endpoint();
        let mut cfg = state
            .agent
            .current_configure_request(fb_ep, fb_model, fb_key);
        if let Some(ep) = req
            .endpoint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.endpoint = ep.to_owned();
        }
        if let Some(m) = req
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.model = Some(m.to_owned());
        }
        if let Some(ws) = req
            .workspace
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let validated = crate::agent::validate_workspace_dir(ws)?;
            cfg.workspace = Some(validated);
        }
        if let Some(mode) = req.mode.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            cfg.mode = mode.to_owned();
        }
        if let Some(approval) = req
            .approval
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.approval = approval.to_owned();
        }
        if let Some(workers) = req.swarm_workers {
            cfg.swarm_workers = Some(workers.clamp(1, 8));
        }

        state.agent.configure(&self.app, &cfg)?;
        let (session_id, turn_id) = state.agent.start_turn(
            &self.app,
            req.session_id,
            req.turn_id,
            req.prompt,
            Some(cfg.mode),
        )?;
        Ok((session_id, turn_id, self.agent_status()))
    }

    fn stop_agent(&self) -> Result<(), String> {
        let state = self.app.state::<crate::StudioState>();
        state.agent.cancel_turn(&self.app)
    }

    fn approve_tool(&self, call_id: &str, allow: bool) -> Result<(), String> {
        let state = self.app.state::<crate::StudioState>();
        state.agent.approve_tool(&self.app, call_id, allow)
    }

    fn set_workspace(&self, path: &str) -> Result<String, String> {
        let state = self.app.state::<crate::StudioState>();
        state.agent.set_workspace(&self.app, path)
    }

    fn configure_agent(&self, patch: LanConfigurePatch) -> Result<AgentSnapshotStatus, String> {
        let state = self.app.state::<crate::StudioState>();
        let (fb_ep, fb_model, fb_key) = self.resolve_fallback_model_endpoint();
        let mut cfg = state
            .agent
            .current_configure_request(fb_ep, fb_model, fb_key);
        if let Some(ep) = patch
            .endpoint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.endpoint = ep.to_owned();
        }
        if let Some(m) = patch
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.model = Some(m.to_owned());
        }
        if let Some(ws) = patch
            .workspace
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let validated = crate::agent::validate_workspace_dir(ws)?;
            cfg.workspace = Some(validated);
        }
        if let Some(mode) = patch
            .mode
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.mode = mode.to_owned();
        }
        if let Some(approval) = patch
            .approval
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.approval = approval.to_owned();
        }
        if let Some(workers) = patch.swarm_workers {
            cfg.swarm_workers = Some(workers.clamp(1, 8));
        }
        state.agent.configure(&self.app, &cfg)?;
        Ok(self.agent_status())
    }

    fn events_since(&self, since_seq: u64, limit: usize) -> (u64, Vec<SequencedAgentEvent>) {
        let state = self.app.state::<crate::StudioState>();
        state.agent.events_since(since_seq, limit)
    }

    fn subscribe_events(
        &self,
        since_seq: u64,
    ) -> (
        Vec<SequencedAgentEvent>,
        mpsc::Receiver<SequencedAgentEvent>,
    ) {
        let state = self.app.state::<crate::StudioState>();
        state.agent.subscribe_events(since_seq)
    }

    fn server_summary(&self) -> LanServerSummary {
        let state = self.app.state::<crate::StudioState>();
        let hs = state.hotspot.status();
        if hs.active {
            return LanServerSummary {
                active: true,
                ready: hs.ready,
                model_id: hs
                    .model_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                model_name: hs.model_name.clone(),
                base_url: Some(format!("http://127.0.0.1:{}/v1", hs.port)),
                lan_base_url: Some(hs.base_url.clone()),
                port: Some(hs.port),
                context: Some(u64::from(hs.context_size)),
                kv_type: None,
                slots: Some(1),
                backend: Some(hs.backend.clone()),
                uptime_seconds: hs.uptime_seconds,
            };
        }
        if let Ok(active) = state.active_model.lock() {
            if let Some(managed) = active.as_ref() {
                let model_name = managed
                    .endpoint
                    .model_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
                    .or_else(|| Some(managed.endpoint.model_id.clone()));
                let ready = crate::server_get_json(&managed.endpoint.base_url, "/health").is_some()
                    || crate::server_get_json(&managed.endpoint.base_url, "/props").is_some();
                return LanServerSummary {
                    active: true,
                    ready,
                    model_id: Some(managed.endpoint.model_id.clone()),
                    model_name,
                    base_url: Some(managed.endpoint.base_url.clone()),
                    lan_base_url: None,
                    port: None,
                    context: Some(managed.endpoint.context),
                    kv_type: managed.endpoint.kv_type.clone(),
                    slots: Some(managed.endpoint.slots),
                    backend: Some("studio".into()),
                    uptime_seconds: 0,
                };
            }
        }
        LanServerSummary {
            active: false,
            ready: false,
            model_id: None,
            model_name: None,
            base_url: None,
            lan_base_url: None,
            port: None,
            context: None,
            kv_type: None,
            slots: None,
            backend: None,
            uptime_seconds: 0,
        }
    }

    fn available_models(&self) -> Vec<String> {
        let mut models = Vec::new();
        let summary = self.server_summary();
        if let Some(name) = summary.model_name {
            if !name.trim().is_empty() {
                models.push(name);
            }
        }
        if let Some(id) = summary.model_id {
            if !id.trim().is_empty() && !models.contains(&id) {
                models.push(id);
            }
        }
        models
    }

    fn ese_telemetry(&self) -> Option<serde_json::Value> {
        if let Ok(guard) = self.ese_cache.lock() {
            if let Some((at, ref cached)) = *guard {
                if at.elapsed() < Duration::from_millis(600) {
                    return cached.clone();
                }
            }
        }
        let summary = self.server_summary();
        let fetched = summary
            .base_url
            .as_deref()
            .and_then(|url| crate::server_get_json(url, "/v1/ese/telemetry"));
        if let Ok(mut guard) = self.ese_cache.lock() {
            *guard = Some((Instant::now(), fetched.clone()));
        }
        fetched
    }

    fn hardware_telemetry(&self) -> LanHardwareTelemetry {
        if let Ok(guard) = self.hw_cache.lock() {
            if let Some((at, ref cached)) = *guard {
                if at.elapsed() < HARDWARE_CACHE_TTL {
                    return cached.clone();
                }
            }
        }
        let fresh = collect_hardware_telemetry_uncached();
        if let Ok(mut guard) = self.hw_cache.lock() {
            *guard = Some((Instant::now(), fresh.clone()));
        }
        fresh
    }
}

struct AuthState {
    pairing_pin: String,
    master_token: String,
    linked_api_key: Option<String>,
    paired_tokens: HashMap<String, PairedLanClient>,
    failed_pair_attempts: HashMap<String, Vec<Instant>>,
}

impl AuthState {
    fn new() -> Self {
        Self {
            pairing_pin: generate_pairing_pin(),
            master_token: generate_bearer_token(),
            linked_api_key: None,
            paired_tokens: HashMap::new(),
            failed_pair_attempts: HashMap::new(),
        }
    }

    fn verify_token(&mut self, presented: &str) -> bool {
        let token = presented.trim();
        if token.is_empty() {
            return false;
        }
        if ct_eq(token, &self.master_token) {
            return true;
        }
        if let Some(ref key) = self.linked_api_key {
            if !key.is_empty() && ct_eq(token, key) {
                return true;
            }
        }
        let matched_key = self
            .paired_tokens
            .keys()
            .find(|existing| ct_eq(token, existing))
            .cloned();
        if let Some(key) = matched_key {
            if let Some(client) = self.paired_tokens.get_mut(&key) {
                client.last_seen_ms = now_ms();
            }
            return true;
        }
        false
    }

    fn try_pair(
        &mut self,
        pin_input: &str,
        device_name: &str,
        remote_ip: &str,
    ) -> Result<(String, PairedLanClient), (u16, String)> {
        let now = Instant::now();
        let cutoff = Duration::from_secs(60);
        let attempts = self
            .failed_pair_attempts
            .entry(remote_ip.to_owned())
            .or_default();
        attempts.retain(|t| now.duration_since(*t) < cutoff);
        if attempts.len() >= PAIR_MAX_FAILURES_PER_MINUTE {
            return Err((
                429,
                "Too many failed pairing attempts. Wait 60 seconds or rotate the PIN on Desktop."
                    .into(),
            ));
        }

        let clean_pin: String = pin_input.chars().filter(|c| !c.is_whitespace()).collect();
        let pin_ok = ct_eq(&clean_pin, &self.pairing_pin);
        let key_ok = self
            .linked_api_key
            .as_deref()
            .is_some_and(|k| !k.is_empty() && ct_eq(pin_input.trim(), k));

        if !pin_ok && !key_ok {
            attempts.push(now);
            let remaining = PAIR_MAX_FAILURES_PER_MINUTE.saturating_sub(attempts.len());
            return Err((
                401,
                format!(
                    "Invalid pairing PIN ({remaining} attempt{} remaining).",
                    if remaining == 1 { "" } else { "s" }
                ),
            ));
        }

        attempts.clear();
        let token = generate_bearer_token();
        let ts = now_ms();
        let name = device_name.trim();
        let client = PairedLanClient {
            id: format!("dev-{}", &Uuid::new_v4().to_string()[..8]),
            device_name: if name.is_empty() {
                "Android Studio Client".into()
            } else {
                name.chars().take(64).collect()
            },
            remote_ip: remote_ip.to_owned(),
            paired_at_ms: ts,
            last_seen_ms: ts,
        };
        self.paired_tokens.insert(token.clone(), client.clone());
        Ok((token, client))
    }
}

struct RunningLanRemote {
    host: String,
    port: u16,
    stop_flag: Arc<AtomicBool>,
    join_handle: Option<thread::JoinHandle<()>>,
}

pub struct LanRemoteManager {
    running: Mutex<Option<RunningLanRemote>>,
    auth: Arc<Mutex<AuthState>>,
    last_error: Mutex<Option<String>>,
    desired_port: Mutex<u16>,
}

impl Default for LanRemoteManager {
    fn default() -> Self {
        Self {
            running: Mutex::new(None),
            auth: Arc::new(Mutex::new(AuthState::new())),
            last_error: Mutex::new(None),
            desired_port: Mutex::new(DEFAULT_LAN_REMOTE_PORT),
        }
    }
}

impl LanRemoteManager {
    pub fn status(&self) -> LanRemoteStatus {
        let lan_ips = crate::hotspot::detect_lan_ips();
        let primary_ip = lan_ips
            .first()
            .cloned()
            .unwrap_or_else(|| "127.0.0.1".into());
        let (active, host, port) = {
            let guard = self.running.lock().ok();
            match guard.as_deref().and_then(Option::as_ref) {
                Some(r) => (true, r.host.clone(), r.port),
                None => {
                    let p = self
                        .desired_port
                        .lock()
                        .map(|g| *g)
                        .unwrap_or(DEFAULT_LAN_REMOTE_PORT);
                    (false, "0.0.0.0".into(), p)
                }
            }
        };
        let (pairing_pin, paired_clients, api_key_linked) = {
            let guard = self.auth.lock().expect("lan remote auth mutex poisoned");
            let mut clients: Vec<PairedLanClient> = guard.paired_tokens.values().cloned().collect();
            clients.sort_by_key(|c| std::cmp::Reverse(c.last_seen_ms));
            (
                guard.pairing_pin.clone(),
                clients,
                guard
                    .linked_api_key
                    .as_deref()
                    .is_some_and(|k| !k.trim().is_empty()),
            )
        };
        let control_url = format!("http://{primary_ip}:{port}");
        let pairing_code =
            format!("ese-lan://pair?host={primary_ip}&port={port}&pin={pairing_pin}");
        let paired_count = paired_clients.len();
        let error = self.last_error.lock().ok().and_then(|g| g.clone());

        LanRemoteStatus {
            active,
            host,
            port,
            lan_ips,
            control_url,
            pairing_pin,
            pairing_code,
            paired_clients,
            paired_count,
            api_key_linked,
            pc_name: detect_pc_name(),
            error,
        }
    }

    pub fn set_linked_api_key(&self, api_key: Option<String>) {
        if let Ok(mut auth) = self.auth.lock() {
            auth.linked_api_key = api_key
                .map(|k| k.trim().to_owned())
                .filter(|k| !k.is_empty());
        }
    }

    pub fn rotate_pin(&self) -> LanRemoteStatus {
        if let Ok(mut auth) = self.auth.lock() {
            auth.pairing_pin = generate_pairing_pin();
            auth.failed_pair_attempts.clear();
        }
        self.status()
    }

    pub fn revoke_clients(&self) -> LanRemoteStatus {
        if let Ok(mut auth) = self.auth.lock() {
            auth.paired_tokens.clear();
            auth.master_token = generate_bearer_token();
            auth.pairing_pin = generate_pairing_pin();
            auth.failed_pair_attempts.clear();
        }
        self.status()
    }

    pub fn start_with_backend(
        &self,
        request: LanRemoteStartRequest,
        backend: Arc<dyn LanRemoteBackend>,
    ) -> Result<LanRemoteStatus, String> {
        let host = if request.host.trim().is_empty() {
            "0.0.0.0".to_owned()
        } else {
            request.host.trim().to_owned()
        };
        let port = request.port;
        self.set_linked_api_key(request.api_key.clone());

        // If already running on the same host & port, keep active without dropping paired streams
        {
            let guard = self
                .running
                .lock()
                .map_err(|_| "lan remote state poisoned".to_string())?;
            if let Some(existing) = guard.as_ref() {
                if existing.host == host && existing.port == port && port != 0 {
                    return Ok(self.status());
                }
            }
        }

        let _ = self.stop();
        if let Ok(mut err) = self.last_error.lock() {
            *err = None;
        }

        let bind_addr = format!("{host}:{port}");
        let listener = TcpListener::bind(&bind_addr).map_err(|e| {
            let msg = format!("Failed to bind Remote Agent Control server on {bind_addr}: {e}");
            if let Ok(mut err) = self.last_error.lock() {
                *err = Some(msg.clone());
            }
            msg
        })?;
        let bound_port = listener.local_addr().map(|a| a.port()).unwrap_or(port);
        if let Ok(mut dp) = self.desired_port.lock() {
            *dp = bound_port;
        }
        let _ = listener.set_nonblocking(true);

        let stop_flag = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop_flag);
        let auth_clone = Arc::clone(&self.auth);

        let join_handle = thread::spawn(move || {
            while !thread_stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, peer_addr)) => {
                        if thread_stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let _ = stream.set_nonblocking(false);
                        let backend_req = Arc::clone(&backend);
                        let auth_req = Arc::clone(&auth_clone);
                        let stop_req = Arc::clone(&thread_stop);
                        thread::spawn(move || {
                            handle_connection(
                                stream,
                                peer_addr,
                                bound_port,
                                backend_req,
                                auth_req,
                                stop_req,
                            );
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(35));
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_millis(100));
                    }
                }
            }
        });

        {
            let mut guard = self
                .running
                .lock()
                .map_err(|_| "lan remote state poisoned".to_string())?;
            *guard = Some(RunningLanRemote {
                host,
                port: bound_port,
                stop_flag,
                join_handle: Some(join_handle),
            });
        }

        Ok(self.status())
    }

    #[cfg(not(target_os = "android"))]
    pub fn start_desktop(
        &self,
        request: LanRemoteStartRequest,
        app: AppHandle,
    ) -> Result<LanRemoteStatus, String> {
        let backend: Arc<dyn LanRemoteBackend> = Arc::new(TauriLanRemoteBackend::new(app));
        self.start_with_backend(request, backend)
    }

    #[cfg(target_os = "android")]
    pub fn start_desktop(
        &self,
        _request: LanRemoteStartRequest,
        _app: AppHandle,
    ) -> Result<LanRemoteStatus, String> {
        Err("Desktop LAN Remote Agent Host is only available on Desktop PCs.".into())
    }

    pub fn stop(&self) -> Result<LanRemoteStatus, String> {
        let taken = {
            let mut guard = self
                .running
                .lock()
                .map_err(|_| "lan remote state poisoned".to_string())?;
            guard.take()
        };
        if let Some(mut running) = taken {
            running.stop_flag.store(true, Ordering::Relaxed);
            // Wake listener if needed
            let _ = TcpStream::connect_timeout(
                &SocketAddr::from(([127, 0, 0, 1], running.port)),
                Duration::from_millis(50),
            );
            if let Some(handle) = running.join_handle.take() {
                let _ = handle.join();
            }
        }
        Ok(self.status())
    }
}

impl Drop for LanRemoteManager {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

struct ParsedHttpRequest {
    method: String,
    path: String,
    query: HashMap<String, String>,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((h << 4) | l);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_query_string(raw: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in raw.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(percent_decode(k), percent_decode(v));
        } else {
            map.insert(percent_decode(pair), String::new());
        }
    }
    map
}

fn read_http_request(stream: &mut TcpStream) -> Result<ParsedHttpRequest, (u16, String)> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0_u8; 2048];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() >= MAX_HTTP_HEADER_BYTES {
            return Err((431, "HTTP headers too large.".into()));
        }
        let n = stream
            .read(&mut chunk)
            .map_err(|_| (400, "Failed to read HTTP request.".into()))?;
        if n == 0 {
            return Err((400, "Empty HTTP request.".into()));
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let header_text = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_text.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| (400, "Missing HTTP request line.".to_string()))?;
    let mut req_parts = request_line.split_whitespace();
    let method = req_parts
        .next()
        .ok_or_else(|| (400, "Missing HTTP method.".to_string()))?
        .to_ascii_uppercase();
    let raw_target = req_parts
        .next()
        .ok_or_else(|| (400, "Missing HTTP target.".to_string()))?;

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }

    let content_length = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    if content_length > MAX_HTTP_BODY_BYTES {
        return Err((413, "Request payload too large.".into()));
    }

    let body_start = header_end + 4;
    let mut body = Vec::with_capacity(content_length);
    if buf.len() > body_start {
        let take = (buf.len() - body_start).min(content_length);
        body.extend_from_slice(&buf[body_start..body_start + take]);
    }
    while body.len() < content_length {
        let remaining = content_length - body.len();
        let to_read = remaining.min(chunk.len());
        let n = stream
            .read(&mut chunk[..to_read])
            .map_err(|_| (400, "Incomplete HTTP request body.".into()))?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }

    let (raw_path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p, parse_query_string(q)),
        None => (raw_target, HashMap::new()),
    };
    let path = percent_decode(raw_path);

    Ok(ParsedHttpRequest {
        method,
        path,
        query,
        headers,
        body,
    })
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        _ => "Internal Server Error",
    }
}

fn cors_headers() -> &'static str {
    concat!(
        "Access-Control-Allow-Origin: *\r\n",
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
        "Access-Control-Allow-Headers: Content-Type, Authorization, Accept\r\n",
        "Access-Control-Max-Age: 600\r\n",
    )
}

fn write_json_response(stream: &mut TcpStream, status: u16, payload: &serde_json::Value) {
    let body = serde_json::to_string(payload).unwrap_or_else(|_| "{}".into());
    let header = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n{}\r\n",
        status_reason(status),
        body.len(),
        cors_headers()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn write_cors_preflight(stream: &mut TcpStream) {
    let header = format!(
        "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n{}\r\n",
        cors_headers()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.flush();
}

fn extract_bearer_token(req: &ParsedHttpRequest) -> Option<String> {
    if let Some(auth_header) = req.headers.get("authorization") {
        let trimmed = auth_header.trim();
        if let Some(rest) = trimmed
            .strip_prefix("Bearer ")
            .or_else(|| trimmed.strip_prefix("bearer "))
        {
            let tok = rest.trim();
            if !tok.is_empty() {
                return Some(tok.to_owned());
            }
        }
    }
    if let Some(tok) = req.query.get("token") {
        let trimmed = tok.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    None
}

fn handle_sse_stream(
    stream: &mut TcpStream,
    since_seq: u64,
    backend: Arc<dyn LanRemoteBackend>,
    stop_flag: Arc<AtomicBool>,
) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-transform\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\n{}\r\n",
        cors_headers()
    );
    if stream.write_all(header.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }

    let (backlog, rx) = backend.subscribe_events(since_seq);
    let snap = backend.agent_status();
    let hello = serde_json::json!({
        "latestSeq": snap.latest_seq,
        "activeSessionId": snap.active_session_id,
        "activeTurnId": snap.active_turn_id,
        "running": snap.running,
    });
    if write_sse_frame(stream, None, "connected", &hello).is_err() {
        return;
    }

    let mut last_sent_seq = since_seq;
    for ev in backlog {
        if ev.seq <= last_sent_seq {
            continue;
        }
        last_sent_seq = ev.seq;
        let payload = serde_json::to_value(&ev).unwrap_or_else(|_| serde_json::json!({}));
        if write_sse_frame(stream, Some(ev.seq), "agent", &payload).is_err() {
            return;
        }
    }

    let mut last_keepalive = Instant::now();
    while !stop_flag.load(Ordering::Relaxed) {
        match rx.recv_timeout(Duration::from_secs(2)) {
            Ok(ev) => {
                if ev.seq <= last_sent_seq {
                    continue;
                }
                last_sent_seq = ev.seq;
                let payload = serde_json::to_value(&ev).unwrap_or_else(|_| serde_json::json!({}));
                if write_sse_frame(stream, Some(ev.seq), "agent", &payload).is_err() {
                    return;
                }
                last_keepalive = Instant::now();
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if last_keepalive.elapsed() >= Duration::from_secs(10) {
                    if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                        return;
                    }
                    last_keepalive = Instant::now();
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

fn write_sse_frame(
    stream: &mut TcpStream,
    id: Option<u64>,
    event_name: &str,
    data: &serde_json::Value,
) -> std::io::Result<()> {
    let encoded = serde_json::to_string(data).unwrap_or_else(|_| "{}".into());
    if let Some(seq) = id {
        stream.write_all(format!("id: {seq}\n").as_bytes())?;
    }
    stream.write_all(format!("event: {event_name}\ndata: {encoded}\n\n").as_bytes())?;
    stream.flush()
}

fn handle_connection(
    mut stream: TcpStream,
    peer_addr: SocketAddr,
    bound_port: u16,
    backend: Arc<dyn LanRemoteBackend>,
    auth: Arc<Mutex<AuthState>>,
    stop_flag: Arc<AtomicBool>,
) {
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err((code, msg)) => {
            write_json_response(
                &mut stream,
                code,
                &serde_json::json!({ "ok": false, "error": msg }),
            );
            return;
        }
    };

    if req.method == "OPTIONS" {
        write_cors_preflight(&mut stream);
        return;
    }

    let path = req.path.trim_end_matches('/');
    let path = if path.is_empty() { "/" } else { path };

    // Unauthenticated discovery probe
    if req.method == "GET" && (path == "/api/lan/ping" || path == "/health") {
        write_json_response(
            &mut stream,
            200,
            &serde_json::json!({
                "ok": true,
                "service": "ese-studio-lan",
                "version": env!("CARGO_PKG_VERSION"),
                "pcName": detect_pc_name(),
                "platform": std::env::consts::OS,
                "remoteAgentEnabled": true,
                "requiresPairing": true,
                "port": bound_port,
            }),
        );
        return;
    }

    // PIN -> Bearer token pairing endpoint
    if req.method == "POST" && path == "/api/lan/pair" {
        let parsed: serde_json::Value = match serde_json::from_slice(&req.body) {
            Ok(v) => v,
            Err(_) => {
                write_json_response(
                    &mut stream,
                    400,
                    &serde_json::json!({ "ok": false, "error": "Invalid JSON pairing payload." }),
                );
                return;
            }
        };
        let pin = parsed
            .get("pin")
            .or_else(|| parsed.get("apiKey"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let device_name = parsed
            .get("deviceName")
            .and_then(|v| v.as_str())
            .unwrap_or("Android Studio Client");
        let peer_ip = peer_addr.ip().to_string();

        let pair_res = {
            let mut guard = auth.lock().expect("lan remote auth mutex poisoned");
            guard.try_pair(pin, device_name, &peer_ip)
        };
        match pair_res {
            Ok((token, client)) => {
                write_json_response(
                    &mut stream,
                    200,
                    &serde_json::json!({
                        "ok": true,
                        "token": token,
                        "clientId": client.id,
                        "deviceName": client.device_name,
                        "pcName": detect_pc_name(),
                        "platform": std::env::consts::OS,
                        "version": env!("CARGO_PKG_VERSION"),
                        "port": bound_port,
                        "capabilities": ["agent", "swarm", "approvals", "sessions", "workspace", "telemetry"],
                    }),
                );
            }
            Err((code, msg)) => {
                write_json_response(
                    &mut stream,
                    code,
                    &serde_json::json!({ "ok": false, "error": msg }),
                );
            }
        }
        return;
    }

    // All remaining endpoints require valid Bearer authentication
    let authenticated = extract_bearer_token(&req).is_some_and(|tok| {
        auth.lock()
            .map(|mut guard| guard.verify_token(&tok))
            .unwrap_or(false)
    });
    if !authenticated {
        write_json_response(
            &mut stream,
            401,
            &serde_json::json!({
                "ok": false,
                "error": "Authentication required. Pair with the 6-digit PIN shown in Desktop ESE Studio."
            }),
        );
        return;
    }

    match (req.method.as_str(), path) {
        ("GET", "/api/lan/agent/status") => {
            let agent = backend.agent_status();
            let server = backend.server_summary();
            let hardware = backend.hardware_telemetry();
            let ese_telemetry = backend.ese_telemetry();
            let available_models = backend.available_models();
            write_json_response(
                &mut stream,
                200,
                &serde_json::json!({
                    "ok": true,
                    "pcName": hardware.hostname,
                    "platform": hardware.platform,
                    "version": env!("CARGO_PKG_VERSION"),
                    "agent": agent,
                    "server": server,
                    "hardware": hardware,
                    "eseTelemetry": ese_telemetry,
                    "availableModes": ["agent", "swarm", "chat"],
                    "availableApprovals": ["auto_read", "ask_all", "autonomous"],
                    "availableModels": available_models,
                }),
            );
        }
        ("GET", "/api/lan/telemetry") => {
            let server = backend.server_summary();
            let hardware = backend.hardware_telemetry();
            let ese_telemetry = backend.ese_telemetry();
            write_json_response(
                &mut stream,
                200,
                &serde_json::json!({
                    "ok": true,
                    "timestampMs": now_ms(),
                    "pcName": hardware.hostname,
                    "platform": hardware.platform,
                    "server": server,
                    "hardware": hardware,
                    "eseTelemetry": ese_telemetry,
                }),
            );
        }
        ("GET", "/api/lan/agent/sessions") => {
            let snap = backend.agent_status();
            let sessions = backend.list_sessions();
            write_json_response(
                &mut stream,
                200,
                &serde_json::json!({
                    "ok": true,
                    "activeSessionId": snap.active_session_id,
                    "sessions": sessions,
                }),
            );
        }
        ("POST", "/api/lan/agent/sessions") => {
            let title = serde_json::from_slice::<serde_json::Value>(&req.body)
                .ok()
                .and_then(|v| v.get("title").and_then(|t| t.as_str()).map(str::to_owned));
            match backend.create_session(title) {
                Ok(session) => {
                    write_json_response(
                        &mut stream,
                        200,
                        &serde_json::json!({ "ok": true, "session": session }),
                    );
                }
                Err(error) => {
                    write_json_response(
                        &mut stream,
                        400,
                        &serde_json::json!({ "ok": false, "error": error }),
                    );
                }
            }
        }
        ("POST", "/api/lan/agent/run") => {
            let run_req: LanRunRequest = match serde_json::from_slice(&req.body) {
                Ok(r) => r,
                Err(err) => {
                    write_json_response(
                        &mut stream,
                        400,
                        &serde_json::json!({ "ok": false, "error": format!("Invalid run payload: {err}") }),
                    );
                    return;
                }
            };
            match backend.run_agent(run_req) {
                Ok((session_id, turn_id, snap)) => {
                    write_json_response(
                        &mut stream,
                        200,
                        &serde_json::json!({
                            "ok": true,
                            "sessionId": session_id,
                            "turnId": turn_id,
                            "mode": snap.mode,
                            "workspace": snap.workspace,
                            "model": snap.model,
                            "latestSeq": snap.latest_seq,
                        }),
                    );
                }
                Err(error) => {
                    let code = if error.to_ascii_lowercase().contains("already running") {
                        409
                    } else {
                        400
                    };
                    write_json_response(
                        &mut stream,
                        code,
                        &serde_json::json!({ "ok": false, "error": error }),
                    );
                }
            }
        }
        ("GET", "/api/lan/agent/events") => {
            let since = req
                .query
                .get("since")
                .and_then(|s| s.parse::<u64>().ok())
                .or_else(|| {
                    req.headers
                        .get("last-event-id")
                        .and_then(|s| s.parse::<u64>().ok())
                })
                .unwrap_or(0);
            let mode_poll = req
                .query
                .get("mode")
                .is_some_and(|m| m.eq_ignore_ascii_case("poll"));
            let accept_json_only = req.headers.get("accept").is_some_and(|a| {
                a.to_ascii_lowercase().contains("application/json")
                    && !a.to_ascii_lowercase().contains("text/event-stream")
            });
            if mode_poll || accept_json_only {
                let limit = req
                    .query
                    .get("limit")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(200);
                let (latest_seq, events) = backend.events_since(since, limit);
                let snap = backend.agent_status();
                write_json_response(
                    &mut stream,
                    200,
                    &serde_json::json!({
                        "ok": true,
                        "latestSeq": latest_seq,
                        "running": snap.running,
                        "activeSessionId": snap.active_session_id,
                        "activeTurnId": snap.active_turn_id,
                        "events": events,
                    }),
                );
            } else {
                handle_sse_stream(&mut stream, since, backend, stop_flag);
            }
        }
        ("POST", "/api/lan/agent/stop") => match backend.stop_agent() {
            Ok(()) => {
                write_json_response(
                    &mut stream,
                    200,
                    &serde_json::json!({ "ok": true, "stopped": true }),
                );
            }
            Err(error) => {
                write_json_response(
                    &mut stream,
                    500,
                    &serde_json::json!({ "ok": false, "error": error }),
                );
            }
        },
        ("POST", "/api/lan/agent/approve") => {
            let parsed: serde_json::Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(_) => {
                    write_json_response(
                        &mut stream,
                        400,
                        &serde_json::json!({ "ok": false, "error": "Invalid JSON approval payload." }),
                    );
                    return;
                }
            };
            let call_id = parsed.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let allow = parsed
                .get("allow")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            match backend.approve_tool(call_id, allow) {
                Ok(()) => {
                    write_json_response(
                        &mut stream,
                        200,
                        &serde_json::json!({ "ok": true, "id": call_id, "allow": allow }),
                    );
                }
                Err(error) => {
                    write_json_response(
                        &mut stream,
                        400,
                        &serde_json::json!({ "ok": false, "error": error }),
                    );
                }
            }
        }
        ("GET", "/api/lan/agent/workspace") => {
            let snap = backend.agent_status();
            write_json_response(
                &mut stream,
                200,
                &serde_json::json!({
                    "ok": true,
                    "workspace": snap.workspace,
                    "recentWorkspaces": snap.recent_workspaces,
                }),
            );
        }
        ("POST", "/api/lan/agent/workspace") => {
            let parsed: serde_json::Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(_) => {
                    write_json_response(
                        &mut stream,
                        400,
                        &serde_json::json!({ "ok": false, "error": "Invalid JSON workspace payload." }),
                    );
                    return;
                }
            };
            let target = parsed
                .get("path")
                .or_else(|| parsed.get("workspace"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            match backend.set_workspace(target) {
                Ok(workspace) => {
                    let snap = backend.agent_status();
                    write_json_response(
                        &mut stream,
                        200,
                        &serde_json::json!({
                            "ok": true,
                            "workspace": workspace,
                            "recentWorkspaces": snap.recent_workspaces,
                        }),
                    );
                }
                Err(error) => {
                    write_json_response(
                        &mut stream,
                        400,
                        &serde_json::json!({ "ok": false, "error": error }),
                    );
                }
            }
        }
        ("POST", "/api/lan/agent/configure") => {
            let patch: LanConfigurePatch = match serde_json::from_slice(&req.body) {
                Ok(p) => p,
                Err(err) => {
                    write_json_response(
                        &mut stream,
                        400,
                        &serde_json::json!({ "ok": false, "error": format!("Invalid configure payload: {err}") }),
                    );
                    return;
                }
            };
            match backend.configure_agent(patch) {
                Ok(agent) => {
                    write_json_response(
                        &mut stream,
                        200,
                        &serde_json::json!({ "ok": true, "agent": agent }),
                    );
                }
                Err(error) => {
                    write_json_response(
                        &mut stream,
                        400,
                        &serde_json::json!({ "ok": false, "error": error }),
                    );
                }
            }
        }
        ("GET", p) if p.starts_with("/api/lan/agent/sessions/") => {
            let sid = &p["/api/lan/agent/sessions/".len()..];
            if sid.is_empty() || sid.contains('/') {
                write_json_response(
                    &mut stream,
                    404,
                    &serde_json::json!({ "ok": false, "error": "Session not found." }),
                );
                return;
            }
            match backend.get_session(sid) {
                Some(session) => {
                    let snap = backend.agent_status();
                    write_json_response(
                        &mut stream,
                        200,
                        &serde_json::json!({
                            "ok": true,
                            "active": snap.active_session_id == session.id,
                            "running": snap.running && snap.active_session_id == session.id,
                            "pendingApprovals": snap.pending_approvals,
                            "session": session,
                        }),
                    );
                }
                None => {
                    write_json_response(
                        &mut stream,
                        404,
                        &serde_json::json!({ "ok": false, "error": format!("Session not found: {sid}") }),
                    );
                }
            }
        }
        ("POST", p) if p.starts_with("/api/lan/agent/sessions/") && p.ends_with("/activate") => {
            let inner = &p["/api/lan/agent/sessions/".len()..p.len() - "/activate".len()];
            if inner.is_empty() || inner.contains('/') {
                write_json_response(
                    &mut stream,
                    404,
                    &serde_json::json!({ "ok": false, "error": "Session not found." }),
                );
                return;
            }
            match backend.activate_session(inner) {
                Ok(session) => {
                    write_json_response(
                        &mut stream,
                        200,
                        &serde_json::json!({ "ok": true, "session": session }),
                    );
                }
                Err(error) => {
                    let code = if error.contains("not found") || error.contains("Not found") {
                        404
                    } else {
                        409
                    };
                    write_json_response(
                        &mut stream,
                        code,
                        &serde_json::json!({ "ok": false, "error": error }),
                    );
                }
            }
        }
        _ => {
            write_json_response(
                &mut stream,
                404,
                &serde_json::json!({ "ok": false, "error": format!("Unknown endpoint: {} {}", req.method, path) }),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::AgentBridgeManager;
    use std::io::{BufRead, BufReader};

    struct MockBackend {
        agent: Arc<AgentBridgeManager>,
        stopped_count: Arc<Mutex<u32>>,
        approved_calls: Arc<Mutex<Vec<(String, bool)>>>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                agent: Arc::new(AgentBridgeManager::new_in_memory()),
                stopped_count: Arc::new(Mutex::new(0)),
                approved_calls: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl LanRemoteBackend for MockBackend {
        fn agent_status(&self) -> AgentSnapshotStatus {
            self.agent.status_snapshot()
        }
        fn list_sessions(&self) -> Vec<AgentSessionSummary> {
            self.agent.list_sessions()
        }
        fn get_session(&self, id: &str) -> Option<AgentSessionRecord> {
            self.agent.get_session(id)
        }
        fn create_session(&self, title: Option<String>) -> Result<AgentSessionSummary, String> {
            Ok(self.agent.create_session_local(title))
        }
        fn activate_session(&self, id: &str) -> Result<AgentSessionRecord, String> {
            self.agent.activate_session_local(id)
        }
        fn run_agent(
            &self,
            req: LanRunRequest,
        ) -> Result<(String, String, AgentSnapshotStatus), String> {
            let (sid, tid) = self.agent.record_turn_for_test(
                req.session_id,
                req.turn_id,
                req.prompt,
                req.mode,
            )?;
            Ok((sid, tid, self.agent.status_snapshot()))
        }
        fn stop_agent(&self) -> Result<(), String> {
            *self.stopped_count.lock().unwrap() += 1;
            self.agent.inject_event_for_test(serde_json::json!({
                "type": "turn_done",
                "id": self.agent.status_snapshot().active_turn_id.unwrap_or_default(),
                "tokens": 0,
                "tok_per_sec": 0.0,
                "elapsed_s": 0.1,
                "cancelled": true
            }));
            Ok(())
        }
        fn approve_tool(&self, call_id: &str, allow: bool) -> Result<(), String> {
            self.approved_calls
                .lock()
                .unwrap()
                .push((call_id.to_owned(), allow));
            self.agent.apply_approval_resolution(call_id, allow, None);
            Ok(())
        }
        fn set_workspace(&self, path: &str) -> Result<String, String> {
            self.agent.set_workspace_local(path)
        }
        fn configure_agent(&self, patch: LanConfigurePatch) -> Result<AgentSnapshotStatus, String> {
            if let Some(ws) = patch.workspace {
                self.agent.set_workspace_local(&ws)?;
            }
            Ok(self.agent.status_snapshot())
        }
        fn events_since(&self, since_seq: u64, limit: usize) -> (u64, Vec<SequencedAgentEvent>) {
            self.agent.events_since(since_seq, limit)
        }
        fn subscribe_events(
            &self,
            since_seq: u64,
        ) -> (
            Vec<SequencedAgentEvent>,
            mpsc::Receiver<SequencedAgentEvent>,
        ) {
            self.agent.subscribe_events(since_seq)
        }
        fn server_summary(&self) -> LanServerSummary {
            LanServerSummary {
                active: true,
                ready: true,
                model_id: Some("qwen3-coder-30b".into()),
                model_name: Some("Qwen3-Coder-30B".into()),
                base_url: Some("http://127.0.0.1:8080/v1".into()),
                lan_base_url: None,
                port: Some(8080),
                context: Some(65536),
                kv_type: Some("turbo4_0".into()),
                slots: Some(2),
                backend: Some("auto".into()),
                uptime_seconds: 120,
            }
        }
        fn available_models(&self) -> Vec<String> {
            vec!["Qwen3-Coder-30B".into()]
        }
        fn ese_telemetry(&self) -> Option<serde_json::Value> {
            Some(serde_json::json!({
                "throughput": { "decode_tps": 64.5, "prompt_tps": 420.0 }
            }))
        }
        fn hardware_telemetry(&self) -> LanHardwareTelemetry {
            LanHardwareTelemetry {
                hostname: "test-pc".into(),
                platform: "linux".into(),
                logical_cpus: 16,
                ram_total_bytes: 32 * 1024 * 1024 * 1024,
                ram_available_bytes: 20 * 1024 * 1024 * 1024,
                gpus: vec![LanGpuTelemetry {
                    name: "Test GPU".into(),
                    vram_used_mib: 8192,
                    vram_total_mib: 24576,
                    utilization_pct: Some(72),
                    temperature_c: Some(61),
                }],
            }
        }
    }

    #[test]
    fn parses_nvidia_smi_telemetry_cleanly() {
        let parsed = parse_nvidia_smi_telemetry(
            "NVIDIA GeForce RTX 4090, 12400, 24564, 88, 67\nNVIDIA RTX A4000, 2048, 16384, [N/A], 42\n",
        );
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(parsed[0].vram_used_mib, 12400);
        assert_eq!(parsed[0].vram_total_mib, 24564);
        assert_eq!(parsed[0].utilization_pct, Some(88));
        assert_eq!(parsed[0].temperature_c, Some(67));
        assert_eq!(parsed[1].utilization_pct, None);
        assert_eq!(parsed[1].temperature_c, Some(42));
    }

    #[test]
    fn end_to_end_lan_remote_api_pairing_run_events_approve_stop_and_workspace() {
        let mock = Arc::new(MockBackend::new());
        let mgr = LanRemoteManager::default();
        let status = mgr
            .start_with_backend(
                LanRemoteStartRequest {
                    port: 0,
                    host: "127.0.0.1".into(),
                    api_key: None,
                },
                mock.clone(),
            )
            .expect("server starts on ephemeral port");
        assert!(status.active);
        assert!(status.port > 0);
        let base = format!("http://127.0.0.1:{}", status.port);

        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();

        // 1. CORS preflight succeeds
        let opt = client
            .request(
                reqwest::Method::OPTIONS,
                format!("{base}/api/lan/agent/status"),
            )
            .send()
            .unwrap();
        assert_eq!(opt.status().as_u16(), 204);
        assert_eq!(
            opt.headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );

        // 2. Unauthenticated ping works
        let ping: serde_json::Value = client
            .get(format!("{base}/api/lan/ping"))
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(ping["service"], "ese-studio-lan");
        assert_eq!(ping["remoteAgentEnabled"], true);

        // 3. Unauthenticated agent status is rejected with 401
        let unauth = client
            .get(format!("{base}/api/lan/agent/status"))
            .send()
            .unwrap();
        assert_eq!(unauth.status().as_u16(), 401);

        // 4. Wrong PIN fails with 401
        let wrong_pin = client
            .post(format!("{base}/api/lan/pair"))
            .json(&serde_json::json!({ "pin": "000000", "deviceName": "Pixel" }))
            .send()
            .unwrap();
        assert_eq!(wrong_pin.status().as_u16(), 401);

        // 5. Correct PIN issues Bearer token
        let pair: serde_json::Value = client
            .post(format!("{base}/api/lan/pair"))
            .json(&serde_json::json!({ "pin": status.pairing_pin, "deviceName": "Android Test" }))
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(pair["ok"], true);
        let token = pair["token"].as_str().unwrap().to_owned();
        assert!(token.starts_with("ese_lan_"));
        assert_eq!(mgr.status().paired_count, 1);

        // 6. Authenticated status + telemetry return PC GPU & server info
        let agent_status: serde_json::Value = client
            .get(format!("{base}/api/lan/agent/status"))
            .bearer_auth(&token)
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(agent_status["ok"], true);
        assert_eq!(agent_status["server"]["modelName"], "Qwen3-Coder-30B");
        assert_eq!(agent_status["hardware"]["gpus"][0]["name"], "Test GPU");
        assert_eq!(
            agent_status["eseTelemetry"]["throughput"]["decode_tps"],
            64.5
        );

        // 7. Workspace validation & update
        let tmp_ws = std::env::temp_dir();
        let ws_res: serde_json::Value = client
            .post(format!("{base}/api/lan/agent/workspace"))
            .bearer_auth(&token)
            .json(&serde_json::json!({ "path": tmp_ws.to_string_lossy() }))
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(ws_res["ok"], true);

        // 8. Dispatch run, inject approval + deltas, poll events, approve, stop
        let run_res: serde_json::Value = client
            .post(format!("{base}/api/lan/agent/run"))
            .bearer_auth(&token)
            .json(&serde_json::json!({ "prompt": "Check build scripts", "mode": "agent" }))
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(run_res["ok"], true);
        let session_id = run_res["sessionId"].as_str().unwrap().to_owned();
        let turn_id = run_res["turnId"].as_str().unwrap().to_owned();

        mock.agent.inject_event_for_test(serde_json::json!({
            "type": "tool_approval_request",
            "id": "call-42",
            "turn_id": turn_id,
            "tool": "edit_file",
            "args": { "path": "README.md" },
            "summary": "Edit README.md",
            "risk": "write"
        }));

        let polled: serde_json::Value = client
            .get(format!("{base}/api/lan/agent/events?mode=poll&since=0"))
            .bearer_auth(&token)
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(polled["ok"], true);
        assert!(polled["events"].as_array().unwrap().len() >= 2);

        // 9. SSE stream replays backlog cleanly
        let sse_resp = client
            .get(format!("{base}/api/lan/agent/events?since=0&token={token}"))
            .send()
            .unwrap();
        assert_eq!(sse_resp.status().as_u16(), 200);
        assert!(sse_resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .contains("text/event-stream"));
        let mut reader = BufReader::new(sse_resp);
        let mut line = String::new();
        let mut saw_connected = false;
        let mut saw_agent = false;
        for _ in 0..12 {
            line.clear();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            if line.contains("event: connected") {
                saw_connected = true;
            }
            if line.contains("event: agent") {
                saw_agent = true;
                break;
            }
        }
        assert!(saw_connected && saw_agent);
        drop(reader);

        // 10. Remote Approve & Stop
        let approve_res: serde_json::Value = client
            .post(format!("{base}/api/lan/agent/approve"))
            .bearer_auth(&token)
            .json(&serde_json::json!({ "id": "call-42", "allow": true }))
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(approve_res["ok"], true);
        assert_eq!(
            *mock.approved_calls.lock().unwrap(),
            vec![("call-42".to_string(), true)]
        );

        let stop_res: serde_json::Value = client
            .post(format!("{base}/api/lan/agent/stop"))
            .bearer_auth(&token)
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(stop_res["stopped"], true);
        assert_eq!(*mock.stopped_count.lock().unwrap(), 1);

        // 11. Sessions list + detail fetch
        let sessions_list: serde_json::Value = client
            .get(format!("{base}/api/lan/agent/sessions"))
            .bearer_auth(&token)
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(sessions_list["ok"], true);
        assert!(!sessions_list["sessions"].as_array().unwrap().is_empty());

        let sess_detail: serde_json::Value = client
            .get(format!("{base}/api/lan/agent/sessions/{session_id}"))
            .bearer_auth(&token)
            .send()
            .unwrap()
            .json()
            .unwrap();
        assert_eq!(sess_detail["ok"], true);
        assert_eq!(sess_detail["session"]["id"], session_id);

        // 12. Revoking clients invalidates existing token immediately
        mgr.revoke_clients();
        let revoked = client
            .get(format!("{base}/api/lan/agent/status"))
            .bearer_auth(&token)
            .send()
            .unwrap();
        assert_eq!(revoked.status().as_u16(), 401);

        mgr.stop().unwrap();
    }
}
