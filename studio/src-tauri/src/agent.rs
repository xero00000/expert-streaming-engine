use serde::{Deserialize, Serialize};
use std::{
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdin, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
use tauri::{AppHandle, Emitter};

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

struct AgentBridgeProcess {
    child: Child,
    stdin: ChildStdin,
    pid: u32,
    stopping: Arc<AtomicBool>,
}

#[derive(Default)]
pub struct AgentBridgeManager {
    inner: Mutex<Option<AgentBridgeProcess>>,
}

/// Normalize any user-entered local or LAN endpoint URL into `(root_url, api_v1_url)`.
///
/// Examples:
/// - `http://192.168.1.119:8080/v1` -> `("http://192.168.1.119:8080", "http://192.168.1.119:8080/v1")`
/// - `192.168.1.119:8080` -> `("http://192.168.1.119:8080", "http://192.168.1.119:8080/v1")`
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

impl AgentBridgeManager {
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
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(event) = parse_bridge_event_line(&line) {
                    let _ = app_handle.emit("agent-event", event);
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
                let _ = app_handle.emit(
                    "agent-event",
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
            normalize_remote_endpoint("http://192.168.1.119:8080/v1").unwrap(),
            (
                "http://192.168.1.119:8080".to_string(),
                "http://192.168.1.119:8080/v1".to_string(),
            )
        );
        assert_eq!(
            normalize_remote_endpoint("http://192.168.1.119:8080/v1/").unwrap(),
            (
                "http://192.168.1.119:8080".to_string(),
                "http://192.168.1.119:8080/v1".to_string(),
            )
        );
        assert_eq!(
            normalize_remote_endpoint("192.168.1.119:8080").unwrap(),
            (
                "http://192.168.1.119:8080".to_string(),
                "http://192.168.1.119:8080/v1".to_string(),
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
        assert!(normalize_remote_endpoint("ftp://192.168.1.10:8080").is_err());
        assert!(normalize_remote_endpoint("http:///v1").is_err());
    }

    #[test]
    fn parses_ndjson_bridge_event_lines_and_ignores_noise() {
        let ready = parse_bridge_event_line(
            r#"{"type":"ready","version":"2.15.0","workspace":"/tmp/repo","endpoint":"http://127.0.0.1:8080/v1","mode":"agent","memory_count":3}"#,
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
            endpoint: "192.168.1.119:8080".into(),
            model: Some("qwen3-coder".into()),
            api_key: Some("secret-key".into()),
            workspace: Some(r"C:\Users\dev\My Project".into()),
            mode: "SWARM".into(),
            approval: "autonomous".into(),
            swarm_workers: Some(99),
        });
        assert_eq!(cfg["type"], "configure");
        assert_eq!(cfg["endpoint"], "http://192.168.1.119:8080/v1");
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
}
