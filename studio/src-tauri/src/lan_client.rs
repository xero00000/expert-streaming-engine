use serde::Serialize;
use std::{
    collections::HashMap,
    io::{BufRead, BufReader},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};
use tauri::{AppHandle, Emitter};

use crate::lan_remote::DEFAULT_LAN_REMOTE_PORT;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LanRemoteStreamStateEvent {
    pub stream_id: String,
    pub connected: bool,
    pub unauthorized: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LanRemoteStreamAgentEvent {
    pub stream_id: String,
    pub seq: u64,
    pub timestamp_ms: u64,
    pub session_id: String,
    pub event: serde_json::Value,
}

#[derive(Default)]
pub struct LanClientManager {
    streams: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

/// Normalize a Desktop LAN Control URL (`http://<host>:<port>`).
pub fn normalize_lan_control_url(raw: &str, default_port: u16) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Desktop PC address cannot be empty.".into());
    }

    let with_scheme = if trimmed.contains("://") {
        let lower = trimmed.to_ascii_lowercase();
        if !lower.starts_with("http://") && !lower.starts_with("https://") {
            return Err("Desktop PC address must use http:// or https://.".into());
        }
        trimmed.to_owned()
    } else {
        format!("http://{trimmed}")
    };

    let without_trailing = with_scheme.trim_end_matches('/');
    let scheme_end = without_trailing.find("://").map(|i| i + 3).unwrap_or(0);
    let scheme = &without_trailing[..scheme_end];
    let after_scheme = &without_trailing[scheme_end..];
    let authority = after_scheme.split('/').next().unwrap_or("").trim();
    if authority.is_empty() {
        return Err("Desktop PC address is missing a hostname or IP.".into());
    }

    let has_port = if authority.starts_with('[') {
        authority
            .split_once("]:")
            .is_some_and(|(_, p)| !p.is_empty())
    } else {
        authority.contains(':')
    };

    if has_port || scheme.eq_ignore_ascii_case("https://") {
        Ok(format!("{scheme}{authority}"))
    } else {
        Ok(format!("{scheme}{authority}:{default_port}"))
    }
}

fn validate_lan_api_path(path: &str) -> Result<String, String> {
    let trimmed = path.trim();
    if !trimmed.starts_with("/api/lan/") {
        return Err("Remote LAN request path must start with /api/lan/.".into());
    }
    if trimmed.contains("..") || trimmed.contains('\r') || trimmed.contains('\n') {
        return Err("Remote LAN request path contains invalid characters.".into());
    }
    Ok(trimmed.to_owned())
}

fn extract_error_detail(status: u16, body: &str) -> String {
    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(err) = parsed.get("error").and_then(|v| v.as_str()) {
            if !err.trim().is_empty() {
                return format!("HTTP {status}: {}", err.trim());
            }
        }
    }
    let snippet: String = body.trim().chars().take(240).collect();
    if snippet.is_empty() {
        format!("HTTP {status}")
    } else {
        format!("HTTP {status}: {snippet}")
    }
}

pub async fn lan_remote_ping_async(base_url: String) -> Result<serde_json::Value, String> {
    let root = normalize_lan_control_url(&base_url, DEFAULT_LAN_REMOTE_PORT)?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(4))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let url = format!("{root}/api/lan/ping");
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("Could not reach Desktop PC at {root}: {e}"))?;
    let status = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(extract_error_detail(status, &text));
    }
    serde_json::from_str::<serde_json::Value>(&text)
        .map_err(|e| format!("Invalid ping response from Desktop PC: {e}"))
}

pub async fn lan_remote_pair_async(
    base_url: String,
    pin: String,
    device_name: String,
) -> Result<serde_json::Value, String> {
    let root = normalize_lan_control_url(&base_url, DEFAULT_LAN_REMOTE_PORT)?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(4))
        .timeout(Duration::from_secs(8))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let url = format!("{root}/api/lan/pair");
    let resp = client
        .post(&url)
        .json(&serde_json::json!({
            "pin": pin.trim(),
            "deviceName": device_name.trim(),
        }))
        .send()
        .await
        .map_err(|e| format!("Pairing request failed for {root}: {e}"))?;
    let status = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(extract_error_detail(status, &text));
    }
    serde_json::from_str::<serde_json::Value>(&text)
        .map_err(|e| format!("Invalid pairing response from Desktop PC: {e}"))
}

pub async fn lan_remote_request_async(
    base_url: String,
    path: String,
    method: String,
    token: Option<String>,
    body: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    let root = normalize_lan_control_url(&base_url, DEFAULT_LAN_REMOTE_PORT)?;
    let clean_path = validate_lan_api_path(&path)?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(4))
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let url = format!("{root}{clean_path}");

    let mut req = match method.trim().to_ascii_uppercase().as_str() {
        "POST" => client.post(&url),
        "GET" => client.get(&url),
        other => return Err(format!("Unsupported HTTP method: {other}")),
    };
    if let Some(tok) = token.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
        req = req.bearer_auth(tok);
    }
    if let Some(payload) = body {
        req = req.json(&payload);
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("LAN request failed ({clean_path}): {e}"))?;
    let status = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(extract_error_detail(status, &text));
    }
    serde_json::from_str::<serde_json::Value>(&text)
        .map_err(|e| format!("Invalid JSON response from Desktop PC ({clean_path}): {e}"))
}

impl LanClientManager {
    pub fn start_stream(
        &self,
        stream_id: String,
        base_url: String,
        token: String,
        since: u64,
        app: AppHandle,
    ) -> Result<(), String> {
        let root = normalize_lan_control_url(&base_url, DEFAULT_LAN_REMOTE_PORT)?;
        let tok = token.trim().to_owned();
        if tok.is_empty() {
            return Err("Authentication token is required for event streaming.".into());
        }

        let cancelled = Arc::new(AtomicBool::new(false));
        {
            let mut guard = self
                .streams
                .lock()
                .map_err(|_| "lan client stream state poisoned".to_string())?;
            if let Some(prev) = guard.insert(stream_id.clone(), Arc::clone(&cancelled)) {
                prev.store(true, Ordering::Relaxed);
            }
        }

        let sid = stream_id.clone();
        thread::spawn(move || {
            let result = run_sse_stream_loop(&sid, &root, &tok, since, &cancelled, &app);
            if !cancelled.load(Ordering::Relaxed) {
                let (unauthorized, error) = match result {
                    Ok(()) => (false, None),
                    Err((unauth, msg)) => (unauth, Some(msg)),
                };
                let _ = app.emit(
                    "lan-remote-stream-state",
                    LanRemoteStreamStateEvent {
                        stream_id: sid,
                        connected: false,
                        unauthorized,
                        error,
                    },
                );
            }
        });

        Ok(())
    }

    pub fn stop_stream(&self, stream_id: &str) {
        if let Ok(mut guard) = self.streams.lock() {
            if let Some(flag) = guard.remove(stream_id) {
                flag.store(true, Ordering::Relaxed);
            }
        }
    }

    pub fn stop_all(&self) {
        if let Ok(mut guard) = self.streams.lock() {
            for (_, flag) in guard.drain() {
                flag.store(true, Ordering::Relaxed);
            }
        }
    }
}

fn run_sse_stream_loop(
    stream_id: &str,
    root: &str,
    token: &str,
    since: u64,
    cancelled: &AtomicBool,
    app: &AppHandle,
) -> Result<(), (bool, String)> {
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(45))
        .build()
        .map_err(|e| (false, format!("SSE client error: {e}")))?;

    let url = format!("{root}/api/lan/agent/events?since={since}");
    let resp = client
        .get(&url)
        .bearer_auth(token)
        .header("Accept", "text/event-stream")
        .send()
        .map_err(|e| (false, format!("Stream connection failed: {e}")))?;

    let status = resp.status().as_u16();
    if status == 401 {
        return Err((
            true,
            "Authentication expired or revoked on Desktop PC.".into(),
        ));
    }
    if !(200..300).contains(&status) {
        let body = resp.text().unwrap_or_default();
        return Err((false, extract_error_detail(status, &body)));
    }

    let _ = app.emit(
        "lan-remote-stream-state",
        LanRemoteStreamStateEvent {
            stream_id: stream_id.to_owned(),
            connected: true,
            unauthorized: false,
            error: None,
        },
    );

    let reader = BufReader::new(resp);
    let mut current_event_name = String::new();
    let mut data_lines: Vec<String> = Vec::new();

    for line_res in reader.lines() {
        if cancelled.load(Ordering::Relaxed) {
            return Ok(());
        }
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                if cancelled.load(Ordering::Relaxed) {
                    return Ok(());
                }
                return Err((false, format!("Event stream interrupted: {e}")));
            }
        };

        if line.is_empty() {
            if !data_lines.is_empty() {
                let raw_data = data_lines.join("\n");
                if current_event_name == "agent" || current_event_name.is_empty() {
                    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw_data) {
                        if let Some(inner_ev) = parsed.get("event").cloned() {
                            let seq = parsed.get("seq").and_then(|v| v.as_u64()).unwrap_or(0);
                            let timestamp_ms = parsed
                                .get("timestampMs")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0);
                            let session_id = parsed
                                .get("sessionId")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_owned();
                            let _ = app.emit(
                                "lan-remote-event",
                                LanRemoteStreamAgentEvent {
                                    stream_id: stream_id.to_owned(),
                                    seq,
                                    timestamp_ms,
                                    session_id,
                                    event: inner_ev,
                                },
                            );
                        }
                    }
                }
                data_lines.clear();
            }
            current_event_name.clear();
            continue;
        }

        if line.starts_with(':') {
            continue;
        }
        if let Some(name) = line.strip_prefix("event:") {
            current_event_name = name.trim().to_owned();
        } else if let Some(data) = line.strip_prefix("data:") {
            data_lines.push(data.trim_start().to_owned());
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_lan_control_urls_with_default_port() {
        assert_eq!(
            normalize_lan_control_url("198.51.100.10", 8765).unwrap(),
            "http://198.51.100.10:8765"
        );
        assert_eq!(
            normalize_lan_control_url("http://198.51.100.10:9000/api/lan/ping", 8765).unwrap(),
            "http://198.51.100.10:9000"
        );
        assert_eq!(
            normalize_lan_control_url("workstation.local:8765/", 8765).unwrap(),
            "http://workstation.local:8765"
        );
        assert_eq!(
            normalize_lan_control_url("https://pc.example.com/api/lan/agent/status", 8765).unwrap(),
            "https://pc.example.com"
        );
        assert!(normalize_lan_control_url("", 8765).is_err());
        assert!(normalize_lan_control_url("ftp://198.51.100.10", 8765).is_err());
    }

    #[test]
    fn validates_lan_api_paths_safely() {
        assert_eq!(
            validate_lan_api_path("/api/lan/agent/status").unwrap(),
            "/api/lan/agent/status"
        );
        assert!(validate_lan_api_path("/etc/passwd").is_err());
        assert!(validate_lan_api_path("/api/lan/../../secret").is_err());
    }
}
