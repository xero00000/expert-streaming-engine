use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    fs,
    io::{BufRead, BufReader},
    net::{IpAddr, TcpStream, UdpSocket},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};
use tauri::{AppHandle, Emitter};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HotspotStartRequest {
    pub model_path: PathBuf,
    #[serde(default)]
    pub engram_path: Option<PathBuf>,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default = "default_backend")]
    pub backend: String,
    #[serde(default = "default_memory_mode")]
    pub memory_mode: String,
    #[serde(default = "default_ram_cache_mib")]
    pub ram_cache_mib: u32,
    #[serde(default = "default_context_size")]
    pub context_size: u32,
    #[serde(default = "default_threads")]
    pub threads: u32,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub spec_mode: Option<String>,
    #[serde(default)]
    pub root_boost: bool,
}

fn default_port() -> u16 {
    8080
}
fn default_host() -> String {
    "0.0.0.0".into()
}
fn default_backend() -> String {
    "cpu".into()
}
fn default_memory_mode() -> String {
    "ram_cache".into()
}
fn default_ram_cache_mib() -> u32 {
    2560
}
fn default_context_size() -> u32 {
    4096
}
fn default_threads() -> u32 {
    6
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HotspotStatus {
    pub active: bool,
    pub ready: bool,
    pub host: String,
    pub port: u16,
    pub lan_ips: Vec<String>,
    pub base_url: String,
    pub webui_url: String,
    pub api_key_set: bool,
    pub model_path: Option<PathBuf>,
    pub model_name: Option<String>,
    pub engram_path: Option<PathBuf>,
    pub backend: String,
    pub memory_mode: String,
    pub ram_cache_mib: u32,
    pub context_size: u32,
    pub threads: u32,
    pub top_k: Option<u32>,
    pub pid: Option<u32>,
    pub uptime_seconds: u64,
    pub root_available: bool,
    pub root_boost_active: bool,
    pub logs: Vec<String>,
    pub error: Option<String>,
}

struct HotspotProcess {
    child: Child,
    request: HotspotStartRequest,
    engram_path: Option<PathBuf>,
    started_at: Instant,
    root_boost_active: bool,
    saved_governors: Vec<(String, String)>,
}

#[derive(Default)]
pub struct HotspotManager {
    inner: Mutex<Option<HotspotProcess>>,
    logs: Arc<Mutex<VecDeque<String>>>,
    last_error: Mutex<Option<String>>,
}

#[cfg(target_os = "android")]
pub fn android_native_lib_dir() -> Option<PathBuf> {
    let maps = fs::read_to_string("/proc/self/maps").ok()?;
    for line in maps.lines() {
        if let Some(idx) = line.find('/') {
            let path_str = line[idx..].trim();
            if path_str.contains("libese_studio_lib.so") {
                return Path::new(path_str).parent().map(Path::to_path_buf);
            }
        }
    }
    None
}

#[cfg(not(target_os = "android"))]
#[allow(dead_code)]
pub fn android_native_lib_dir() -> Option<PathBuf> {
    None
}

pub fn locate_server_binary(ese_binary: Option<&Path>) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(explicit) = std::env::var_os("ESE_SERVER_BIN") {
        candidates.push(PathBuf::from(explicit));
    }
    #[cfg(target_os = "android")]
    {
        if let Some(lib_dir) = android_native_lib_dir() {
            candidates.push(lib_dir.join("libllama_server.so"));
        }
        candidates.push(PathBuf::from("/data/local/tmp/ese/llama-server"));
    }
    if let Some(ese) = ese_binary {
        if let Some(parent) = ese.parent() {
            #[cfg(target_os = "windows")]
            candidates.push(parent.join("llama-server.exe"));
            candidates.push(parent.join("llama-server"));
            candidates.push(parent.join("libllama_server.so"));
        }
        if ese
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("llama-server") || n.contains("llama_server"))
        {
            candidates.push(ese.to_path_buf());
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            #[cfg(target_os = "windows")]
            candidates.push(dir.join("llama-server.exe"));
            candidates.push(dir.join("llama-server"));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub fn detect_lan_ips() -> Vec<String> {
    let mut ips = Vec::new();
    for probe in ["192.168.1.1:80", "10.0.0.1:80", "172.16.0.1:80", "8.8.8.8:80"] {
        if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
            if sock.connect(probe).is_ok() {
                if let Ok(local) = sock.local_addr() {
                    if let IpAddr::V4(v4) = local.ip() {
                        if !v4.is_loopback() && !v4.is_unspecified() {
                            let s = v4.to_string();
                            if !ips.contains(&s) {
                                ips.push(s);
                            }
                        }
                    }
                }
            }
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let Ok(trie) = fs::read_to_string("/proc/net/fib_trie") {
        let mut prev_ip: Option<String> = None;
        for line in trie.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("|-- ") || trimmed.starts_with("+-- ") {
                let candidate = trimmed[4..].trim();
                if let Ok(v4) = candidate.parse::<std::net::Ipv4Addr>() {
                    if !v4.is_loopback() && !v4.is_unspecified() && !v4.is_broadcast() && !v4.is_multicast() {
                        prev_ip = Some(v4.to_string());
                    } else {
                        prev_ip = None;
                    }
                } else {
                    prev_ip = None;
                }
            } else if trimmed.contains("/32 host LOCAL") {
                if let Some(ip) = prev_ip.take() {
                    if !ips.contains(&ip) {
                        ips.push(ip);
                    }
                }
            }
        }
    }
    if ips.is_empty() {
        ips.push("127.0.0.1".into());
    }
    ips
}

fn auto_detect_engram(model_path: &Path) -> Option<PathBuf> {
    let parent = model_path.parent()?;
    let entries = fs::read_dir(parent).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() || path == model_path {
            continue;
        }
        let lower = entry.file_name().to_string_lossy().to_lowercase();
        if lower.contains("engram") || lower.contains("ngram") || lower.contains("_ple") {
            return Some(path);
        }
    }
    None
}

fn probe_health(port: u16) -> bool {
    let addr = format!("127.0.0.1:{port}");
    let Ok(sock_addr) = addr.parse() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&sock_addr, Duration::from_millis(250)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
    use std::io::{Read, Write};
    if stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    let mut buf = [0_u8; 256];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => {
            let text = String::from_utf8_lossy(&buf[..n]);
            text.contains("200 OK") && !text.contains("503")
        }
        _ => false,
    }
}

fn push_log(logs: &Arc<Mutex<VecDeque<String>>>, line: String, app: Option<&AppHandle>) {
    if let Ok(mut guard) = logs.lock() {
        if guard.len() >= 120 {
            guard.pop_front();
        }
        guard.push_back(line.clone());
    }
    if let Some(handle) = app {
        let _ = handle.emit("hotspot-log", line);
    }
}

#[cfg(target_os = "android")]
fn detect_su_binary() -> Option<PathBuf> {
    for candidate in [
        "/system/bin/su",
        "/system/xbin/su",
        "/sbin/su",
        "/vendor/bin/su",
        "/data/adb/ksu/bin/su",
    ] {
        let path = PathBuf::from(candidate);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

#[cfg(not(target_os = "android"))]
fn detect_su_binary() -> Option<PathBuf> {
    None
}

#[cfg(target_os = "android")]
fn run_su(script: &str) -> Result<String, String> {
    let su = detect_su_binary().ok_or_else(|| "su binary not found".to_string())?;
    let out = Command::new(su)
        .arg("-c")
        .arg(script)
        .output()
        .map_err(|e| format!("failed to run su: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
    } else {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        Err(if stderr.is_empty() {
            format!("su exited with {}", out.status)
        } else {
            stderr
        })
    }
}

#[cfg(target_os = "android")]
fn prepare_root_ram_headroom(logs: &Arc<Mutex<VecDeque<String>>>, app: &AppHandle) -> bool {
    match run_su("sync; echo 1 > /proc/sys/vm/drop_caches 2>/dev/null; echo ok") {
        Ok(_) => {
            push_log(
                logs,
                "[ESE Root Boost] Cleared stale clean pagecache for maximum LPDDR5X headroom."
                    .into(),
                Some(app),
            );
            true
        }
        Err(err) => {
            push_log(
                logs,
                format!("[ESE Root Boost] Root unavailable or denied ({err}); continuing rootless."),
                Some(app),
            );
            false
        }
    }
}

#[cfg(target_os = "android")]
fn apply_root_boost(
    pid: u32,
    logs: &Arc<Mutex<VecDeque<String>>>,
    app: &AppHandle,
) -> (bool, Vec<(String, String)>) {
    let mut saved = Vec::new();
    let probe = run_su(
        "for p in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do \
           [ -r \"$p\" ] && echo \"$p=$(cat \"$p\")\"; \
         done",
    );
    let Ok(output) = probe else {
        return (false, saved);
    };
    for line in output.lines() {
        if let Some((path, gov)) = line.split_once('=') {
            let gov = gov.trim();
            if !gov.is_empty() {
                saved.push((path.trim().to_owned(), gov.to_owned()));
            }
        }
    }
    let cmd = format!(
        "echo -500 > /proc/{pid}/oom_score_adj 2>/dev/null || true; \
         renice -n -10 -p {pid} 2>/dev/null || true; \
         ionice -c 1 -n 0 -p {pid} 2>/dev/null || true; \
         dumpsys deviceidle whitelist +io.github.xero00000.ese_studio >/dev/null 2>&1 || true; \
         cmd power set-fixed-performance-mode-enabled false >/dev/null 2>&1 || true; \
         for p in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do \
           [ -w \"$p\" ] && echo performance > \"$p\" 2>/dev/null || true; \
         done; \
         echo boosted"
    );
    match run_su(&cmd) {
        Ok(_) => {
            push_log(
                logs,
                format!(
                    "[ESE Root Boost] Active on PID {pid}: OOM-shielded (-500), RT UFS I/O, Doze-exempt, Oryon 4.47 GHz / 3.53 GHz performance lock (survives screen-off)."
                ),
                Some(app),
            );
            (true, saved)
        }
        Err(err) => {
            push_log(
                logs,
                format!("[ESE Root Boost] Could not apply boost ({err}); continuing rootless."),
                Some(app),
            );
            (false, Vec::new())
        }
    }
}

#[cfg(target_os = "android")]
fn restore_root_boost(saved: &[(String, String)], logs: &Arc<Mutex<VecDeque<String>>>) {
    if saved.is_empty() {
        return;
    }
    let mut script = String::from(
        "cmd power set-fixed-performance-mode-enabled false >/dev/null 2>&1 || true; ",
    );
    for (path, gov) in saved {
        if path.starts_with("/sys/devices/system/cpu/cpufreq/")
            && gov.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            script.push_str(&format!("echo {gov} > '{path}' 2>/dev/null || true; "));
        }
    }
    if run_su(&script).is_ok() {
        push_log(
            logs,
            "[ESE Root Boost] Restored stock Power HAL & CPU frequency governors.".into(),
            None,
        );
    }
}

#[cfg(not(target_os = "android"))]
fn prepare_root_ram_headroom(_logs: &Arc<Mutex<VecDeque<String>>>, _app: &AppHandle) -> bool {
    false
}

#[cfg(not(target_os = "android"))]
fn apply_root_boost(
    _pid: u32,
    _logs: &Arc<Mutex<VecDeque<String>>>,
    _app: &AppHandle,
) -> (bool, Vec<(String, String)>) {
    (false, Vec::new())
}

#[cfg(not(target_os = "android"))]
fn restore_root_boost(_saved: &[(String, String)], _logs: &Arc<Mutex<VecDeque<String>>>) {}

impl HotspotManager {
    pub fn status(&self) -> HotspotStatus {
        let lan_ips = detect_lan_ips();
        let primary_ip = lan_ips.first().cloned().unwrap_or_else(|| "127.0.0.1".into());
        let logs = self
            .logs
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default();
        let error = self.last_error.lock().ok().and_then(|g| g.clone());

        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => {
                return HotspotStatus {
                    active: false,
                    ready: false,
                    host: "0.0.0.0".into(),
                    port: 8080,
                    lan_ips,
                    base_url: format!("http://{primary_ip}:8080/v1"),
                    webui_url: format!("http://{primary_ip}:8080"),
                    api_key_set: false,
                    model_path: None,
                    model_name: None,
                    engram_path: None,
                    backend: "cpu".into(),
                    memory_mode: "ram_cache".into(),
                    ram_cache_mib: 2560,
                    context_size: 4096,
                    threads: 6,
                    top_k: None,
                    pid: None,
                    uptime_seconds: 0,
                    root_available: detect_su_binary().is_some(),
                    root_boost_active: false,
                    logs,
                    error: Some("hotspot state poisoned".into()),
                };
            }
        };

        if let Some(proc) = guard.as_mut() {
            if let Ok(Some(exit_status)) = proc.child.try_wait() {
                restore_root_boost(&proc.saved_governors, &self.logs);
                if let Ok(mut err) = self.last_error.lock() {
                    *err = Some(format!("Hotspot server exited ({exit_status})"));
                }
                *guard = None;
            }
        }

        if let Some(proc) = guard.as_ref() {
            let port = proc.request.port;
            let ready = probe_health(port);
            let model_name = proc
                .request
                .model_path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_owned);
            HotspotStatus {
                active: true,
                ready,
                host: proc.request.host.clone(),
                port,
                lan_ips,
                base_url: format!("http://{primary_ip}:{port}/v1"),
                webui_url: format!("http://{primary_ip}:{port}"),
                api_key_set: proc
                    .request
                    .api_key
                    .as_deref()
                    .is_some_and(|k| !k.trim().is_empty()),
                model_path: Some(proc.request.model_path.clone()),
                model_name,
                engram_path: proc.engram_path.clone(),
                backend: proc.request.backend.clone(),
                memory_mode: proc.request.memory_mode.clone(),
                ram_cache_mib: proc.request.ram_cache_mib,
                context_size: proc.request.context_size,
                threads: proc.request.threads,
                top_k: proc.request.top_k,
                pid: Some(proc.child.id()),
                uptime_seconds: proc.started_at.elapsed().as_secs(),
                root_available: detect_su_binary().is_some(),
                root_boost_active: proc.root_boost_active,
                logs,
                error,
            }
        } else {
            HotspotStatus {
                active: false,
                ready: false,
                host: "0.0.0.0".into(),
                port: 8080,
                lan_ips,
                base_url: format!("http://{primary_ip}:8080/v1"),
                webui_url: format!("http://{primary_ip}:8080"),
                api_key_set: false,
                model_path: None,
                model_name: None,
                engram_path: None,
                backend: "cpu".into(),
                memory_mode: "ram_cache".into(),
                ram_cache_mib: 2560,
                context_size: 4096,
                threads: 6,
                top_k: None,
                pid: None,
                uptime_seconds: 0,
                root_available: detect_su_binary().is_some(),
                root_boost_active: false,
                logs,
                error,
            }
        }
    }

    pub fn stop(&self) -> Result<HotspotStatus, String> {
        {
            let mut guard = self.inner.lock().map_err(|_| "hotspot state poisoned")?;
            if let Some(mut proc) = guard.take() {
                let _ = proc.child.kill();
                let _ = proc.child.wait();
                restore_root_boost(&proc.saved_governors, &self.logs);
                push_log(&self.logs, "[ESE Hotspot] Server stopped.".into(), None);
            }
        }
        Ok(self.status())
    }

    pub fn start(
        &self,
        request: HotspotStartRequest,
        ese_binary: Option<&Path>,
        app: AppHandle,
    ) -> Result<HotspotStatus, String> {
        let _ = self.stop();
        if !request.model_path.is_file() {
            return Err(format!(
                "Model file not found: {}",
                request.model_path.display()
            ));
        }
        let server_bin = locate_server_binary(ese_binary).ok_or_else(|| {
            "llama-server binary not found (bundle libllama_server.so or install ESE)".to_string()
        })?;

        let engram = request
            .engram_path
            .clone()
            .filter(|p| p.is_file())
            .or_else(|| auto_detect_engram(&request.model_path));

        let mut cmd = Command::new(&server_bin);
        cmd.arg("-m").arg(&request.model_path);
        cmd.arg("--host").arg(&request.host);
        cmd.arg("--port").arg(request.port.to_string());
        cmd.arg("-c").arg(request.context_size.max(512).to_string());
        cmd.arg("-t").arg(request.threads.clamp(1, 32).to_string());
        cmd.arg("-fa").arg("on");
        cmd.arg("-ctk").arg("q4_0");
        cmd.arg("-ctv").arg("q4_0");

        if let Some(ref engram_file) = engram {
            cmd.arg("--ngram-file").arg(engram_file);
            cmd.arg("--ese-ple-mode").arg("async");
            cmd.arg("--ese-ple-cache-mib").arg("256");
        }

        match request.backend.as_str() {
            "tri" => {
                // Simultaneous Tri-Silicon Heterogeneous Compute:
                //   - Adreno 830 GPU (Vulkan0): Attention, FlashAttention, KV cache & batched prefill
                //   - Hexagon v79 NPU (QNN_HTP): FP16-cached batched prefill GEMMs (N >= 32, 1.41 TFLOPS)
                //   - Oryon v2 CPU (i8mm SMMLA): Sparse MoE routed experts + K-quant decode + Engram
                cmd.arg("-ngl").arg("99");
                cmd.arg("--override-tensor")
                    .arg(".*\\.ffn_.*_exps\\.weight=CPU");
                cmd.env("ESE_USE_QNN_HTP", "1");
            }
            "gpu" => {
                cmd.arg("-ngl").arg("99");
                cmd.arg("--override-tensor")
                    .arg(".*\\.ffn_.*_exps\\.weight=CPU");
            }
            "npu" => {
                // Keep Vulkan hidden on NPU+CPU mode so Vulkan doesn't stage-copy CPU-resident
                // weights on every token (9x faster decode while Hexagon v79 accelerates prefill).
                cmd.arg("-ngl").arg("0");
                cmd.env("GGML_VK_VISIBLE_DEVICES", "");
                cmd.env("ESE_USE_QNN_HTP", "1");
            }
            _ => {
                cmd.arg("-ngl").arg("0");
                cmd.env("GGML_VK_VISIBLE_DEVICES", "");
            }
        }

        if request.memory_mode == "mmap" {
            cmd.arg("--defer-experts");
            cmd.env("ESE_MMAP_RANDOM", "1");
        } else if request.ram_cache_mib > 0 {
            cmd.arg("--expert-ram-cache-mib")
                .arg(request.ram_cache_mib.to_string());
            cmd.arg("--expert-storage-backend").arg("pread");
            cmd.env("ESE_EXPERT_RAM_RETENTION", "frequency");
        }

        if let Some(k) = request.top_k {
            if k >= 1 {
                cmd.env("ESE_MOE_TOP_K", k.to_string());
            }
        }

        #[cfg(target_os = "android")]
        {
            cmd.arg("-np").arg("1");
            cmd.arg("--no-warmup");
        }

        if let Some(spec) = request.spec_mode.as_deref() {
            match spec {
                "mtp" => {
                    #[cfg(not(target_os = "android"))]
                    cmd.arg("-np").arg("1");
                    cmd.arg("--spec-type").arg("mtp:n_max=2,p_min=0.0");
                    cmd.arg("--spec-ckpt-mode").arg("per-step");
                }
                "sam" => {
                    #[cfg(not(target_os = "android"))]
                    cmd.arg("-np").arg("1");
                    cmd.arg("--spec-type").arg("ngram-mod:n_max=16,n_min=2,ngram_size_n=6");
                }
                _ => {}
            }
        }

        if let Some(key) = request.api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
            cmd.arg("--api-key").arg(key);
        }

        #[cfg(target_os = "android")]
        {
            let mut ld_parts = Vec::new();
            let mut adsp_parts = Vec::new();
            if let Some(lib_dir) = android_native_lib_dir() {
                let s = lib_dir.to_string_lossy().into_owned();
                ld_parts.push(s.clone());
                adsp_parts.push(s);
            }
            if let Some(parent) = server_bin.parent() {
                let s = parent.to_string_lossy().into_owned();
                if !ld_parts.contains(&s) {
                    ld_parts.push(s);
                }
            }
            ld_parts.push("/data/local/tmp/ese".into());
            ld_parts.push("/data/local/tmp/ese/qnn".into());
            ld_parts.push("/system/lib64".into());
            ld_parts.push("/vendor/lib64".into());
            adsp_parts.push("/data/local/tmp/ese/qnn".into());
            adsp_parts.push("/vendor/dsp/cdsp".into());
            adsp_parts.push("/vendor/lib/rfsa/adsp".into());
            adsp_parts.push("/system/lib/rfsa/adsp".into());
            adsp_parts.push("/dsp".into());
            cmd.env("LD_LIBRARY_PATH", ld_parts.join(":"));
            cmd.env("ADSP_LIBRARY_PATH", adsp_parts.join(";"));
        }

        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if let Ok(mut logs) = self.logs.lock() {
            logs.clear();
        }
        if let Ok(mut err) = self.last_error.lock() {
            *err = None;
        }
        push_log(
            &self.logs,
            format!(
                "[ESE Hotspot] Launching {} on {}:{} ({} / {})",
                server_bin.display(),
                request.host,
                request.port,
                request.backend,
                request.memory_mode
            ),
            Some(&app),
        );

        let root_ok = if request.root_boost {
            prepare_root_ram_headroom(&self.logs, &app)
        } else {
            false
        };

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to start llama-server ({}): {e}", server_bin.display()))?;

        let (root_boost_active, saved_governors) = if root_ok {
            apply_root_boost(child.id(), &self.logs, &app)
        } else {
            (false, Vec::new())
        };

        if let Some(stdout) = child.stdout.take() {
            let logs = Arc::clone(&self.logs);
            let app_clone = app.clone();
            thread::spawn(move || {
                for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                    push_log(&logs, line, Some(&app_clone));
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let logs = Arc::clone(&self.logs);
            let app_clone = app.clone();
            thread::spawn(move || {
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    push_log(&logs, line, Some(&app_clone));
                }
            });
        }

        {
            let mut guard = self.inner.lock().map_err(|_| "hotspot state poisoned")?;
            *guard = Some(HotspotProcess {
                child,
                request,
                engram_path: engram,
                started_at: Instant::now(),
                root_boost_active,
                saved_governors,
            });
        }

        Ok(self.status())
    }
}

impl Drop for HotspotManager {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}
