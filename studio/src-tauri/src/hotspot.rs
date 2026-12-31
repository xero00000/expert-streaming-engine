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
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Emitter, Manager};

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
    #[serde(default = "default_kv_cache_type")]
    pub kv_cache_type: String,
    #[serde(default = "default_true")]
    pub flash_kv_prefix: bool,
    #[serde(default)]
    pub smart_expert_reduction: bool,
    #[serde(default)]
    pub spec_mode: Option<String>,
    #[serde(default)]
    pub root_boost: bool,
    #[serde(default)]
    pub trim_background_apps: bool,
    #[serde(default = "default_remote_agent_enabled")]
    pub remote_agent_enabled: bool,
    #[serde(default = "default_remote_control_port")]
    pub remote_control_port: u16,
}

fn default_remote_agent_enabled() -> bool {
    !cfg!(target_os = "android")
}

fn default_remote_control_port() -> u16 {
    crate::lan_remote::DEFAULT_LAN_REMOTE_PORT
}

fn default_port() -> u16 {
    8080
}
fn default_host() -> String {
    "0.0.0.0".into()
}
fn default_backend() -> String {
    #[cfg(target_os = "android")]
    {
        "tri".into()
    }
    #[cfg(not(target_os = "android"))]
    {
        "auto".into()
    }
}
fn default_memory_mode() -> String {
    "mmap".into()
}
fn default_ram_cache_mib() -> u32 {
    2560
}
fn default_context_size() -> u32 {
    8192
}
fn default_kv_cache_type() -> String {
    #[cfg(target_os = "android")]
    {
        "turbo3_tcq".into()
    }
    #[cfg(not(target_os = "android"))]
    {
        "turbo4_0".into()
    }
}
fn default_true() -> bool {
    true
}
fn default_threads() -> u32 {
    #[cfg(target_os = "android")]
    {
        8
    }
    #[cfg(not(target_os = "android"))]
    {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(8);
        (logical / 2).clamp(1, 16)
    }
}
fn log_tag() -> &'static str {
    #[cfg(target_os = "android")]
    {
        "[ESE Hotspot]"
    }
    #[cfg(not(target_os = "android"))]
    {
        "[ESE LAN Server]"
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HotspotModelProfile {
    pub model_path: String,
    #[serde(default)]
    pub label: String,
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
    #[serde(default = "default_kv_cache_type")]
    pub kv_cache_type: String,
    #[serde(default = "default_true")]
    pub flash_kv_prefix: bool,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub smart_expert_reduction: bool,
    #[serde(default)]
    pub spec_mode: String,
    #[serde(default)]
    pub root_boost: bool,
    #[serde(default)]
    pub trim_background_apps: bool,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default)]
    pub updated_at: u64,
}

fn hotspot_profiles_path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("failed to resolve app data dir: {e}"))?;
    fs::create_dir_all(&dir).map_err(|e| format!("failed to create app data dir: {e}"))?;
    Ok(dir.join("hotspot_profiles.json"))
}

pub fn load_hotspot_profiles_from_path(path: &Path) -> Vec<HotspotModelProfile> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<HotspotModelProfile>>(&raw).unwrap_or_default()
}

pub fn write_hotspot_profiles_to_path(
    path: &Path,
    profiles: &[HotspotModelProfile],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create profile dir: {e}"))?;
    }
    let tmp = path.with_extension("json.tmp");
    let json = serde_json::to_string_pretty(profiles)
        .map_err(|e| format!("failed to serialize hotspot profiles: {e}"))?;
    fs::write(&tmp, json).map_err(|e| format!("failed to write temp profiles: {e}"))?;
    fs::rename(&tmp, path).map_err(|e| format!("failed to commit hotspot profiles: {e}"))?;
    Ok(())
}

pub fn list_hotspot_profiles_for_app(app: &AppHandle) -> Result<Vec<HotspotModelProfile>, String> {
    let path = hotspot_profiles_path(app)?;
    Ok(load_hotspot_profiles_from_path(&path))
}

pub fn save_hotspot_profile_for_app(
    app: &AppHandle,
    mut profile: HotspotModelProfile,
) -> Result<Vec<HotspotModelProfile>, String> {
    let path = hotspot_profiles_path(app)?;
    let mut profiles = load_hotspot_profiles_from_path(&path);
    if profile.label.trim().is_empty() {
        profile.label = Path::new(&profile.model_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Saved Model")
            .to_owned();
    }
    profile.updated_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Some(existing) = profiles
        .iter_mut()
        .find(|p| p.model_path == profile.model_path)
    {
        *existing = profile;
    } else {
        profiles.push(profile);
    }
    profiles.sort_by_key(|b| std::cmp::Reverse(b.updated_at));
    write_hotspot_profiles_to_path(&path, &profiles)?;
    Ok(profiles)
}

pub fn delete_hotspot_profile_for_app(
    app: &AppHandle,
    model_path: &str,
) -> Result<Vec<HotspotModelProfile>, String> {
    let path = hotspot_profiles_path(app)?;
    let mut profiles = load_hotspot_profiles_from_path(&path);
    profiles.retain(|p| p.model_path != model_path);
    write_hotspot_profiles_to_path(&path, &profiles)?;
    Ok(profiles)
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
    pub hermes_mobile_installed: bool,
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

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn parse_nvidia_smi_cuda_compat(stdout: &str, min_driver_major: u32, min_cc: (u32, u32)) -> bool {
    for line in stdout.lines() {
        let mut parts = line.split(',').map(str::trim);
        let Some(cc_raw) = parts.next() else {
            continue;
        };
        let Some(drv_raw) = parts.next() else {
            continue;
        };
        let Some((maj_s, min_s)) = cc_raw.split_once('.') else {
            continue;
        };
        let (Ok(cc_major), Ok(cc_minor)) = (maj_s.parse::<u32>(), min_s.parse::<u32>()) else {
            continue;
        };
        let drv_major = drv_raw
            .split('.')
            .next()
            .and_then(|part| part.parse::<u32>().ok())
            .unwrap_or(0);
        if drv_major >= min_driver_major && (cc_major, cc_minor) >= min_cc {
            return true;
        }
    }
    false
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn parse_nvidia_smi_driver_major_at_least(stdout: &str, min_driver_major: u32) -> bool {
    for line in stdout.lines() {
        let drv_major = line
            .trim()
            .split('.')
            .next()
            .and_then(|part| part.parse::<u32>().ok())
            .unwrap_or(0);
        if drv_major >= min_driver_major {
            return true;
        }
    }
    false
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn classify_nvidia_smi_cuda_compat(
    primary: Option<(bool, &str, &str)>,
    driver_fallback: Option<(bool, &str)>,
    has_nvcuda: bool,
) -> bool {
    if let Some((ok, stdout, stderr)) = primary {
        if ok {
            // CUDA 12.x requires R525+ driver and CI builds target sm_75+ (Turing+).
            return parse_nvidia_smi_cuda_compat(stdout, 525, (7, 5));
        }
        if let Some((drv_ok, drv_stdout)) = driver_fallback {
            if drv_ok && !parse_nvidia_smi_driver_major_at_least(drv_stdout, 525) {
                return false;
            }
        }
        let combined = format!("{stdout}\n{stderr}").to_ascii_lowercase();
        if combined.contains("not a valid field") {
            // `compute_cap` has been supported since R495+; older drivers cannot run CUDA 12.x.
            return false;
        }
    }
    has_nvcuda
}

fn detect_nvidia_gpu() -> bool {
    #[cfg(target_os = "windows")]
    {
        let sys_root = std::env::var_os("SystemRoot")
            .or_else(|| std::env::var_os("WINDIR"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        let has_nvcuda = sys_root.join("System32").join("nvcuda.dll").is_file();

        let smi = crate::resolve_nvidia_smi();
        if smi.is_file() {
            let mut cmd = Command::new(&smi);
            crate::sanitize_process_command(&mut cmd);
            cmd.args([
                "--query-gpu=compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ]);
            if let Ok(out) = cmd.output() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                let fallback = if !out.status.success() {
                    let mut drv_cmd = Command::new(&smi);
                    crate::sanitize_process_command(&mut drv_cmd);
                    drv_cmd.args([
                        "--query-gpu=driver_version",
                        "--format=csv,noheader,nounits",
                    ]);
                    drv_cmd.output().ok().map(|o| {
                        (
                            o.status.success(),
                            String::from_utf8_lossy(&o.stdout).into_owned(),
                        )
                    })
                } else {
                    None
                };
                return classify_nvidia_smi_cuda_compat(
                    Some((out.status.success(), &stdout, &stderr)),
                    fallback.as_ref().map(|(ok, s)| (*ok, s.as_str())),
                    has_nvcuda,
                );
            }
        }
        has_nvcuda
    }
    #[cfg(target_os = "linux")]
    {
        Path::new("/dev/nvidia0").exists() || Path::new("/dev/nvidiactl").exists()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        false
    }
}

fn detect_vulkan_gpu() -> bool {
    if let Ok(vis) = std::env::var("GGML_VK_VISIBLE_DEVICES") {
        if vis.trim().is_empty() {
            return false;
        }
    }
    #[cfg(target_os = "windows")]
    {
        let sys_root = std::env::var_os("SystemRoot")
            .or_else(|| std::env::var_os("WINDIR"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        sys_root.join("System32").join("vulkan-1.dll").is_file()
    }
    #[cfg(target_os = "linux")]
    {
        let has_loader = [
            "/usr/lib64/libvulkan.so.1",
            "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
            "/usr/lib/libvulkan.so.1",
            "/lib/x86_64-linux-gnu/libvulkan.so.1",
        ]
        .iter()
        .any(|p| Path::new(p).is_file());
        let has_drm_render =
            Path::new("/dev/dri/renderD128").exists() || Path::new("/dev/nvidia0").exists();
        has_loader && has_drm_render
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        false
    }
}

#[allow(dead_code)]
pub fn locate_server_binary(ese_binary: Option<&Path>) -> Option<PathBuf> {
    locate_server_binary_for_backend(ese_binary, "auto")
}

pub fn locate_server_binary_for_backend(
    ese_binary: Option<&Path>,
    backend: &str,
) -> Option<PathBuf> {
    locate_server_binary_with_gpu_hints(
        ese_binary,
        backend,
        detect_nvidia_gpu(),
        detect_vulkan_gpu(),
    )
}

#[allow(dead_code)]
pub(crate) fn locate_server_binary_with_gpu_hint(
    ese_binary: Option<&Path>,
    backend: &str,
    has_nvidia_gpu: bool,
) -> Option<PathBuf> {
    locate_server_binary_with_gpu_hints(ese_binary, backend, has_nvidia_gpu, false)
}

pub(crate) fn locate_server_binary_with_gpu_hints(
    ese_binary: Option<&Path>,
    backend: &str,
    has_nvidia_gpu: bool,
    has_vulkan_gpu: bool,
) -> Option<PathBuf> {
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
        let prefer_exe = cfg!(target_os = "windows")
            || ese
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"));
        let server_names: &[&str] = if prefer_exe {
            &["llama-server.exe", "llama-server"]
        } else {
            &["llama-server"]
        };

        if let Some(parent) = ese.parent() {
            let cpu_dir = parent.join("build").join("cpu").join("bin");
            let vulkan_dir = parent.join("build").join("vulkan").join("bin");
            let primary_dir = parent.join("build").join("bin");
            let release_dir = primary_dir.join("Release");
            let flat_bin_dir = parent.join("bin");

            let ordered_dirs: [&Path; 6] = if backend == "cpu" {
                [
                    cpu_dir.as_path(),
                    primary_dir.as_path(),
                    release_dir.as_path(),
                    vulkan_dir.as_path(),
                    flat_bin_dir.as_path(),
                    parent,
                ]
            } else if backend == "vulkan" || (backend == "dual_gpu" && !has_nvidia_gpu) {
                [
                    vulkan_dir.as_path(),
                    primary_dir.as_path(),
                    release_dir.as_path(),
                    cpu_dir.as_path(),
                    flat_bin_dir.as_path(),
                    parent,
                ]
            } else if !has_nvidia_gpu {
                if has_vulkan_gpu {
                    [
                        vulkan_dir.as_path(),
                        cpu_dir.as_path(),
                        primary_dir.as_path(),
                        release_dir.as_path(),
                        flat_bin_dir.as_path(),
                        parent,
                    ]
                } else {
                    [
                        cpu_dir.as_path(),
                        vulkan_dir.as_path(),
                        primary_dir.as_path(),
                        release_dir.as_path(),
                        flat_bin_dir.as_path(),
                        parent,
                    ]
                }
            } else {
                [
                    primary_dir.as_path(),
                    release_dir.as_path(),
                    vulkan_dir.as_path(),
                    cpu_dir.as_path(),
                    flat_bin_dir.as_path(),
                    parent,
                ]
            };

            for dir in ordered_dirs {
                for name in server_names {
                    candidates.push(dir.join(name));
                }
            }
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
    candidates
        .into_iter()
        .find(|p| p.is_file())
        .map(crate::clean_windows_path)
}

pub fn detect_lan_ips() -> Vec<String> {
    let mut ips = Vec::new();
    for probe in [
        "192.168.1.1:80",
        "10.0.0.1:80",
        "172.16.0.1:80",
        "8.8.8.8:80",
    ] {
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
                    if !v4.is_loopback()
                        && !v4.is_unspecified()
                        && !v4.is_broadcast()
                        && !v4.is_multicast()
                    {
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
pub fn detect_hermes_mobile() -> bool {
    // Check via pm path (works 100% rootless inside Android sandbox) or /data/app scan.
    if let Ok(out) = Command::new("/system/bin/pm")
        .args(["path", "ai.nousresearch.hermes.mobile"])
        .output()
    {
        if out.status.success() && !out.stdout.is_empty() {
            return true;
        }
    }
    if let Ok(entries) = fs::read_dir("/data/app") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.contains("ai.nousresearch.hermes.mobile") {
                return true;
            }
            if let Ok(sub) = fs::read_dir(entry.path()) {
                for s in sub.flatten() {
                    if s.file_name()
                        .to_string_lossy()
                        .contains("ai.nousresearch.hermes.mobile")
                    {
                        return true;
                    }
                }
            }
        }
    }
    if let Ok(out) = run_su("pm path ai.nousresearch.hermes.mobile 2>/dev/null") {
        if !out.trim().is_empty() {
            return true;
        }
    }
    false
}

#[cfg(target_os = "android")]
fn fuse_to_direct_f2fs(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix("/storage/emulated/0/") {
        return PathBuf::from(format!("/data/media/0/{rest}"));
    }
    if let Some(rest) = s.strip_prefix("/sdcard/") {
        return PathBuf::from(format!("/data/media/0/{rest}"));
    }
    path.to_path_buf()
}

#[cfg(target_os = "android")]
fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

#[cfg(not(target_os = "android"))]
pub fn detect_hermes_mobile() -> bool {
    false
}

#[cfg(target_os = "android")]
pub fn launch_hermes_mobile_app() -> Result<String, String> {
    // Try standard Android Activity Manager intent first (works rootless on many builds),
    // then fall back to monkey launcher and su if available.
    if let Ok(out) = Command::new("/system/bin/am")
        .args(["start", "-n", "ai.nousresearch.hermes.mobile/.MainActivity"])
        .output()
    {
        if out.status.success() {
            return Ok("Launched Hermes Mobile".into());
        }
    }
    if let Ok(out) = Command::new("/system/bin/monkey")
        .args([
            "-p",
            "ai.nousresearch.hermes.mobile",
            "-c",
            "android.intent.category.LAUNCHER",
            "1",
        ])
        .output()
    {
        if out.status.success() {
            return Ok("Launched Hermes Mobile".into());
        }
    }
    if run_su("am start -n ai.nousresearch.hermes.mobile/.MainActivity >/dev/null 2>&1 || monkey -p ai.nousresearch.hermes.mobile -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1").is_ok() {
        return Ok("Launched Hermes Mobile".into());
    }
    Err("Could not launch Hermes Mobile automatically — open Hermes Mobile from your app drawer and paste the Base URL.".into())
}

#[cfg(not(target_os = "android"))]
pub fn launch_hermes_mobile_app() -> Result<String, String> {
    Err("Hermes Mobile quick-launch is available on Android devices.".into())
}

#[cfg(target_os = "android")]
fn prepare_root_ram_headroom(
    trim_background_apps: bool,
    logs: &Arc<Mutex<VecDeque<String>>>,
    app: &AppHandle,
) -> bool {
    let script = if trim_background_apps {
        "am kill-all >/dev/null 2>&1 || true; sync; echo 1 > /proc/sys/vm/drop_caches 2>/dev/null; echo ok"
    } else {
        "sync; echo 1 > /proc/sys/vm/drop_caches 2>/dev/null; echo ok"
    };
    match run_su(script) {
        Ok(_) => {
            push_log(
                logs,
                if trim_background_apps {
                    "[ESE Root Boost] Trimmed cached background apps (am kill-all) & cleared stale pagecache for maximum LPDDR5X headroom.".into()
                } else {
                    "[ESE Root Boost] Cleared stale clean pagecache for maximum LPDDR5X headroom."
                        .into()
                },
                Some(app),
            );
            true
        }
        Err(err) => {
            push_log(
                logs,
                format!(
                    "[ESE Root Boost] Root unavailable or denied ({err}); continuing rootless."
                ),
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
        "for p in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor /sys/devices/system/cpu/cpufreq/policy*/scaling_max_freq; do \
           [ -r \"$p\" ] && echo \"$p=$(cat \"$p\")\"; \
         done",
    );
    let Ok(output) = probe else {
        return (false, saved);
    };
    for line in output.lines() {
        if let Some((path, val)) = line.split_once('=') {
            let val = val.trim();
            if !val.is_empty() {
                saved.push((path.trim().to_owned(), val.to_owned()));
            }
        }
    }
    let cmd = format!(
        "echo -500 > /proc/{pid}/oom_score_adj 2>/dev/null || true; \
         renice -n -10 -p {pid} 2>/dev/null || true; \
         ionice -c 1 -n 0 -p {pid} 2>/dev/null || true; \
         dumpsys deviceidle whitelist +io.github.xero00000.ese_studio >/dev/null 2>&1 || true; \
         cmd power set-fixed-performance-mode-enabled false >/dev/null 2>&1 || true; \
         for d in /sys/devices/system/cpu/cpufreq/policy*; do \
           [ -r \"$d/cpuinfo_max_freq\" ] && [ -w \"$d/scaling_max_freq\" ] && cat \"$d/cpuinfo_max_freq\" > \"$d/scaling_max_freq\" 2>/dev/null || true; \
         done; \
         echo boosted"
    );
    match run_su(&cmd) {
        Ok(_) => {
            push_log(
                logs,
                format!(
                    "[ESE Root Boost] Active on PID {pid}: OOM-shielded (-500), RT UFS I/O, Doze-exempt, thermal-smart WALT with unlocked 4.47 GHz / 3.53 GHz ceilings."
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
fn prepare_root_ram_headroom(
    _trim_background_apps: bool,
    _logs: &Arc<Mutex<VecDeque<String>>>,
    _app: &AppHandle,
) -> bool {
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
        let primary_ip = lan_ips
            .first()
            .cloned()
            .unwrap_or_else(|| "127.0.0.1".into());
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
                    backend: default_backend(),
                    memory_mode: "mmap".into(),
                    ram_cache_mib: 2560,
                    context_size: 4096,
                    threads: default_threads(),
                    top_k: None,
                    pid: None,
                    uptime_seconds: 0,
                    root_available: detect_su_binary().is_some(),
                    root_boost_active: false,
                    hermes_mobile_installed: detect_hermes_mobile(),
                    logs,
                    error: Some("hotspot state poisoned".into()),
                };
            }
        };

        if let Some(proc) = guard.as_mut() {
            if let Ok(Some(exit_status)) = proc.child.try_wait() {
                restore_root_boost(&proc.saved_governors, &self.logs);
                if let Ok(mut err) = self.last_error.lock() {
                    #[cfg(target_os = "android")]
                    let msg = format!("Hotspot server exited ({exit_status})");
                    #[cfg(not(target_os = "android"))]
                    let msg = format!("LAN server exited ({exit_status})");
                    *err = Some(msg);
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
                hermes_mobile_installed: detect_hermes_mobile(),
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
                backend: default_backend(),
                memory_mode: "mmap".into(),
                ram_cache_mib: 2560,
                context_size: 4096,
                threads: default_threads(),
                top_k: None,
                pid: None,
                uptime_seconds: 0,
                root_available: detect_su_binary().is_some(),
                root_boost_active: false,
                hermes_mobile_installed: detect_hermes_mobile(),
                logs,
                error,
            }
        }
    }

    pub fn stop(&self) -> Result<HotspotStatus, String> {
        {
            let mut guard = self.inner.lock().map_err(|_| "hotspot state poisoned")?;
            if let Some(mut proc) = guard.take() {
                let pid = proc.child.id();
                crate::kill_process_tree(pid);
                if proc.child.kill().is_err() {
                    #[cfg(target_os = "android")]
                    {
                        let _ = run_su(&format!(
                            "kill -TERM {pid} 2>/dev/null || kill -KILL {pid} 2>/dev/null || true"
                        ));
                    }
                    #[cfg(not(target_os = "android"))]
                    {
                        let _ = pid;
                    }
                }
                let _ = proc.child.wait();
                restore_root_boost(&proc.saved_governors, &self.logs);
                push_log(&self.logs, format!("{} Server stopped.", log_tag()), None);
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
        let server_bin = locate_server_binary_for_backend(ese_binary, &request.backend)
            .ok_or_else(|| {
                "llama-server binary not found (bundle libllama_server.so or install ESE)"
                    .to_string()
            })?;

        let engram = request
            .engram_path
            .clone()
            .filter(|p| p.is_file())
            .or_else(|| auto_detect_engram(&request.model_path));

        if let Ok(mut logs) = self.logs.lock() {
            logs.clear();
        }
        if let Ok(mut err) = self.last_error.lock() {
            *err = None;
        }
        push_log(
            &self.logs,
            format!(
                "{} Launching {} on {}:{} ({} / {})",
                log_tag(),
                server_bin.display(),
                request.host,
                request.port,
                request.backend,
                request.memory_mode
            ),
            Some(&app),
        );

        let root_ok = if request.root_boost {
            prepare_root_ram_headroom(request.trim_background_apps, &self.logs, &app)
        } else {
            false
        };

        #[cfg(target_os = "android")]
        let (launch_model_path, launch_engram_path, use_direct_f2fs) = if root_ok {
            let m = fuse_to_direct_f2fs(&request.model_path);
            let e = engram.as_ref().map(|p| fuse_to_direct_f2fs(p));
            let changed = m != request.model_path || e.as_deref() != engram.as_deref();
            if changed {
                push_log(
                    &self.logs,
                    format!(
                        "[ESE Root Boost] Bypassing Android /dev/fuse -> direct kernel F2FS ({})",
                        m.display()
                    ),
                    Some(&app),
                );
            }
            (m, e, true)
        } else {
            (request.model_path.clone(), engram.clone(), false)
        };

        #[cfg(not(target_os = "android"))]
        let (launch_model_path, launch_engram_path) = (request.model_path.clone(), engram.clone());

        let flash_kv_dir = if request.flash_kv_prefix {
            app.path().app_data_dir().ok().and_then(|data_dir| {
                let fkv_dir = crate::clean_windows_path(data_dir.join("flashkv"));
                fs::create_dir_all(&fkv_dir).ok().map(|()| fkv_dir)
            })
        } else {
            None
        };

        let has_mtp = if request.spec_mode.as_deref() == Some("mtp") {
            let found = crate::gguf::inspect(&request.model_path)
                .map(|m| m.has_mtp)
                .unwrap_or(false);
            if !found {
                push_log(
                    &self.logs,
                    format!(
                        "{} Skipping MTP speculative decoding — selected GGUF has no embedded MTP head.",
                        log_tag()
                    ),
                    Some(&app),
                );
            }
            found
        } else {
            false
        };

        #[cfg_attr(not(target_os = "android"), allow(unused_mut))]
        let (args, mut envs) = build_server_launch_args_and_env(
            &request,
            &launch_model_path,
            launch_engram_path.as_deref(),
            flash_kv_dir.as_deref(),
            has_mtp,
        );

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
            adsp_parts.push("/data/local/tmp/ese/qnn".into());
            adsp_parts.push("/vendor/dsp/cdsp".into());
            adsp_parts.push("/vendor/lib/rfsa/adsp".into());
            adsp_parts.push("/system/lib/rfsa/adsp".into());
            adsp_parts.push("/dsp".into());
            envs.push(("LD_LIBRARY_PATH".into(), ld_parts.join(":")));
            envs.push(("ADSP_LIBRARY_PATH".into(), adsp_parts.join(";")));
        }

        #[cfg(target_os = "android")]
        let mut cmd = if use_direct_f2fs {
            if let Some(su) = detect_su_binary() {
                let mut script_parts = Vec::new();
                for (k, v) in &envs {
                    script_parts.push(format!("{k}={}", shell_quote(v)));
                }
                script_parts.push("exec".into());
                script_parts.push(shell_quote(&server_bin.to_string_lossy()));
                for a in &args {
                    script_parts.push(shell_quote(a));
                }
                let mut c = Command::new(su);
                c.arg("-c").arg(script_parts.join(" "));
                c
            } else {
                let mut c = Command::new(&server_bin);
                c.args(&args);
                for (k, v) in &envs {
                    c.env(k, v);
                }
                c
            }
        } else {
            let mut c = Command::new(&server_bin);
            c.args(&args);
            for (k, v) in &envs {
                c.env(k, v);
            }
            c
        };

        #[cfg(not(target_os = "android"))]
        let mut cmd = {
            let mut c = Command::new(&server_bin);
            crate::sanitize_process_command(&mut c);
            c.args(&args);
            for (k, v) in &envs {
                c.env(k, v);
            }
            c
        };

        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "Failed to start llama-server ({}): {e}",
                server_bin.display()
            )
        })?;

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

fn resolve_kv_cache_type(requested: &str) -> &'static str {
    match requested {
        "turbo3_tcq" => "turbo3_tcq",
        "turbo4_0" => "turbo4_0",
        "bc5_tmu" => "bc5_tmu",
        "bc6h" => "bc6h",
        "q4_0" => "q4_0",
        "q8_0" => "q8_0",
        "f16" => "f16",
        _ => {
            #[cfg(target_os = "android")]
            {
                "turbo3_tcq"
            }
            #[cfg(not(target_os = "android"))]
            {
                "turbo4_0"
            }
        }
    }
}

pub(crate) fn build_server_launch_args_and_env(
    request: &HotspotStartRequest,
    launch_model_path: &Path,
    launch_engram_path: Option<&Path>,
    flash_kv_dir: Option<&Path>,
    has_mtp: bool,
) -> (Vec<String>, Vec<(String, String)>) {
    let mut args: Vec<String> = Vec::new();
    let mut envs: Vec<(String, String)> = Vec::new();
    args.push("-m".into());
    args.push(launch_model_path.to_string_lossy().into_owned());
    args.push("--host".into());
    args.push(request.host.clone());
    args.push("--port".into());
    args.push(request.port.to_string());
    args.push("-c".into());
    args.push(request.context_size.max(512).to_string());
    args.push("-t".into());
    args.push(request.threads.clamp(1, 32).to_string());
    args.push("--jinja".into());

    let kv_type = resolve_kv_cache_type(request.kv_cache_type.as_str());
    args.push("-fa".into());
    args.push("on".into());
    args.push("-ctk".into());
    args.push(kv_type.into());
    args.push("-ctv".into());
    args.push(kv_type.into());

    if let Some(fkv_dir) = flash_kv_dir {
        args.push("--flash-kv-dir".into());
        args.push(fkv_dir.to_string_lossy().into_owned());
        args.push("--flash-kv-ram-mib".into());
        args.push("128".into());
        args.push("--flash-kv-disk-mib".into());
        args.push("1024".into());
        args.push("--flash-kv-no-direct".into());
    }

    if request.smart_expert_reduction {
        args.push("-ser".into());
        args.push("4,0.15".into());
    }

    if let Some(engram_file) = launch_engram_path {
        args.push("--ngram-file".into());
        args.push(engram_file.to_string_lossy().into_owned());
        args.push("--defer-ple".into());
        args.push("--ese-ple-mode".into());
        args.push("async".into());
        args.push("--ese-ple-cache-mib".into());
        args.push("256".into());
    }

    #[cfg(target_os = "android")]
    {
        match request.backend.as_str() {
            "tri" => {
                // Zero-Split Tri-Silicon Heterogeneous Compute (verified graph splits = 1):
                //   - Adreno 830 GPU (Vulkan0): 350 MB output.weight LM head (+52% PP, +20% TG, zero ping-pong)
                //   - Hexagon v79 NPU (QNN_HTP): FP16-cached batched prefill GEMMs (N >= 32, 1.41 TFLOPS)
                //   - Oryon v2 CPU (i8mm SMMLA): Sparse MoE routed experts + 8-expert work-stealing + Engram
                args.push("-ngl".into());
                args.push("0".into());
                args.push("--override-tensor".into());
                args.push("output\\.weight=Vulkan0".into());
                envs.push(("ESE_USE_QNN_HTP".into(), "1".into()));
                envs.push(("ESE_QNN_MIN_N".into(), "32".into()));
            }
            "gpu" => {
                // Zero-split Adreno 830 LM-head offload + Oryon v2 MoE CPU (avoids 830-split Vulkan ping-pong)
                args.push("-ngl".into());
                args.push("0".into());
                args.push("--override-tensor".into());
                args.push("output\\.weight=Vulkan0".into());
            }
            "npu" => {
                // Keep Vulkan hidden on NPU+CPU mode so Vulkan doesn't stage-copy CPU-resident
                // weights on every token (9x faster decode while Hexagon v79 accelerates prefill).
                args.push("-ngl".into());
                args.push("0".into());
                envs.push(("GGML_VK_VISIBLE_DEVICES".into(), String::new()));
                envs.push(("ESE_USE_QNN_HTP".into(), "1".into()));
            }
            _ => {
                args.push("-ngl".into());
                args.push("0".into());
                envs.push(("GGML_VK_VISIBLE_DEVICES".into(), String::new()));
            }
        }
    }

    #[cfg(not(target_os = "android"))]
    {
        match request.backend.as_str() {
            "cpu" => {
                args.push("-ngl".into());
                args.push("0".into());
                envs.push(("GGML_VK_VISIBLE_DEVICES".into(), String::new()));
                envs.push(("CUDA_VISIBLE_DEVICES".into(), String::new()));
            }
            "vulkan" => {
                args.push("-ngl".into());
                args.push("99".into());
                envs.push(("CUDA_VISIBLE_DEVICES".into(), String::new()));
            }
            "dual_gpu" => {
                args.push("-ngl".into());
                args.push("99".into());
                args.push("--split-mode".into());
                args.push("layer".into());
                envs.push(("ESE_DUAL_GPU".into(), "1".into()));
            }
            // "auto", "gpu", or legacy saved Android profiles ("tri", "npu") on desktop:
            // offload layers to CUDA / Vulkan GPU when available; CPU-only builds safely ignore -ngl.
            _ => {
                args.push("-ngl".into());
                args.push("99".into());
            }
        }
    }

    if request.memory_mode == "mmap" {
        args.push("--defer-experts".into());
        envs.push(("ESE_MMAP_RANDOM".into(), "1".into()));
    } else if request.ram_cache_mib > 0 {
        args.push("--expert-ram-cache-mib".into());
        args.push(request.ram_cache_mib.to_string());
        args.push("--expert-storage-backend".into());
        args.push("pread".into());
        envs.push(("ESE_EXPERT_RAM_RETENTION".into(), "frequency".into()));
    }

    if let Some(k) = request.top_k {
        if k >= 1 {
            envs.push(("ESE_MOE_TOP_K".into(), k.to_string()));
        }
    }

    #[cfg(target_os = "android")]
    {
        args.push("-np".into());
        args.push("1".into());
        args.push("-b".into());
        args.push("256".into());
        args.push("-ub".into());
        args.push("128".into());
        args.push("--no-warmup".into());
    }

    if let Some(spec) = request.spec_mode.as_deref() {
        match spec {
            "mtp" if has_mtp => {
                #[cfg(not(target_os = "android"))]
                {
                    args.push("-np".into());
                    args.push("1".into());
                }
                args.push("--spec-type".into());
                args.push("mtp:n_max=2,p_min=0.0".into());
                args.push("--spec-ckpt-mode".into());
                args.push("per-step".into());
            }
            "sam" => {
                #[cfg(not(target_os = "android"))]
                {
                    args.push("-np".into());
                    args.push("1".into());
                }
                args.push("--spec-type".into());
                args.push("ngram-mod:n_max=16,n_min=2,ngram_size_n=6".into());
            }
            _ => {}
        }
    }

    if let Some(key) = request
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty())
    {
        args.push("--api-key".into());
        args.push(key.to_string());
    }

    (args, envs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotspot_profiles_round_trip_and_replace_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "ese-hotspot-profiles-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let file = dir.join("hotspot_profiles.json");
        let p1 = HotspotModelProfile {
            model_path: "/models/gemma4-26b.gguf".into(),
            label: "Gemma-4 26B".into(),
            backend: "tri".into(),
            memory_mode: "mmap".into(),
            ram_cache_mib: 2560,
            context_size: 8192,
            threads: 8,
            kv_cache_type: "turbo3_tcq".into(),
            flash_kv_prefix: true,
            top_k: Some(6),
            smart_expert_reduction: true,
            spec_mode: "off".into(),
            root_boost: true,
            trim_background_apps: false,
            port: 8080,
            updated_at: 100,
        };
        write_hotspot_profiles_to_path(&file, std::slice::from_ref(&p1)).unwrap();
        let loaded = load_hotspot_profiles_from_path(&file);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].model_path, p1.model_path);
        assert_eq!(loaded[0].kv_cache_type, "turbo3_tcq");
        assert!(loaded[0].smart_expert_reduction);
        let _ = fs::remove_dir_all(&dir);
    }

    fn sample_desktop_request(backend: &str, kv_cache_type: &str) -> HotspotStartRequest {
        HotspotStartRequest {
            model_path: PathBuf::from("/models/test.gguf"),
            engram_path: None,
            port: 8080,
            host: "0.0.0.0".into(),
            api_key: None,
            backend: backend.into(),
            memory_mode: "mmap".into(),
            ram_cache_mib: 4096,
            context_size: 8192,
            threads: 4,
            top_k: None,
            kv_cache_type: kv_cache_type.into(),
            flash_kv_prefix: true,
            smart_expert_reduction: false,
            spec_mode: Some("off".into()),
            root_boost: false,
            trim_background_apps: false,
            remote_agent_enabled: true,
            remote_control_port: crate::lan_remote::DEFAULT_LAN_REMOTE_PORT,
        }
    }

    fn arg_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        args.windows(2)
            .find(|pair| pair[0] == flag)
            .map(|pair| pair[1].as_str())
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn desktop_backends_map_cleanly_without_android_leaks() {
        let model = Path::new("/models/test.gguf");
        let fkv = Path::new("/tmp/flashkv");

        // 1. "auto" -> -ngl 99, default turbo4_0 KV, no Android QNN/Vulkan0 overrides.
        let req_auto = sample_desktop_request("auto", "turbo4_0");
        let (args, envs) =
            build_server_launch_args_and_env(&req_auto, model, None, Some(fkv), false);
        assert_eq!(arg_value(&args, "-ngl"), Some("99"));
        assert_eq!(arg_value(&args, "-ctk"), Some("turbo4_0"));
        assert_eq!(arg_value(&args, "-ctv"), Some("turbo4_0"));
        assert!(!args.iter().any(|a| a.contains("Vulkan0")));
        assert!(!envs.iter().any(|(k, _)| k == "ESE_USE_QNN_HTP"));
        assert!(!envs.iter().any(|(k, _)| k == "CUDA_VISIBLE_DEVICES"));
        assert!(!envs.iter().any(|(k, _)| k == "GGML_VK_VISIBLE_DEVICES"));

        // 2. "gpu" + "bc5_tmu" -> -ngl 99, bc5_tmu accepted cleanly.
        let req_gpu = sample_desktop_request("gpu", "bc5_tmu");
        let (args, envs) = build_server_launch_args_and_env(&req_gpu, model, None, None, false);
        assert_eq!(arg_value(&args, "-ngl"), Some("99"));
        assert_eq!(arg_value(&args, "-ctk"), Some("bc5_tmu"));
        assert_eq!(arg_value(&args, "-ctv"), Some("bc5_tmu"));
        assert!(!args.iter().any(|a| a.contains("Vulkan0")));
        assert!(!envs.iter().any(|(k, _)| k == "ESE_USE_QNN_HTP"));

        // 3. "cpu" -> -ngl 0 + hides CUDA and Vulkan devices.
        let req_cpu = sample_desktop_request("cpu", "q4_0");
        let (args, envs) = build_server_launch_args_and_env(&req_cpu, model, None, None, false);
        assert_eq!(arg_value(&args, "-ngl"), Some("0"));
        assert_eq!(arg_value(&args, "-ctk"), Some("q4_0"));
        assert!(envs
            .iter()
            .any(|(k, v)| k == "GGML_VK_VISIBLE_DEVICES" && v.is_empty()));
        assert!(envs
            .iter()
            .any(|(k, v)| k == "CUDA_VISIBLE_DEVICES" && v.is_empty()));
        assert!(!envs.iter().any(|(k, _)| k == "ESE_USE_QNN_HTP"));

        // 3b. "vulkan" -> -ngl 99 + hides CUDA devices so Vulkan compute is used directly.
        let req_vk = sample_desktop_request("vulkan", "bc5_tmu");
        let (args, envs) = build_server_launch_args_and_env(&req_vk, model, None, None, false);
        assert_eq!(arg_value(&args, "-ngl"), Some("99"));
        assert_eq!(arg_value(&args, "-ctk"), Some("bc5_tmu"));
        assert!(envs
            .iter()
            .any(|(k, v)| k == "CUDA_VISIBLE_DEVICES" && v.is_empty()));
        assert!(!envs.iter().any(|(k, _)| k == "GGML_VK_VISIBLE_DEVICES"));

        // 3c. "dual_gpu" -> -ngl 99 + --split-mode layer + ESE_DUAL_GPU=1.
        let req_dual = sample_desktop_request("dual_gpu", "turbo4_0");
        let (args, envs) = build_server_launch_args_and_env(&req_dual, model, None, None, false);
        assert_eq!(arg_value(&args, "-ngl"), Some("99"));
        assert_eq!(arg_value(&args, "--split-mode"), Some("layer"));
        assert!(envs.iter().any(|(k, v)| k == "ESE_DUAL_GPU" && v == "1"));

        // 4. Legacy saved profiles ("tri" / "npu") fall back to desktop "auto" (-ngl 99)
        //    and unknown KV types default to "turbo4_0" (never Android turbo3_tcq/QNN/Vulkan0).
        for legacy in ["tri", "npu"] {
            let req_legacy = sample_desktop_request(legacy, "unknown_kv");
            let (args, envs) =
                build_server_launch_args_and_env(&req_legacy, model, None, None, false);
            assert_eq!(arg_value(&args, "-ngl"), Some("99"));
            assert_eq!(arg_value(&args, "-ctk"), Some("turbo4_0"));
            assert_eq!(arg_value(&args, "-ctv"), Some("turbo4_0"));
            assert!(!args.iter().any(|a| a.contains("Vulkan0")));
            assert!(!envs.iter().any(|(k, _)| k == "ESE_USE_QNN_HTP"));
        }

        // 5. Idle desktop status defaults to "auto" (not "tri").
        let idle = HotspotManager::default().status();
        assert_eq!(idle.backend, "auto");
        assert!((1..=16).contains(&idle.threads));
    }

    #[test]
    fn locate_server_binary_finds_packaged_desktop_cuda_and_cpu_layouts() {
        let dir = std::env::temp_dir().join(format!(
            "ese-locate-server-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let ese_dir = dir.join("ese");
        let cuda_bin = ese_dir.join("build").join("bin");
        let cpu_bin = ese_dir.join("build").join("cpu").join("bin");
        fs::create_dir_all(&cuda_bin).unwrap();
        fs::create_dir_all(&cpu_bin).unwrap();

        let ese_exe = ese_dir.join("ese.exe");
        let cuda_server = cuda_bin.join("llama-server.exe");
        let cpu_server = cpu_bin.join("llama-server.exe");
        fs::write(&ese_exe, b"stub").unwrap();
        fs::write(&cuda_server, b"cuda").unwrap();
        fs::write(&cpu_server, b"cpu").unwrap();

        // No NVIDIA GPU (e.g. Surface Book): auto picks CPU build first.
        assert_eq!(
            locate_server_binary_with_gpu_hint(Some(&ese_exe), "auto", false),
            Some(cpu_server.clone())
        );
        // Explicit CPU backend picks CPU build even when NVIDIA GPU is present.
        assert_eq!(
            locate_server_binary_with_gpu_hint(Some(&ese_exe), "cpu", true),
            Some(cpu_server.clone())
        );
        // Auto / GPU backend with NVIDIA GPU present picks primary CUDA build first.
        assert_eq!(
            locate_server_binary_with_gpu_hint(Some(&ese_exe), "auto", true),
            Some(cuda_server.clone())
        );
        assert_eq!(
            locate_server_binary_with_gpu_hint(Some(&ese_exe), "gpu", true),
            Some(cuda_server.clone())
        );

        // Packaged Vulkan build (build/vulkan/bin) is chosen on non-CUDA Vulkan machines
        // (e.g. Surface Book Maxwell sm_50, AMD Radeon, Intel Arc) before pure CPU fallback.
        let vulkan_bin = ese_dir.join("build").join("vulkan").join("bin");
        fs::create_dir_all(&vulkan_bin).unwrap();
        let vulkan_server = vulkan_bin.join("llama-server.exe");
        fs::write(&vulkan_server, b"vulkan").unwrap();
        assert_eq!(
            locate_server_binary_with_gpu_hints(Some(&ese_exe), "auto", false, true),
            Some(vulkan_server.clone())
        );
        assert_eq!(
            locate_server_binary_with_gpu_hints(Some(&ese_exe), "vulkan", true, true),
            Some(vulkan_server.clone())
        );
        assert_eq!(
            locate_server_binary_with_gpu_hints(Some(&ese_exe), "dual_gpu", false, true),
            Some(vulkan_server.clone())
        );
        assert_eq!(
            locate_server_binary_with_gpu_hints(Some(&ese_exe), "cpu", false, true),
            Some(cpu_server.clone())
        );
        fs::remove_file(&vulkan_server).unwrap();

        // Removing CPU fallback cleanly falls back to build/bin/llama-server.exe.
        fs::remove_file(&cpu_server).unwrap();
        assert_eq!(
            locate_server_binary_with_gpu_hint(Some(&ese_exe), "auto", false),
            Some(cuda_server)
        );

        // Linux packaged layout: ese/ese + ese/build/bin/llama-server.
        let linux_dir = dir.join("linux-ese");
        let linux_bin = linux_dir.join("build").join("bin");
        fs::create_dir_all(&linux_bin).unwrap();
        let linux_ese = linux_dir.join("ese");
        let linux_server = linux_bin.join("llama-server");
        fs::write(&linux_ese, b"#!/bin/sh").unwrap();
        fs::write(&linux_server, b"elf").unwrap();
        assert_eq!(
            locate_server_binary_with_gpu_hint(Some(&linux_ese), "auto", false),
            Some(linux_server)
        );

        // Flat bin/ layout: ese/ese + ese/bin/llama-server.
        let flat_dir = dir.join("flat-ese");
        let flat_bin = flat_dir.join("bin");
        fs::create_dir_all(&flat_bin).unwrap();
        let flat_ese = flat_dir.join("ese");
        let flat_server = flat_bin.join("llama-server");
        fs::write(&flat_ese, b"#!/bin/sh").unwrap();
        fs::write(&flat_server, b"elf").unwrap();
        assert_eq!(
            locate_server_binary_with_gpu_hint(Some(&flat_ese), "auto", true),
            Some(flat_server)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nvidia_smi_cuda_compat_rejects_pre_cuda12_and_pre_turing_gpus() {
        // Surface Book Maxwell dGPU (sm_50, Driver 472.12 = CUDA 11.4) -> incompatible
        assert!(!parse_nvidia_smi_cuda_compat("5.0, 472.12\n", 525, (7, 5)));
        // Pascal GTX 1060 on CUDA 12 driver (sm_61 < sm_75) -> incompatible
        assert!(!parse_nvidia_smi_cuda_compat("6.1, 535.98\n", 525, (7, 5)));
        // Turing RTX 2060 on old CUDA 11 driver (520 < 525) -> incompatible
        assert!(!parse_nvidia_smi_cuda_compat("7.5, 520.06\n", 525, (7, 5)));
        // Turing / Ampere / Ada on CUDA 12 driver -> compatible
        assert!(parse_nvidia_smi_cuda_compat("7.5, 560.94\n", 525, (7, 5)));
        assert!(parse_nvidia_smi_cuda_compat("8.6, 566.03\n", 525, (7, 5)));
        // Mixed rig (old display card + modern Ampere card) -> compatible
        assert!(parse_nvidia_smi_cuda_compat(
            "5.0, 560.94\n8.6, 560.94\n",
            525,
            (7, 5)
        ));
        assert!(!parse_nvidia_smi_cuda_compat("", 525, (7, 5)));
    }

    #[test]
    fn nvidia_smi_cuda_compat_handles_pre_r495_driver_rejecting_compute_cap() {
        // Real Surface Book Driver 472.12 rejects `compute_cap` with "Field \"compute_cap\" is not a valid field to query."
        // Must NOT fall through to `has_nvcuda = true`.
        assert!(!classify_nvidia_smi_cuda_compat(
            Some((
                false,
                "Field \"compute_cap\" is not a valid field to query.\n",
                ""
            )),
            Some((true, "472.12\n")),
            true
        ));
        // Even if driver_version fallback could not run, "not a valid field" alone proves pre-R495 (< 525).
        assert!(!classify_nvidia_smi_cuda_compat(
            Some((
                false,
                "",
                "Field \"compute_cap\" is not a valid field to query.\n"
            )),
            None,
            true
        ));
        // Modern CUDA 12 driver with Turing/Ampere succeeds on primary query.
        assert!(classify_nvidia_smi_cuda_compat(
            Some((true, "8.6, 566.03\n", "")),
            None,
            true
        ));
        // Modern driver with Maxwell sm_50 fails on primary query -> CPU fallback.
        assert!(!classify_nvidia_smi_cuda_compat(
            Some((true, "5.0, 535.98\n", "")),
            None,
            true
        ));
    }
}
