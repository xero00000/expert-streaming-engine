use directories::BaseDirs;
#[cfg(not(target_os = "android"))]
use directories::ProjectDirs;
#[cfg(not(target_os = "android"))]
use portable_pty::{native_pty_system, Child, CommandBuilder, MasterPty, PtySize};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs,
    io::{Read, Write},
    net::{TcpStream, ToSocketAddrs},
    path::{Path, PathBuf},
    process::Command as ProcessCommand,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    thread,
    time::Duration,
};
use tauri::{AppHandle, Emitter, Manager, State};
use uuid::Uuid;
use walkdir::WalkDir;

mod agent;
mod gguf;
mod hotspot;
mod hub;
mod lan_client;
mod lan_remote;
mod sweep;
mod telemetry;
use agent::{AgentBridgeManager, AgentConfigureRequest, RemoteProbeResult};
use hotspot::{HotspotManager, HotspotStartRequest, HotspotStatus};
use hub::{DownloadManager, DownloadRequest, DownloadStatus, HubModel, HubModelDetails};
use lan_client::LanClientManager;
use lan_remote::{LanRemoteManager, LanRemoteStartRequest, LanRemoteStatus};
use sweep::{SweepManager, SweepPlan, SweepRequest, SweepStatus};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
struct RuntimeSupport {
    tier: String,
    launchable: bool,
    text: String,
    vision: String,
    mtp: String,
    note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelProfile {
    id: String,
    name: String,
    path: PathBuf,
    #[serde(alias = "size_bytes")]
    size_bytes: Option<u64>,
    available: bool,
    architecture: Option<String>,
    quantization: Option<String>,
    context: Option<u64>,
    #[serde(default, alias = "trained_context")]
    trained_context: Option<u64>,
    #[serde(default, alias = "context_configured")]
    context_configured: bool,
    #[serde(default, alias = "kv_type")]
    kv_type: Option<String>,
    #[serde(default, alias = "batch_size")]
    batch_size: Option<u32>,
    #[serde(default, alias = "ubatch_size")]
    ubatch_size: Option<u32>,
    #[serde(default, alias = "tensor_split")]
    tensor_split: Option<String>,
    #[serde(default, alias = "memory_policy")]
    memory_policy: Option<String>,
    #[serde(default, alias = "gpu_layers")]
    gpu_layers: Option<u32>,
    #[serde(default)]
    slots: Option<u32>,
    #[serde(default, alias = "custom_flags_enabled")]
    custom_flags_enabled: bool,
    #[serde(default, alias = "custom_flags_text")]
    custom_flags_text: Option<String>,
    #[serde(default, alias = "launch_profile_path")]
    launch_profile_path: Option<PathBuf>,
    source: String,
    #[serde(default, alias = "runtime_support")]
    runtime_support: Option<RuntimeSupport>,
    #[serde(default, alias = "launch_config")]
    launch_config: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LaunchFlagsFile {
    path: PathBuf,
    content: String,
    exists: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AppProfile {
    id: String,
    name: String,
    command: String,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default, alias = "working_directory")]
    working_directory: Option<PathBuf>,
    #[serde(default, alias = "endpoint_aware")]
    endpoint_aware: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StudioConfig {
    version: u8,
    #[serde(default, alias = "onboarding_complete")]
    onboarding_complete: bool,
    #[serde(default, alias = "help_improve_ese")]
    help_improve_ese: bool,
    #[serde(default, alias = "model_roots")]
    model_roots: Vec<PathBuf>,
    #[serde(default)]
    models: Vec<ModelProfile>,
    #[serde(default)]
    apps: Vec<AppProfile>,
    #[serde(default = "default_safe_margin", alias = "safe_context_margin")]
    safe_context_margin: f32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct StudioSnapshot {
    platform: String,
    config_path: PathBuf,
    onboarding_complete: bool,
    help_improve_ese: bool,
    model_roots: Vec<PathBuf>,
    models: Vec<ModelProfile>,
    apps: Vec<AppProfile>,
    ese_binary: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ChatStatus {
    active: bool,
    ready: bool,
    model_id: Option<String>,
    model_path: Option<PathBuf>,
    base_url: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ChatChunk {
    request_id: String,
    content: String,
    reasoning: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ChatFinished {
    request_id: String,
    stopped: bool,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct TerminalOutput {
    session_id: String,
    data: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelEndpoint {
    base_url: String,
    api_key: String,
    model_id: String,
    model_path: PathBuf,
    context: u64,
    architecture: Option<String>,
    quantization: Option<String>,
    kv_type: Option<String>,
    batch_size: Option<u32>,
    ubatch_size: Option<u32>,
    #[serde(default = "default_endpoint_slots")]
    slots: u32,
    #[serde(default)]
    resource_plan: Option<serde_json::Value>,
}

fn default_endpoint_slots() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LaunchRequest {
    command: String,
    #[serde(default)]
    args: Vec<String>,
    working_directory: Option<PathBuf>,
    columns: Option<u16>,
    rows: Option<u16>,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    app_id: Option<String>,
    #[serde(default)]
    endpoint_aware: bool,
    #[serde(default)]
    model_endpoint: Option<ModelEndpoint>,
}

#[cfg(not(target_os = "android"))]
struct TerminalSession {
    master: Box<dyn MasterPty + Send>,
    child: Box<dyn Child + Send + Sync>,
    writer: Box<dyn Write + Send>,
}

#[cfg(target_os = "android")]
struct TerminalSession {
    child: std::process::Child,
    writer: Option<std::process::ChildStdin>,
}

#[derive(Clone)]
pub(crate) struct ManagedModel {
    session_id: String,
    request: LaunchRequest,
    pub(crate) endpoint: ModelEndpoint,
}

#[derive(Default)]
pub(crate) struct StudioState {
    terminals: Mutex<HashMap<String, TerminalSession>>,
    pub(crate) active_model: Mutex<Option<ManagedModel>>,
    pub(crate) hotspot: HotspotManager,
    sweep: SweepManager,
    downloads: DownloadManager,
    pub(crate) agent: AgentBridgeManager,
    pub(crate) lan_remote: LanRemoteManager,
    pub(crate) lan_client: LanClientManager,
    chat_cancellations: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

fn default_safe_margin() -> f32 {
    0.9
}

static APP_DATA_DIR_OVERRIDE: OnceLock<PathBuf> = OnceLock::new();

#[cfg(not(target_os = "android"))]
fn project_dirs() -> Result<ProjectDirs, String> {
    ProjectDirs::from("io", "xero00000", "ese")
        .ok_or_else(|| "could not locate the user config directory".into())
}

pub(crate) fn app_config_dir() -> Result<PathBuf, String> {
    #[cfg(target_os = "android")]
    {
        let dir = APP_DATA_DIR_OVERRIDE
            .get()
            .cloned()
            .unwrap_or_else(|| PathBuf::from("/data/user/0/io.github.xero00000.ese_studio/files"));
        let _ = fs::create_dir_all(&dir);
        return Ok(dir);
    }
    #[cfg(not(target_os = "android"))]
    Ok(project_dirs()?.config_dir().to_path_buf())
}

pub(crate) fn app_data_local_dir() -> Result<PathBuf, String> {
    #[cfg(target_os = "android")]
    {
        return app_config_dir();
    }
    #[cfg(not(target_os = "android"))]
    Ok(project_dirs()?.data_local_dir().to_path_buf())
}

fn config_path() -> Result<PathBuf, String> {
    Ok(app_config_dir()?.join("studio.toml"))
}

fn home_dir() -> Option<PathBuf> {
    BaseDirs::new().map(|directories| directories.home_dir().to_path_buf())
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn strip_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(rest) = raw
        .strip_prefix(r"\\?\UNC\")
        .or_else(|| raw.strip_prefix(r"\\?\unc\"))
    {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = raw.strip_prefix(r"\\?\") {
        return PathBuf::from(rest);
    }
    path
}

pub(crate) fn clean_windows_path(path: PathBuf) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        strip_windows_verbatim_prefix(path)
    }
    #[cfg(not(target_os = "windows"))]
    {
        path
    }
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn is_python_command_name(command: &str) -> bool {
    matches!(
        command.trim().to_ascii_lowercase().as_str(),
        "python" | "python3" | "python.exe" | "python3.exe"
    )
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn is_windows_store_python_stub(path: &Path) -> bool {
    path.to_string_lossy()
        .split(['/', '\\'])
        .any(|segment| segment.eq_ignore_ascii_case("windowsapps"))
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn windows_python_version_rank(dir_name: &str) -> Option<(u32, u32)> {
    let lower = dir_name.to_ascii_lowercase();
    let rest = lower.strip_prefix("python")?;
    let version = rest.split('-').next()?;
    if let Some((major_str, minor_str)) = version.split_once('.') {
        let major = major_str.parse::<u32>().ok()?;
        let minor = minor_str.parse::<u32>().ok()?;
        return (major >= 3).then_some((major, minor));
    }
    if version.len() >= 2 && version.starts_with('3') {
        let minor = version[1..].parse::<u32>().ok()?;
        return Some((3, minor));
    }
    None
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn expand_windows_env_vars(raw: &str, lookup: &impl Fn(&str) -> Option<String>) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find('%') {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 1..];
        if let Some(end) = after_start.find('%') {
            let var_name = &after_start[..end];
            if !var_name.is_empty() {
                if let Some(value) = lookup(var_name) {
                    out.push_str(&value);
                } else {
                    out.push('%');
                    out.push_str(var_name);
                    out.push('%');
                }
            } else {
                out.push('%');
            }
            rest = &after_start[end + 1..];
        } else {
            out.push_str(&rest[start..]);
            return out;
        }
    }
    out.push_str(rest);
    out
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn parse_reg_query_path_output(
    stdout: &str,
    lookup: &impl Fn(&str) -> Option<String>,
) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        let lower = trimmed.to_ascii_lowercase();
        let value = if let Some(idx) = lower.find("reg_expand_sz") {
            &trimmed[idx + "reg_expand_sz".len()..]
        } else if let Some(idx) = lower.find("reg_sz") {
            &trimmed[idx + "reg_sz".len()..]
        } else {
            continue;
        };
        for raw_entry in value.trim().split(';') {
            let entry = raw_entry.trim().trim_matches('"');
            if entry.is_empty() {
                continue;
            }
            let expanded = expand_windows_env_vars(entry, lookup);
            if !expanded.trim().is_empty() {
                let path = PathBuf::from(expanded);
                if !paths.contains(&path) {
                    paths.push(path);
                }
            }
        }
    }
    paths
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn select_windows_python_candidate<F>(
    path_entries: &[PathBuf],
    py_launcher_resolved: Option<PathBuf>,
    install_roots: &[PathBuf],
    conda_roots: &[PathBuf],
    is_valid_file: F,
) -> Option<PathBuf>
where
    F: Fn(&Path) -> bool,
{
    let is_usable =
        |candidate: &Path| !is_windows_store_python_stub(candidate) && is_valid_file(candidate);

    for dir in path_entries {
        for exe in ["python.exe", "python3.exe"] {
            let candidate = dir.join(exe);
            if is_usable(&candidate) {
                return Some(candidate);
            }
        }
    }

    if let Some(resolved) = py_launcher_resolved {
        if is_usable(&resolved) {
            return Some(resolved);
        }
    }

    let mut versioned_candidates: Vec<((u32, u32), usize, PathBuf)> = Vec::new();
    for (root_idx, root) in install_roots.iter().enumerate() {
        let mut dir_names: Vec<String> = [
            "Python314",
            "Python313",
            "Python312",
            "Python311",
            "Python310",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        if let Ok(entries) = fs::read_dir(root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    if let Some(name) = entry.file_name().to_str() {
                        if windows_python_version_rank(name).is_some()
                            && !dir_names
                                .iter()
                                .any(|existing| existing.eq_ignore_ascii_case(name))
                        {
                            dir_names.push(name.to_owned());
                        }
                    }
                }
            }
        }
        for name in dir_names {
            if let Some(rank) = windows_python_version_rank(&name) {
                versioned_candidates.push((rank, root_idx, root.join(name).join("python.exe")));
            }
        }
    }
    versioned_candidates.sort_by(|left, right| {
        right
            .0
            .cmp(&left.0)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.2.cmp(&right.2))
    });
    for (_, _, candidate) in versioned_candidates {
        if is_usable(&candidate) {
            return Some(candidate);
        }
    }

    for conda_root in conda_roots {
        let candidate = conda_root.join("python.exe");
        if is_usable(&candidate) {
            return Some(candidate);
        }
    }

    None
}

#[cfg(target_os = "windows")]
fn read_windows_registry_path_entries() -> Vec<PathBuf> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let lookup = |name: &str| {
        std::env::var(name).ok().or_else(|| {
            std::env::vars()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value)
        })
    };
    let mut entries = Vec::new();
    for key in [
        r"HKCU\Environment",
        r"HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
    ] {
        let mut cmd = ProcessCommand::new("reg.exe");
        cmd.creation_flags(CREATE_NO_WINDOW);
        if let Ok(output) = cmd.args(["query", key, "/v", "Path"]).output() {
            if output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                for path in parse_reg_query_path_output(&stdout, &lookup) {
                    if !entries.contains(&path) {
                        entries.push(path);
                    }
                }
            }
        }
    }
    entries
}

#[cfg(target_os = "windows")]
fn probe_windows_py_launcher(path_entries: &[PathBuf]) -> Option<PathBuf> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let mut py_candidates = Vec::new();
    if let Some(windir) = std::env::var_os("WINDIR").or_else(|| std::env::var_os("SystemRoot")) {
        py_candidates.push(PathBuf::from(windir).join("py.exe"));
    }
    let default_py = PathBuf::from(r"C:\Windows\py.exe");
    if !py_candidates.contains(&default_py) {
        py_candidates.push(default_py);
    }
    for dir in path_entries {
        let candidate = dir.join("py.exe");
        if !py_candidates.contains(&candidate) {
            py_candidates.push(candidate);
        }
    }
    let py_exe = py_candidates.into_iter().find(|path| path.is_file())?;
    let mut cmd = ProcessCommand::new(py_exe);
    cmd.creation_flags(CREATE_NO_WINDOW);
    let output = cmd
        .args(["-3", "-c", "import sys; print(sys.executable)"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())?
        .to_owned();
    let resolved = PathBuf::from(line);
    (!is_windows_store_python_stub(&resolved) && resolved.is_file()).then_some(resolved)
}

#[cfg(target_os = "windows")]
fn resolve_python_command() -> Option<PathBuf> {
    let mut path_entries: Vec<PathBuf> = Vec::new();
    if let Some(paths) = std::env::var_os("PATH") {
        for path in std::env::split_paths(&paths) {
            if !path_entries.contains(&path) {
                path_entries.push(path);
            }
        }
    }
    for reg_path in read_windows_registry_path_entries() {
        if !path_entries.contains(&reg_path) {
            path_entries.push(reg_path);
        }
    }

    let py_resolved = probe_windows_py_launcher(&path_entries);

    let mut install_roots: Vec<PathBuf> = Vec::new();
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        install_roots.push(
            PathBuf::from(local_app_data)
                .join("Programs")
                .join("Python"),
        );
    }
    if let Some(program_files) = std::env::var_os("ProgramFiles") {
        install_roots.push(PathBuf::from(program_files));
    }
    install_roots.push(PathBuf::from(r"C:\"));

    let mut conda_roots: Vec<PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .or_else(home_dir)
    {
        conda_roots.push(home.join("miniconda3"));
        conda_roots.push(home.join("anaconda3"));
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        let base = PathBuf::from(local_app_data);
        conda_roots.push(base.join("miniconda3"));
        conda_roots.push(base.join("anaconda3"));
    }
    conda_roots.push(PathBuf::from(r"C:\ProgramData\miniconda3"));
    conda_roots.push(PathBuf::from(r"C:\ProgramData\anaconda3"));

    select_windows_python_candidate(
        &path_entries,
        py_resolved,
        &install_roots,
        &conda_roots,
        |candidate| candidate.is_file(),
    )
}

fn resolve_terminal_command(command: &str) -> Result<String, String> {
    #[cfg(target_os = "windows")]
    if is_python_command_name(command) {
        return resolve_python_command()
            .map(|resolved| resolved.to_string_lossy().into_owned())
            .ok_or_else(|| {
                "Python 3 was not found on this PC (Microsoft Store WindowsApps aliases are skipped). Install Python 3.10+ from https://www.python.org/downloads/ (checking 'Add python.exe to PATH' or installing the Python Launcher py.exe) and retry — no reboot required.".into()
            });
    }
    Ok(command.to_owned())
}

fn executable_names(command: &str) -> Vec<String> {
    #[cfg(target_os = "windows")]
    {
        if Path::new(command).extension().is_none() {
            return ["exe", "cmd", "bat", "com"]
                .into_iter()
                .map(|extension| format!("{command}.{extension}"))
                .chain(std::iter::once(command.to_owned()))
                .collect();
        }
    }
    vec![command.to_owned()]
}

fn executable_candidates(directory: &Path, command: &str) -> Vec<PathBuf> {
    executable_names(command)
        .into_iter()
        .map(|name| directory.join(name))
        .collect()
}

fn resolve_executable(command: &str) -> Option<PathBuf> {
    let command_path = Path::new(command);
    if command_path.is_absolute() || command_path.components().count() > 1 {
        return Path::new(command).is_file().then(|| PathBuf::from(command));
    }

    let mut candidates = Vec::new();
    if let Some(paths) = std::env::var_os("PATH") {
        for path in std::env::split_paths(&paths) {
            candidates.extend(executable_candidates(&path, command));
        }
    }
    if let Some(home) = home_dir() {
        for directory in [
            home.join(".local/bin"),
            home.join(".cargo/bin"),
            home.join(".bun/bin"),
            home.join(".npm-global/bin"),
            home.join("scoop/shims"),
        ] {
            candidates.extend(executable_candidates(&directory, command));
        }

        #[cfg(target_os = "windows")]
        if let Some(app_data) = std::env::var_os("APPDATA") {
            candidates.extend(executable_candidates(
                &PathBuf::from(app_data).join("npm"),
                command,
            ));
        }

        let node_versions = home.join(".nvm/versions/node");
        if let Ok(entries) = fs::read_dir(node_versions) {
            let mut versions = entries
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|path| path.is_dir())
                .collect::<Vec<_>>();
            versions.sort_by_key(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or_default()
                    .trim_start_matches('v')
                    .split('.')
                    .take(3)
                    .map(|part| part.parse::<u64>().unwrap_or_default())
                    .collect::<Vec<_>>()
            });
            candidates.extend(
                versions
                    .into_iter()
                    .rev()
                    .map(|version| version.join("bin").join(command)),
            );
        }
    }

    candidates
        .into_iter()
        .find(|candidate| candidate.is_file())
        .and_then(|candidate| candidate.canonicalize().ok().or(Some(candidate)))
        .map(clean_windows_path)
}

pub(crate) fn locate_ese_agent_package_dir() -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(explicit) = std::env::var_os("ESE_BIN") {
        let p = PathBuf::from(explicit);
        if let Some(parent) = p.parent() {
            roots.push(parent.to_path_buf());
        }
    }
    if let Some(ese_bin) = locate_ese(None) {
        if let Some(parent) = ese_bin.parent() {
            roots.push(parent.to_path_buf());
            if let Some(grandparent) = parent.parent() {
                roots.push(grandparent.to_path_buf());
            }
        }
    }
    if let Ok(executable) = std::env::current_exe() {
        for ancestor in executable.ancestors().take(6) {
            roots.push(ancestor.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors().take(4) {
            roots.push(ancestor.to_path_buf());
        }
    }
    for root in roots {
        let agent_dir = root.join("agent");
        if agent_dir.join("ese_agent").join("__main__.py").is_file()
            && root.join("tools").join("ese.py").is_file()
        {
            return Some(agent_dir);
        }
    }
    None
}

pub(crate) fn resolve_python_for_ese_agent() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        resolve_python_command()
    }
    #[cfg(not(target_os = "windows"))]
    {
        resolve_executable("python3").or_else(|| resolve_executable("python"))
    }
}

fn build_ese_agent_profile(
    ese_bin: Option<PathBuf>,
    ese_agent_bin: Option<PathBuf>,
    python_bin: Option<PathBuf>,
    agent_pkg_dir: Option<PathBuf>,
) -> Option<AppProfile> {
    if let Some(executable) = ese_bin.or(ese_agent_bin) {
        return Some(AppProfile {
            id: "ese-agent".into(),
            name: "ESE Agent".into(),
            command: executable.to_string_lossy().into_owned(),
            args: Vec::new(),
            working_directory: None,
            endpoint_aware: true,
        });
    }
    if let (Some(python), Some(_pkg_dir)) = (python_bin, agent_pkg_dir) {
        return Some(AppProfile {
            id: "ese-agent".into(),
            name: "ESE Agent".into(),
            command: python.to_string_lossy().into_owned(),
            args: vec!["-m".into(), "ese_agent".into()],
            working_directory: None,
            endpoint_aware: true,
        });
    }
    None
}

fn detect_ese_agent_app() -> Option<AppProfile> {
    let ese_bin = resolve_executable("ese").or_else(|| locate_ese(None));
    let ese_agent_bin = resolve_executable("ese-agent");
    let agent_pkg_dir = locate_ese_agent_package_dir();
    let python_bin = if ese_bin.is_none() && ese_agent_bin.is_none() && agent_pkg_dir.is_some() {
        resolve_python_for_ese_agent()
    } else {
        None
    };
    build_ese_agent_profile(ese_bin, ese_agent_bin, python_bin, agent_pkg_dir)
}

fn detected_apps() -> Vec<AppProfile> {
    let mut apps = Vec::new();
    if let Some(ese_agent) = detect_ese_agent_app() {
        apps.push(ese_agent);
    }
    apps.extend(
        [
            ("codex", "Codex", "codex", &[][..]),
            ("claude", "Claude Code", "claude", &[][..]),
            ("opencode", "OpenCode", "opencode", &[][..]),
            ("hermes", "Hermes", "hermes", &["chat"][..]),
            ("gemini", "Gemini CLI", "gemini", &[][..]),
            ("aider", "Aider", "aider", &[][..]),
            ("goose", "Goose", "goose", &[][..]),
            ("amp", "Amp", "amp", &[][..]),
            ("crush", "Crush", "crush", &[][..]),
            ("qwen-code", "Qwen Code", "qwen", &[][..]),
        ]
        .into_iter()
        .filter_map(|(id, name, command, args)| {
            resolve_executable(command).map(|executable| AppProfile {
                id: id.into(),
                name: name.into(),
                command: executable.to_string_lossy().into_owned(),
                args: args.iter().map(|argument| (*argument).into()).collect(),
                working_directory: None,
                endpoint_aware: true,
            })
        }),
    );
    apps
}

fn merge_detected_apps(configured: &mut Vec<AppProfile>, detected: Vec<AppProfile>) -> bool {
    let mut changed = false;
    for profile in detected {
        if configured.iter().all(|app| app.id != profile.id) {
            if profile.id == "ese-agent" {
                configured.insert(0, profile);
            } else {
                configured.push(profile);
            }
            changed = true;
        }
    }
    changed
}

fn default_model_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    #[cfg(target_os = "android")]
    {
        for dir in ["/storage/emulated/0/Download", "/storage/emulated/0/Models"] {
            let path = PathBuf::from(dir);
            if path.is_dir() && !roots.contains(&path) {
                roots.push(path);
            }
        }
        if roots.is_empty() {
            for dir in ["/sdcard/Download", "/sdcard/Models"] {
                let path = PathBuf::from(dir);
                if path.is_dir() && !roots.contains(&path) {
                    roots.push(path);
                }
            }
        }
        return roots;
    }
    #[cfg(not(target_os = "android"))]
    {
        if let Some(home) = home_dir() {
            let mut candidates = vec![home.join("models")];
            #[cfg(target_os = "windows")]
            candidates.push(home.join("Documents/ESE/models"));
            #[cfg(not(target_os = "windows"))]
            candidates.push(home.join(".local/share/ese/models"));
            for path in candidates {
                if path.is_dir() {
                    roots.push(path);
                }
            }
        }
        roots
    }
}

fn load_config() -> Result<StudioConfig, String> {
    let path = config_path()?;
    if path.is_file() {
        let raw = fs::read_to_string(&path)
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
        let mut config: StudioConfig = toml::from_str(&raw)
            .map_err(|error| format!("failed to parse {}: {error}", path.display()))?;
        if merge_detected_apps(&mut config.apps, detected_apps()) {
            write_config(&config)?;
        }
        return Ok(config);
    }
    Ok(StudioConfig {
        version: 1,
        onboarding_complete: false,
        help_improve_ese: false,
        model_roots: default_model_roots(),
        models: Vec::new(),
        apps: detected_apps(),
        safe_context_margin: default_safe_margin(),
    })
}

fn strip_json_nulls(value: serde_json::Value) -> Option<serde_json::Value> {
    match value {
        serde_json::Value::Null => None,
        serde_json::Value::Array(items) => Some(serde_json::Value::Array(
            items.into_iter().filter_map(strip_json_nulls).collect(),
        )),
        serde_json::Value::Object(map) => {
            let cleaned = map
                .into_iter()
                .filter_map(|(key, val)| strip_json_nulls(val).map(|clean| (key, clean)))
                .collect();
            Some(serde_json::Value::Object(cleaned))
        }
        other => Some(other),
    }
}

fn sanitize_config_for_toml(config: &StudioConfig) -> StudioConfig {
    let mut sanitized = config.clone();
    for model in &mut sanitized.models {
        model.launch_config = model.launch_config.take().and_then(strip_json_nulls);
    }
    sanitized
}

fn serialize_config_toml(config: &StudioConfig) -> Result<String, String> {
    let sanitized = sanitize_config_for_toml(config);
    toml::to_string_pretty(&sanitized).map_err(|error| error.to_string())
}

fn write_config(config: &StudioConfig) -> Result<(), String> {
    let path = config_path()?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("failed to create {}: {error}", parent.display()))?;
    }
    let serialized = serialize_config_toml(config)?;
    let temporary = path.with_extension(format!("toml.{}.tmp", std::process::id()));
    fs::write(&temporary, serialized)
        .map_err(|error| format!("failed to write {}: {error}", temporary.display()))?;
    replace_file(&temporary, &path)
}

fn replace_file(temporary: &Path, destination: &Path) -> Result<(), String> {
    if !destination.exists() {
        return fs::rename(temporary, destination)
            .map_err(|error| format!("failed to create {}: {error}", destination.display()));
    }
    let backup = destination.with_extension(format!("toml.{}.bak", std::process::id()));
    fs::rename(destination, &backup)
        .map_err(|error| format!("failed to stage {}: {error}", destination.display()))?;
    if let Err(error) = fs::rename(temporary, destination) {
        let _ = fs::rename(&backup, destination);
        return Err(format!(
            "failed to replace {}: {error}",
            destination.display()
        ));
    }
    fs::remove_file(&backup)
        .map_err(|error| format!("failed to remove {}: {error}", backup.display()))
}

fn model_name(path: &Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("Unnamed model");
    let base = gguf_shard_numbers(path)
        .and_then(|(part, total)| stem.strip_suffix(&format!("-{part:05}-of-{total:05}")))
        .unwrap_or(stem);
    base.replace(['_', '.'], " ")
}

fn model_id(path: &Path) -> String {
    path.to_string_lossy()
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .into()
}

fn infer_quantization(path: &Path) -> Option<String> {
    let upper = path.file_name()?.to_string_lossy().to_uppercase();
    [
        "IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K",
        "Q8_0", "F16",
    ]
    .into_iter()
    .find(|quant| upper.contains(quant))
    .map(str::to_owned)
}

fn is_launchable_gguf(path: &Path) -> bool {
    if !path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
    {
        return false;
    }
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    !name.starts_with("mmproj-")
        && !name.contains(".imatrix.")
        && gguf_shard_numbers(path).is_none_or(|(part, _)| part == 1)
}

fn gguf_shard_numbers(path: &Path) -> Option<(u32, u32)> {
    let stem = path.file_stem()?.to_str()?;
    let (part_prefix, total) = stem.rsplit_once("-of-")?;
    let (_, part) = part_prefix.rsplit_once('-')?;
    if part.len() != 5
        || total.len() != 5
        || !part.bytes().all(|byte| byte.is_ascii_digit())
        || !total.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let part = part.parse().ok()?;
    let total = total.parse().ok()?;
    (part >= 1 && total >= part).then_some((part, total))
}

fn runtime_support_for(architecture: Option<&str>) -> Option<RuntimeSupport> {
    match architecture.map(str::to_ascii_lowercase).as_deref() {
        Some("qwen4exp" | "qwen4" | "qwen4moe" | "qwen4_moe" | "qwen4air" | "qwen4_air") => {
            Some(RuntimeSupport {
                tier: "supported".into(),
                launchable: true,
                text: "supported".into(),
                vision: "unsupported".into(),
                mtp: "supported".into(),
                note: "Qwen4 MoE / Qwen4-Air hybrid DeltaNet + QSA + PLE text & MTP inference supported with GPU expert streaming, FlashKV Sparse, and TurboKV."
                    .into(),
            })
        }
        _ => None,
    }
}

fn discover_models(config: &StudioConfig) -> Vec<ModelProfile> {
    let mut by_path: HashMap<PathBuf, ModelProfile> = config
        .models
        .iter()
        .cloned()
        .map(|mut model| {
            model.available = model.path.is_file();
            model.size_bytes = fs::metadata(&model.path)
                .ok()
                .map(|metadata| metadata.len());
            if model.available
                && (model.architecture.is_none()
                    || model.context.is_none()
                    || model.trained_context.is_none())
            {
                if let Ok(metadata) = gguf::inspect(&model.path) {
                    model.architecture = model.architecture.or(metadata.architecture);
                    model.trained_context = model.trained_context.or(metadata.context_length);
                    model.context = model.context.or(metadata.context_length);
                }
            }
            if model.source == "sweep" || model.source == "custom" || model.source == "tuner" {
                model.context_configured = model.context.is_some();
            }
            if model.launch_profile_path.is_none() {
                model.launch_profile_path = launch_profile_file_path(&model.id)
                    .ok()
                    .filter(|path| path.is_file())
                    .map(clean_windows_path);
            } else {
                model.launch_profile_path = model.launch_profile_path.map(clean_windows_path);
            }
            model.path = clean_windows_path(model.path);
            (
                clean_windows_path(
                    model
                        .path
                        .canonicalize()
                        .unwrap_or_else(|_| model.path.clone()),
                ),
                model,
            )
        })
        .collect();

    for root in &config.model_roots {
        for entry in WalkDir::new(root)
            .max_depth(5)
            .follow_links(true)
            .into_iter()
            .filter_map(Result::ok)
        {
            let path = entry.path();
            if entry.file_type().is_file() && is_launchable_gguf(path) {
                let path = clean_windows_path(path.to_path_buf());
                let canonical =
                    clean_windows_path(path.canonicalize().unwrap_or_else(|_| path.clone()));
                let metadata = gguf::inspect(&path).unwrap_or_default();
                by_path.entry(canonical).or_insert_with(|| {
                    let id = model_id(&path);
                    let existing_profile_txt = launch_profile_file_path(&id)
                        .ok()
                        .filter(|profile_path| profile_path.is_file())
                        .map(clean_windows_path);
                    ModelProfile {
                        id,
                        name: model_name(&path),
                        path: path.clone(),
                        size_bytes: entry.metadata().ok().map(|metadata| metadata.len()),
                        available: true,
                        architecture: metadata.architecture,
                        quantization: infer_quantization(&path),
                        context: metadata.context_length,
                        trained_context: metadata.context_length,
                        context_configured: false,
                        kv_type: None,
                        batch_size: None,
                        ubatch_size: None,
                        tensor_split: None,
                        memory_policy: None,
                        gpu_layers: None,
                        slots: None,
                        launch_config: None,
                        custom_flags_enabled: false,
                        custom_flags_text: None,
                        launch_profile_path: existing_profile_txt,
                        runtime_support: None,
                        source: "discovered".into(),
                    }
                });
            }
        }
    }
    let mut models: Vec<_> = by_path.into_values().collect();
    for model in &mut models {
        model.runtime_support = runtime_support_for(model.architecture.as_deref());
    }
    models.sort_by(|left, right| {
        right
            .available
            .cmp(&left.available)
            .then_with(|| left.name.cmp(&right.name))
    });
    models
}

pub(crate) fn locate_ese(app: Option<&AppHandle>) -> Option<PathBuf> {
    #[cfg(target_os = "android")]
    {
        let _ = app;
        return hotspot::locate_server_binary(None);
    }
    #[cfg(not(target_os = "android"))]
    {
        let mut candidates = Vec::new();
        if let Some(explicit) = std::env::var_os("ESE_BIN") {
            candidates.push(PathBuf::from(explicit));
        }
        if let Some(resource_dir) = app.and_then(|handle| handle.path().resource_dir().ok()) {
            for name in executable_names("ese") {
                candidates.push(resource_dir.join("ese").join(name));
            }
        }
        if let Ok(executable) = std::env::current_exe() {
            for name in executable_names("ese") {
                candidates.push(executable.with_file_name(name));
            }
            for ancestor in executable.ancestors() {
                candidates.extend(executable_candidates(ancestor, "ese"));
            }
        }
        if let Some(home) = home_dir() {
            candidates.extend(executable_candidates(&home.join(".local/bin"), "ese"));
            candidates.extend(executable_candidates(&home.join("bin"), "ese"));
        }
        if let Some(resolved) = resolve_executable("ese") {
            candidates.push(resolved);
        }
        candidates
            .into_iter()
            .find(|candidate| candidate.is_file())
            .map(clean_windows_path)
    }
}

#[tauri::command]
fn get_studio_snapshot(app: AppHandle) -> Result<StudioSnapshot, String> {
    let config = load_config()?;
    Ok(StudioSnapshot {
        platform: std::env::consts::OS.into(),
        config_path: clean_windows_path(config_path()?),
        onboarding_complete: config.onboarding_complete,
        help_improve_ese: config.help_improve_ese,
        model_roots: config
            .model_roots
            .iter()
            .cloned()
            .map(clean_windows_path)
            .collect(),
        models: discover_models(&config),
        apps: config.apps,
        ese_binary: locate_ese(Some(&app)),
    })
}

#[tauri::command]
async fn search_hf_models(query: String) -> Result<Vec<HubModel>, String> {
    hub::search_models(&query).await
}

#[tauri::command]
async fn get_hf_model_details(repo_id: String, app: AppHandle) -> Result<HubModelDetails, String> {
    let ese_binary =
        locate_ese(Some(&app)).ok_or_else(|| "ESE launcher was not found".to_string())?;
    hub::model_details(&repo_id, &ese_binary).await
}

#[tauri::command]
fn start_hf_download(
    request: DownloadRequest,
    app: AppHandle,
    state: State<'_, StudioState>,
) -> Result<DownloadStatus, String> {
    let config = load_config()?;
    let destination =
        clean_windows_path(request.destination_root.canonicalize().map_err(|error| {
            format!("cannot use {}: {error}", request.destination_root.display())
        })?);
    let allowed = config.model_roots.iter().any(|root| {
        root.canonicalize()
            .map(clean_windows_path)
            .is_ok_and(|configured| configured == destination)
    });
    if !allowed {
        return Err("downloads must use a configured model folder".into());
    }
    let mut request = request;
    request.destination_root = destination;
    state.downloads.start(request, app)
}

#[tauri::command]
fn get_hf_download_status(state: State<'_, StudioState>) -> Result<Option<DownloadStatus>, String> {
    state.downloads.current()
}

#[tauri::command]
fn cancel_hf_download(state: State<'_, StudioState>) {
    state.downloads.cancel();
}

#[tauri::command]
fn save_config(config: StudioConfig) -> Result<(), String> {
    write_config(&config)
}

fn sanitize_profile_filename(model_id: &str) -> String {
    let cleaned: String = model_id
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '-' || character == '_' {
                character.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('-');
    let truncated: String = trimmed.chars().take(96).collect();
    if truncated.is_empty() {
        "model-profile".into()
    } else {
        truncated
    }
}

fn launch_profiles_dir() -> Result<PathBuf, String> {
    Ok(app_config_dir()?.join("launch-profiles"))
}

fn launch_profile_file_path(model_id: &str) -> Result<PathBuf, String> {
    let safe = sanitize_profile_filename(model_id);
    Ok(launch_profiles_dir()?.join(format!("{safe}.launch.txt")))
}

fn write_launch_profile_atomic(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("failed to create {}: {error}", parent.display()))?;
    }
    let temporary = path.with_extension(format!("txt.{}.tmp", std::process::id()));
    fs::write(&temporary, content)
        .map_err(|error| format!("failed to write {}: {error}", temporary.display()))?;
    replace_file(&temporary, path)
}

fn tokenize_flags_text(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut current = String::new();
        let mut quote: Option<char> = None;
        let mut escape = false;
        for ch in line.chars() {
            if escape {
                current.push(ch);
                escape = false;
                continue;
            }
            match quote {
                Some(q) => {
                    if ch == '\\' && q == '"' {
                        escape = true;
                    } else if ch == q {
                        quote = None;
                    } else {
                        current.push(ch);
                    }
                }
                None => match ch {
                    '\\' => escape = true,
                    '"' | '\'' => quote = Some(ch),
                    '#' if current.is_empty() => break,
                    c if c.is_whitespace() => {
                        if !current.is_empty() {
                            tokens.push(std::mem::take(&mut current));
                        }
                    }
                    _ => current.push(ch),
                },
            }
        }
        if !current.is_empty() {
            tokens.push(current);
        }
    }
    tokens
}

fn flag_value(tokens: &[String], names: &[&str]) -> Option<String> {
    tokens
        .windows(2)
        .find_map(|pair| names.contains(&pair[0].as_str()).then(|| pair[1].clone()))
}

#[tauri::command]
fn read_launch_flags_file(model_id: String) -> Result<LaunchFlagsFile, String> {
    let path = launch_profile_file_path(&model_id)?;
    if path.is_file() {
        let content = fs::read_to_string(&path)
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
        Ok(LaunchFlagsFile {
            path,
            content,
            exists: true,
        })
    } else {
        Ok(LaunchFlagsFile {
            path,
            content: String::new(),
            exists: false,
        })
    }
}

#[tauri::command]
fn write_launch_flags_file(model_id: String, content: String) -> Result<LaunchFlagsFile, String> {
    let path = launch_profile_file_path(&model_id)?;
    write_launch_profile_atomic(&path, &content)?;
    Ok(LaunchFlagsFile {
        path,
        content,
        exists: true,
    })
}

#[tauri::command]
fn save_model_profile(
    mut profile: ModelProfile,
    flags_text: Option<String>,
) -> Result<ModelProfile, String> {
    let mut config = load_config()?;
    profile.launch_config = profile.launch_config.take().and_then(strip_json_nulls);
    let txt_path = launch_profile_file_path(&profile.id)?;
    if let Some(content) = flags_text.or_else(|| profile.custom_flags_text.clone()) {
        write_launch_profile_atomic(&txt_path, &content)?;
        profile.launch_profile_path = Some(txt_path);
    }
    if profile.context.is_some() {
        profile.context_configured = true;
    }
    if profile.source == "discovered" {
        profile.source = "custom".into();
    }
    config
        .models
        .retain(|existing| existing.path != profile.path);
    config.models.push(profile.clone());
    write_config(&config)?;
    Ok(profile)
}

fn locate_tuner_script(app: Option<&AppHandle>) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(explicit) = std::env::var_os("ESE_AUTO_TUNER") {
        candidates.push(PathBuf::from(explicit));
    }
    if let Some(ese_bin) = locate_ese(app) {
        if let Ok(canonical) = ese_bin.canonicalize() {
            for ancestor in canonical.ancestors() {
                candidates.push(ancestor.join("scripts").join("ese_auto_tuner.py"));
            }
        }
        for ancestor in ese_bin.ancestors() {
            candidates.push(ancestor.join("scripts").join("ese_auto_tuner.py"));
        }
    }
    if let Ok(executable) = std::env::current_exe() {
        for ancestor in executable.ancestors() {
            candidates.push(ancestor.join("scripts").join("ese_auto_tuner.py"));
        }
    }
    if let Some(resource_dir) = app.and_then(|handle| handle.path().resource_dir().ok()) {
        candidates.push(resource_dir.join("scripts").join("ese_auto_tuner.py"));
        candidates.push(
            resource_dir
                .join("ese")
                .join("scripts")
                .join("ese_auto_tuner.py"),
        );
    }
    candidates
        .into_iter()
        .find(|path| path.is_file())
        .map(clean_windows_path)
}

#[tauri::command]
fn locate_auto_tuner_script(app: AppHandle) -> Result<Option<PathBuf>, String> {
    Ok(locate_tuner_script(Some(&app)))
}

#[tauri::command]
fn apply_tuner_flags_file(
    model_path: PathBuf,
    flags_path: PathBuf,
) -> Result<ModelProfile, String> {
    if !flags_path.is_file() {
        return Err(format!(
            "launch flags file not found: {}",
            flags_path.display()
        ));
    }
    let content = fs::read_to_string(&flags_path)
        .map_err(|error| format!("failed to read {}: {error}", flags_path.display()))?;
    let tokens = tokenize_flags_text(&content);
    let mut config = load_config()?;
    let discovered = discover_models(&config)
        .into_iter()
        .find(|model| model.path == model_path);
    let metadata = gguf::inspect(&model_path).unwrap_or_default();
    let mut profile = discovered.unwrap_or_else(|| ModelProfile {
        id: model_id(&model_path),
        name: model_name(&model_path),
        path: model_path.clone(),
        size_bytes: fs::metadata(&model_path).ok().map(|meta| meta.len()),
        available: model_path.is_file(),
        architecture: metadata.architecture,
        quantization: infer_quantization(&model_path),
        context: metadata.context_length,
        trained_context: metadata.context_length,
        context_configured: false,
        kv_type: None,
        batch_size: None,
        ubatch_size: None,
        tensor_split: None,
        memory_policy: None,
        gpu_layers: None,
        slots: None,
        launch_config: None,
        custom_flags_enabled: false,
        custom_flags_text: None,
        launch_profile_path: None,
        runtime_support: None,
        source: "tuner".into(),
    });
    if let Some(ctx) =
        flag_value(&tokens, &["-c", "--context", "--ctx-size"]).and_then(|v| v.parse::<u64>().ok())
    {
        profile.context = Some(ctx);
        profile.context_configured = true;
    }
    if let Some(slots) =
        flag_value(&tokens, &["--slots", "-np", "--parallel"]).and_then(|v| v.parse::<u32>().ok())
    {
        profile.slots = Some(slots);
    }
    if let Some(kv) = flag_value(&tokens, &["--kv", "-ctk", "--cache-type-k"]) {
        profile.kv_type = Some(kv);
    }
    if let Some(policy) = flag_value(&tokens, &["--policy"]) {
        profile.memory_policy = Some(policy);
    }
    if let Some(batch) =
        flag_value(&tokens, &["--batch-size", "-b"]).and_then(|v| v.parse::<u32>().ok())
    {
        profile.batch_size = Some(batch);
    }
    if let Some(ubatch) =
        flag_value(&tokens, &["--ubatch-size", "-ub"]).and_then(|v| v.parse::<u32>().ok())
    {
        profile.ubatch_size = Some(ubatch);
    }
    if let Some(ts) = flag_value(&tokens, &["--tensor-split", "-ts"]) {
        profile.tensor_split = Some(ts);
    }
    if let Some(ngl) =
        flag_value(&tokens, &["--gpu-layers", "-ngl"]).and_then(|v| v.parse::<u32>().ok())
    {
        profile.gpu_layers = Some(ngl);
    }

    let stored_path = launch_profile_file_path(&profile.id)?;
    write_launch_profile_atomic(&stored_path, &content)?;
    profile.custom_flags_enabled = true;
    profile.custom_flags_text = Some(content);
    profile.launch_profile_path = Some(stored_path);
    profile.source = "tuner".into();

    config.models.retain(|model| model.path != model_path);
    config.models.push(profile.clone());
    write_config(&config)?;
    Ok(profile)
}

#[tauri::command]
fn set_help_improve_ese(enabled: bool, app: AppHandle) -> Result<StudioSnapshot, String> {
    let mut config = load_config()?;
    config.onboarding_complete = true;
    config.help_improve_ese = enabled;
    write_config(&config)?;
    if !enabled {
        telemetry::clear_outbox()?;
    }
    get_studio_snapshot(app)
}

#[tauri::command]
fn get_ese_telemetry(state: State<'_, StudioState>) -> Result<Option<serde_json::Value>, String> {
    let base_url = {
        let active = state
            .active_model
            .lock()
            .map_err(|_| "model state is poisoned")?;
        active.as_ref().map(|model| model.endpoint.base_url.clone())
    };
    let Some(base_url) = base_url else {
        return Ok(None);
    };
    Ok(server_get_json(&base_url, "/v1/ese/telemetry"))
}

#[tauri::command]
fn get_chat_status(state: State<'_, StudioState>) -> Result<ChatStatus, String> {
    let (active, ready, model_id, model_path, base_url) = {
        let mut active = state
            .active_model
            .lock()
            .map_err(|_| "model state is poisoned")?;
        let ready = active
            .as_mut()
            .is_some_and(|model| refresh_model_endpoint(&mut model.endpoint));
        (
            active.is_some(),
            ready,
            active.as_ref().map(|model| model.endpoint.model_id.clone()),
            active
                .as_ref()
                .map(|model| model.endpoint.model_path.clone()),
            active.as_ref().map(|model| model.endpoint.base_url.clone()),
        )
    };
    Ok(ChatStatus {
        active,
        ready,
        model_id,
        model_path,
        base_url,
    })
}

#[tauri::command]
fn start_chat(
    request_id: String,
    messages: Vec<ChatMessage>,
    app: AppHandle,
    state: State<'_, StudioState>,
) -> Result<(), String> {
    if request_id.trim().is_empty() {
        return Err("chat request id is required".into());
    }
    if messages.is_empty() || messages.len() > 200 {
        return Err("chat history must contain between 1 and 200 messages".into());
    }
    if messages.iter().any(|message| {
        !matches!(message.role.as_str(), "system" | "user" | "assistant")
            || message.content.len() > 1_000_000
    }) {
        return Err("chat history contains an unsupported role or oversized message".into());
    }
    let endpoint = {
        let mut active = state
            .active_model
            .lock()
            .map_err(|_| "model state is poisoned")?;
        let model = active
            .as_mut()
            .ok_or_else(|| "start a model before opening a chat".to_string())?;
        refresh_model_endpoint(&mut model.endpoint);
        model.endpoint.clone()
    };
    let cancelled = Arc::new(AtomicBool::new(false));
    state
        .chat_cancellations
        .lock()
        .map_err(|_| "chat state is poisoned")?
        .insert(request_id.clone(), cancelled.clone());

    thread::spawn(move || {
        let result = stream_chat(&request_id, &messages, &endpoint, &cancelled, &app);
        let managed = app.state::<StudioState>();
        if let Ok(mut cancellations) = managed.chat_cancellations.lock() {
            cancellations.remove(&request_id);
        }
        let stopped = cancelled.load(Ordering::Relaxed);
        let _ = app.emit(
            "chat-finished",
            ChatFinished {
                request_id,
                stopped,
                error: result.err(),
            },
        );
    });
    Ok(())
}

fn stream_chat(
    request_id: &str,
    messages: &[ChatMessage],
    endpoint: &ModelEndpoint,
    cancelled: &AtomicBool,
    app: &AppHandle,
) -> Result<(), String> {
    let url = format!(
        "{}/chat/completions",
        endpoint.base_url.trim_end_matches('/')
    );
    let response = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(3600))
        .build()
        .map_err(|error| error.to_string())?
        .post(url)
        .bearer_auth(&endpoint.api_key)
        .json(&serde_json::json!({
            "model": endpoint.model_id,
            "messages": messages,
            "stream": true,
            "temperature": 0.7
        }))
        .send()
        .map_err(|error| format!("local model connection failed: {error}"))?;
    if !response.status().is_success() {
        let status = response.status();
        let detail = response.text().unwrap_or_default();
        return Err(format!(
            "local model returned {status}: {}",
            detail.chars().take(300).collect::<String>()
        ));
    }
    let reader = std::io::BufReader::new(response);
    for line in std::io::BufRead::lines(reader) {
        if cancelled.load(Ordering::Relaxed) {
            return Ok(());
        }
        let line = line.map_err(|error| format!("chat stream interrupted: {error}"))?;
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data == "[DONE]" {
            return Ok(());
        }
        for (content, reasoning) in chat_delta_chunks(data) {
            let _ = app.emit(
                "chat-token",
                ChatChunk {
                    request_id: request_id.to_owned(),
                    content,
                    reasoning,
                },
            );
        }
    }
    Ok(())
}

fn chat_delta_chunks(data: &str) -> Vec<(String, bool)> {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
        return Vec::new();
    };
    let Some(delta) = value.pointer("/choices/0/delta") else {
        return Vec::new();
    };
    let mut chunks = Vec::with_capacity(2);
    for key in ["reasoning_content", "reasoning"] {
        if let Some(reasoning) = delta
            .get(key)
            .and_then(serde_json::Value::as_str)
            .filter(|content| !content.is_empty())
        {
            chunks.push((reasoning.to_owned(), true));
            break;
        }
    }
    if let Some(content) = delta
        .get("content")
        .and_then(serde_json::Value::as_str)
        .filter(|content| !content.is_empty())
    {
        chunks.push((content.to_owned(), false));
    }
    chunks
}

#[tauri::command]
fn cancel_chat(request_id: String, state: State<'_, StudioState>) -> Result<(), String> {
    if let Some(cancelled) = state
        .chat_cancellations
        .lock()
        .map_err(|_| "chat state is poisoned")?
        .get(&request_id)
    {
        cancelled.store(true, Ordering::Relaxed);
    }
    Ok(())
}

#[tauri::command]
fn add_model_root(path: PathBuf) -> Result<(), String> {
    let canonical = clean_windows_path(
        path.canonicalize()
            .map_err(|error| format!("cannot use {}: {error}", path.display()))?,
    );
    if !canonical.is_dir() {
        return Err(format!(
            "model root is not a directory: {}",
            canonical.display()
        ));
    }
    let mut config = load_config()?;
    if !config.model_roots.contains(&canonical) {
        config.model_roots.push(canonical);
    }
    write_config(&config)
}

#[tauri::command]
fn add_app_profile(profile: AppProfile) -> Result<(), String> {
    if profile.name.trim().is_empty() || profile.command.trim().is_empty() {
        return Err("app name and command are required".into());
    }
    let mut config = load_config()?;
    if let Some(existing) = config.apps.iter_mut().find(|app| app.id == profile.id) {
        *existing = profile;
    } else {
        config.apps.push(profile);
    }
    write_config(&config)
}

#[tauri::command]
fn launch_terminal(
    request: LaunchRequest,
    app: AppHandle,
    state: State<'_, StudioState>,
) -> Result<String, String> {
    if request.role.as_deref() == Some("model")
        && state.sweep.current()?.is_some_and(|status| {
            matches!(
                status.state.as_str(),
                "preparing" | "running" | "cancelling"
            )
        })
    {
        return Err("a model cannot be started while a sweep owns the GPUs".into());
    }
    spawn_terminal(request, app, state.inner())
}

fn configure_hermes(command: &str, endpoint: &ModelEndpoint) -> Result<(), String> {
    let context = endpoint.context.to_string();
    let updates = [
        ("model.default", endpoint.model_id.as_str()),
        ("model.provider", "llamacpp"),
        ("model.base_url", endpoint.base_url.as_str()),
        ("model.api_key", endpoint.api_key.as_str()),
        ("model.context_length", context.as_str()),
    ];
    for (key, value) in updates {
        let status = process_command(command, &["config", "set", key, value])
            .status()
            .map_err(|error| format!("failed to configure Hermes field {key}: {error}"))?;
        if !status.success() {
            return Err(format!("Hermes rejected model configuration field {key}"));
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(crate) fn path_within_appdir(path: &str, appdir: &str) -> bool {
    let trimmed_appdir = appdir.trim_end_matches('/');
    if trimmed_appdir.is_empty() {
        return false;
    }
    let trimmed_path = path.trim_end_matches('/');
    trimmed_path == trimmed_appdir
        || trimmed_path
            .strip_prefix(trimmed_appdir)
            .is_some_and(|rest| rest.starts_with('/'))
}

#[cfg(target_os = "linux")]
pub(crate) fn sanitized_appimage_env_changes(
    appdir: Option<&str>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Vec<(&'static str, Option<String>)> {
    let Some(appdir) = appdir.map(str::trim).filter(|value| !value.is_empty()) else {
        return Vec::new();
    };
    let mut changes = Vec::new();

    // AppImage's AppRun sets PYTHONHOME="$APPDIR/usr/" without bundling a
    // Python standard library, causing host python3 to crash with
    // "ModuleNotFoundError: No module named 'encodings'".
    if let Some(python_home) = lookup("PYTHONHOME") {
        if path_within_appdir(&python_home, appdir) {
            changes.push(("PYTHONHOME", None));
        }
    }

    // Strip AppDir-internal paths that AppRun prepends for the GUI wrapper
    // while preserving any host user entries. ESE's bundled llama-server uses
    // $ORIGIN RPATH and tools/ese.py prepends its own build/bin directory to
    // LD_LIBRARY_PATH, so removing $APPDIR/usr/lib prevents Ubuntu GUI libs
    // from shadowing host libraries on other distros (e.g. Arch/EndeavourOS).
    for key in [
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "PERLLIB",
        "QT_PLUGIN_PATH",
        "GTK_PATH",
        "GSETTINGS_SCHEMA_DIR",
        "GIO_EXTRA_MODULES",
    ] {
        let Some(value) = lookup(key) else {
            continue;
        };
        let parts: Vec<&str> = value.split(':').collect();
        let had_appdir = parts
            .iter()
            .any(|part| !part.is_empty() && path_within_appdir(part, appdir));
        if !had_appdir {
            continue;
        }
        let filtered: Vec<&str> = parts
            .into_iter()
            .filter(|part| !part.is_empty() && !path_within_appdir(part, appdir))
            .collect();
        if filtered.is_empty() {
            changes.push((key, None));
        } else {
            changes.push((key, Some(filtered.join(":"))));
        }
    }

    changes
}

pub(crate) fn sanitize_process_command(command: &mut ProcessCommand) {
    #[cfg(target_os = "linux")]
    {
        let appdir = std::env::var("APPDIR").ok();
        for (key, value) in
            sanitized_appimage_env_changes(appdir.as_deref(), |name| std::env::var(name).ok())
        {
            match value {
                Some(replacement) => {
                    command.env(key, replacement);
                }
                None => {
                    command.env_remove(key);
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = command;
    }
}

pub(crate) fn kill_process_tree(pid: u32) {
    #[cfg(target_os = "windows")]
    {
        let mut command = ProcessCommand::new("taskkill.exe");
        sanitize_process_command(&mut command);
        let _ = command
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
    }
}

pub(crate) fn resolve_nvidia_smi() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        let mut candidates = Vec::new();
        if let Some(paths) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&paths) {
                candidates.push(dir.join("nvidia-smi.exe"));
            }
        }
        let sys_root = std::env::var_os("SystemRoot")
            .or_else(|| std::env::var_os("WINDIR"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        candidates.push(sys_root.join("System32").join("nvidia-smi.exe"));
        let program_files = std::env::var_os("ProgramFiles")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"));
        candidates.push(
            program_files
                .join("NVIDIA Corporation")
                .join("NVSMI")
                .join("nvidia-smi.exe"),
        );
        candidates
            .into_iter()
            .find(|candidate| candidate.is_file())
            .unwrap_or_else(|| PathBuf::from("nvidia-smi"))
    }
    #[cfg(not(target_os = "windows"))]
    {
        PathBuf::from("nvidia-smi")
    }
}

fn is_allowed_external_url(url: &str) -> bool {
    url.starts_with("https://github.com/xero00000/expert-streaming-engine/")
}

#[cfg(target_os = "linux")]
fn sanitize_external_browser_command(command: &mut ProcessCommand) {
    sanitize_process_command(command);
    if let Ok(appdir) = std::env::var("APPDIR") {
        let appdir = appdir.trim();
        if !appdir.is_empty() {
            for key in [
                "XDG_DATA_DIRS",
                "GIO_MODULE_DIR",
                "GDK_PIXBUF_MODULE_FILE",
                "GDK_PIXBUF_MODULEDIR",
            ] {
                let Ok(value) = std::env::var(key) else {
                    continue;
                };
                let parts: Vec<&str> = value.split(':').collect();
                if !parts
                    .iter()
                    .any(|part| !part.is_empty() && path_within_appdir(part, appdir))
                {
                    continue;
                }
                let filtered: Vec<&str> = parts
                    .into_iter()
                    .filter(|part| !part.is_empty() && !path_within_appdir(part, appdir))
                    .collect();
                if filtered.is_empty() {
                    command.env_remove(key);
                } else {
                    command.env(key, filtered.join(":"));
                }
            }
        }
    }
    for key in ["APPDIR", "APPIMAGE", "OWD"] {
        command.env_remove(key);
    }
}

#[tauri::command]
fn open_external_url(url: String, app: AppHandle) -> Result<(), String> {
    if !is_allowed_external_url(&url) {
        return Err("refused to open URL outside the ESE repository".into());
    }
    #[cfg(target_os = "linux")]
    {
        let _ = app;
        let candidates: [(&str, Vec<&str>); 3] = [
            ("xdg-open", vec![url.as_str()]),
            ("gio", vec!["open", url.as_str()]),
            ("sensible-browser", vec![url.as_str()]),
        ];
        let mut last_error = String::from("no desktop URL opener succeeded");
        for (program, args) in candidates {
            let mut command = ProcessCommand::new(program);
            sanitize_external_browser_command(&mut command);
            command
                .args(&args)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped());
            let Ok(mut child) = command.spawn() else {
                continue;
            };
            thread::sleep(Duration::from_millis(120));
            match child.try_wait() {
                Ok(None) => return Ok(()),
                Ok(Some(status)) if status.success() => return Ok(()),
                Ok(Some(status)) => {
                    let mut stderr = String::new();
                    if let Some(mut pipe) = child.stderr.take() {
                        let _ = pipe.read_to_string(&mut stderr);
                    }
                    let detail = stderr.trim();
                    last_error = if detail.is_empty() {
                        format!("{program} exited with {status}")
                    } else {
                        format!("{program} exited with {status}: {detail}")
                    };
                }
                Err(error) => {
                    last_error = format!("failed checking {program}: {error}");
                }
            }
        }
        Err(last_error)
    }
    #[cfg(not(target_os = "linux"))]
    {
        use tauri_plugin_opener::OpenerExt;
        app.opener()
            .open_url(&url, None::<&str>)
            .map_err(|error| error.to_string())
    }
}

#[cfg(not(target_os = "android"))]
fn sanitize_pty_command(command: &mut CommandBuilder) {
    #[cfg(target_os = "linux")]
    {
        let appdir = std::env::var("APPDIR").ok();
        for (key, value) in
            sanitized_appimage_env_changes(appdir.as_deref(), |name| std::env::var(name).ok())
        {
            match value {
                Some(replacement) => command.env(key, replacement),
                None => command.env_remove(key),
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = command;
    }
}

pub(crate) fn process_command(command: &str, arguments: &[&str]) -> ProcessCommand {
    #[cfg(target_os = "windows")]
    if Path::new(command).extension().is_some_and(|extension| {
        extension.eq_ignore_ascii_case("cmd") || extension.eq_ignore_ascii_case("bat")
    }) {
        let mut process = ProcessCommand::new("cmd.exe");
        sanitize_process_command(&mut process);
        process.args(["/d", "/s", "/c"]);
        process.arg(windows_command_line(command, arguments.iter().copied()));
        return process;
    }
    let mut process = ProcessCommand::new(command);
    sanitize_process_command(&mut process);
    process.args(arguments);
    process
}

#[cfg(target_os = "windows")]
fn windows_command_line<'a>(command: &'a str, arguments: impl Iterator<Item = &'a str>) -> String {
    std::iter::once(command)
        .chain(arguments)
        .map(|value| format!("\"{}\"", value.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" ")
}

fn server_props(base_url: &str) -> Option<serde_json::Value> {
    server_get_json(base_url, "/props")
}

pub(crate) fn server_get_json(base_url: &str, path: &str) -> Option<serde_json::Value> {
    let authority = base_url
        .strip_prefix("http://")?
        .split('/')
        .next()
        .filter(|value| !value.is_empty())?;
    let address = authority.to_socket_addrs().ok()?.next()?;
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(2)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(2))).ok()?;
    stream
        .set_write_timeout(Some(Duration::from_secs(2)))
        .ok()?;
    stream
        .write_all(
            format!("GET {path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n\r\n")
                .as_bytes(),
        )
        .ok()?;
    let mut response = String::new();
    stream.read_to_string(&mut response).ok()?;
    let (_, body) = response.split_once("\r\n\r\n")?;
    serde_json::from_str(body).ok()
}

#[cfg(target_os = "linux")]
fn argument_value(arguments: &[String], flags: &[&str]) -> Option<String> {
    arguments
        .windows(2)
        .find_map(|pair| flags.contains(&pair[0].as_str()).then(|| pair[1].clone()))
}

fn refresh_model_endpoint(endpoint: &mut ModelEndpoint) -> bool {
    let props = server_props(&endpoint.base_url);
    if let Some(props) = &props {
        endpoint.context = props
            .get("n_ctx")
            .or_else(|| props.pointer("/default_generation_settings/n_ctx"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(endpoint.context);
        if let Some(model_id) = props
            .get("model_alias")
            .or_else(|| props.get("model_path"))
            .and_then(serde_json::Value::as_str)
        {
            endpoint.model_id = model_id.into();
        }
        endpoint.resource_plan = props.get("resource_plan").cloned();
    }

    #[cfg(target_os = "linux")]
    {
        let model_path = endpoint.model_path.to_string_lossy();
        let matching_arguments = llama_server_pids().into_iter().find_map(|pid| {
            let bytes = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
            let arguments = bytes
                .split(|byte| *byte == 0)
                .filter(|value| !value.is_empty())
                .map(|value| String::from_utf8_lossy(value).into_owned())
                .collect::<Vec<_>>();
            arguments
                .iter()
                .any(|argument| argument == model_path.as_ref())
                .then_some(arguments)
        });
        let Some(arguments) = matching_arguments else {
            return props.is_some();
        };
        if let Some(context) =
            argument_value(&arguments, &["-c", "--ctx-size"]).and_then(|value| value.parse().ok())
        {
            endpoint.context = context;
        }
        let key_type = argument_value(&arguments, &["-ctk", "--cache-type-k"]);
        let value_type = argument_value(&arguments, &["-ctv", "--cache-type-v"]);
        endpoint.kv_type = match (key_type, value_type) {
            (Some(key), Some(value)) if key != value => Some(format!("{key}/{value}")),
            (Some(key), _) => Some(key),
            (_, Some(value)) => Some(value),
            _ => endpoint.kv_type.take(),
        };
        endpoint.batch_size = argument_value(&arguments, &["-b", "--batch-size"])
            .and_then(|value| value.parse().ok())
            .or(endpoint.batch_size);
        endpoint.ubatch_size = argument_value(&arguments, &["-ub", "--ubatch-size"])
            .and_then(|value| value.parse().ok())
            .or(endpoint.ubatch_size);
        endpoint.slots = argument_value(&arguments, &["-np", "--parallel"])
            .and_then(|value| value.parse().ok())
            .unwrap_or(endpoint.slots);
    }
    props.is_some()
}

#[cfg(not(target_os = "android"))]
fn apply_model_environment(command: &mut CommandBuilder, endpoint: &ModelEndpoint) {
    let context = endpoint.context.to_string();
    let model_path = endpoint.model_path.to_string_lossy();
    let variables = [
        ("OPENAI_BASE_URL", endpoint.base_url.as_str()),
        ("OPENAI_API_KEY", endpoint.api_key.as_str()),
        ("OPENAI_MODEL", endpoint.model_id.as_str()),
        ("LLM_MODEL", endpoint.model_id.as_str()),
        ("LLM_CONTEXT_LENGTH", context.as_str()),
        ("HERMES_INFERENCE_MODEL", endpoint.model_id.as_str()),
        ("ESE_ENDPOINT", endpoint.base_url.as_str()),
        ("ESE_API_KEY", endpoint.api_key.as_str()),
        ("ESE_MODEL_ID", endpoint.model_id.as_str()),
        ("ESE_MODEL_PATH", model_path.as_ref()),
        ("ESE_MODEL_CONTEXT", context.as_str()),
    ];
    for (key, value) in variables {
        command.env(key, value);
    }
    for (key, value) in [
        ("ESE_MODEL_ARCHITECTURE", endpoint.architecture.as_deref()),
        ("ESE_MODEL_QUANTIZATION", endpoint.quantization.as_deref()),
        ("ESE_KV_TYPE", endpoint.kv_type.as_deref()),
    ] {
        if let Some(value) = value {
            command.env(key, value);
        }
    }
    if let Some(batch_size) = endpoint.batch_size {
        command.env("ESE_BATCH_SIZE", batch_size.to_string());
    }
    if let Some(ubatch_size) = endpoint.ubatch_size {
        command.env("ESE_UBATCH_SIZE", ubatch_size.to_string());
    }
    command.env("ESE_CONCURRENT_SESSIONS", endpoint.slots.to_string());
    if let Some(resource_plan) = &endpoint.resource_plan {
        command.env("ESE_RESOURCE_PLAN_JSON", resource_plan.to_string());
    }
    if let Ok(model_info) = serde_json::to_string(endpoint) {
        command.env("ESE_MODEL_INFO_JSON", model_info);
    }
}

fn spawn_terminal(
    request: LaunchRequest,
    app: AppHandle,
    state: &StudioState,
) -> Result<String, String> {
    if request.role.as_deref() == Some("model") {
        if let Some(existing) = state
            .active_model
            .lock()
            .map_err(|_| "model state is poisoned")?
            .take()
        {
            stop_session(&existing.session_id, state)?;
        }
    }
    let endpoint = if request.role.as_deref() == Some("model") {
        Some(
            request
                .model_endpoint
                .clone()
                .ok_or_else(|| "model launch is missing endpoint metadata".to_string())?,
        )
    } else if request.endpoint_aware {
        let mut active = state
            .active_model
            .lock()
            .map_err(|_| "model state is poisoned")?;
        let model = active
            .as_mut()
            .ok_or_else(|| "start a model before launching an endpoint-aware app".to_string())?;
        refresh_model_endpoint(&mut model.endpoint);
        Some(model.endpoint.clone())
    } else {
        None
    };
    if request.app_id.as_deref() == Some("hermes") {
        configure_hermes(
            &request.command,
            endpoint
                .as_ref()
                .ok_or_else(|| "Hermes requires an active model endpoint".to_string())?,
        )?;
    }
    let resolved_command = resolve_terminal_command(&request.command)?;
    let session_id = Uuid::new_v4().to_string();
    #[cfg(not(target_os = "android"))]
    let (mut reader, session_value) = {
        let pair = native_pty_system()
            .openpty(PtySize {
                rows: request.rows.unwrap_or(30),
                cols: request.columns.unwrap_or(100),
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|error| error.to_string())?;
        let mut command = terminal_command(&resolved_command, &request.args);
        if request.app_id.as_deref() == Some("ese-agent") {
            if let Some(agent_dir) = locate_ese_agent_package_dir() {
                let mut paths = vec![agent_dir];
                if let Some(existing) = std::env::var_os("PYTHONPATH") {
                    paths.extend(std::env::split_paths(&existing));
                }
                if let Ok(joined) = std::env::join_paths(paths) {
                    command.env("PYTHONPATH", joined.to_string_lossy().into_owned());
                }
            }
        }
        if let Some(endpoint) = &endpoint {
            apply_model_environment(&mut command, endpoint);
        }
        if let Some(directory) = &request.working_directory {
            command.cwd(directory);
        }
        let child = pair
            .slave
            .spawn_command(command)
            .map_err(|error| error.to_string())?;
        drop(pair.slave);
        let reader = pair
            .master
            .try_clone_reader()
            .map_err(|error| error.to_string())?;
        let writer = pair
            .master
            .take_writer()
            .map_err(|error| error.to_string())?;
        (
            reader,
            TerminalSession {
                master: pair.master,
                child,
                writer,
            },
        )
    };
    #[cfg(target_os = "android")]
    let (mut reader, session_value) = {
        let mut command = ProcessCommand::new(&resolved_command);
        command.args(&request.args);
        if let Some(directory) = &request.working_directory {
            command.current_dir(directory);
        }
        if let Some(lib_dir) = hotspot::android_native_lib_dir() {
            let s = lib_dir.to_string_lossy().into_owned();
            command.env(
                "LD_LIBRARY_PATH",
                format!(
                    "{s}:/data/local/tmp/ese:/data/local/tmp/ese/qnn:/system/lib64:/vendor/lib64"
                ),
            );
            command.env(
                "ADSP_LIBRARY_PATH",
                format!("{s};/data/local/tmp/ese/qnn;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"),
            );
        }
        command
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        let mut child = command.spawn().map_err(|error| error.to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "failed to capture process stdout".to_string())?;
        let writer = child.stdin.take();
        (stdout, TerminalSession { child, writer })
    };
    state
        .terminals
        .lock()
        .map_err(|_| "terminal state is poisoned")?
        .insert(session_id.clone(), session_value);
    if request.role.as_deref() == Some("model") {
        *state
            .active_model
            .lock()
            .map_err(|_| "model state is poisoned")? = Some(ManagedModel {
            session_id: session_id.clone(),
            request,
            endpoint: endpoint.expect("model endpoint was validated"),
        });
    }
    let output_id = session_id.clone();
    thread::spawn(move || {
        let mut buffer = [0_u8; 8192];
        while let Ok(count) = reader.read(&mut buffer) {
            if count == 0 {
                break;
            }
            let _ = app.emit(
                "terminal-output",
                TerminalOutput {
                    session_id: output_id.clone(),
                    data: String::from_utf8_lossy(&buffer[..count]).into_owned(),
                },
            );
        }
        let managed_state = app.state::<StudioState>();
        if let Ok(mut terminals) = managed_state.terminals.lock() {
            terminals.remove(&output_id);
        }
        if let Ok(mut active) = managed_state.active_model.lock() {
            if active
                .as_ref()
                .is_some_and(|model| model.session_id == output_id)
            {
                *active = None;
            }
        }
        let _ = app.emit("terminal-exit", output_id);
    });
    Ok(session_id)
}

#[cfg(not(target_os = "android"))]
fn terminal_command(command: &str, arguments: &[String]) -> CommandBuilder {
    #[cfg(target_os = "windows")]
    if Path::new(command).extension().is_some_and(|extension| {
        extension.eq_ignore_ascii_case("cmd") || extension.eq_ignore_ascii_case("bat")
    }) {
        let mut builder = CommandBuilder::new("cmd.exe");
        builder.args(["/d", "/s", "/c"]);
        builder.arg(windows_command_line(
            command,
            arguments.iter().map(String::as_str),
        ));
        return builder;
    }
    let mut builder = CommandBuilder::new(command);
    sanitize_pty_command(&mut builder);
    builder.args(arguments);
    builder
}

#[tauri::command]
fn write_terminal(
    session_id: String,
    data: String,
    state: State<'_, StudioState>,
) -> Result<(), String> {
    let mut terminals = state
        .terminals
        .lock()
        .map_err(|_| "terminal state is poisoned")?;
    let session = terminals
        .get_mut(&session_id)
        .ok_or_else(|| "terminal session not found".to_string())?;
    #[cfg(not(target_os = "android"))]
    {
        session
            .writer
            .write_all(data.as_bytes())
            .map_err(|error| error.to_string())?;
        session.writer.flush().map_err(|error| error.to_string())
    }
    #[cfg(target_os = "android")]
    {
        if let Some(writer) = session.writer.as_mut() {
            writer
                .write_all(data.as_bytes())
                .map_err(|error| error.to_string())?;
            writer.flush().map_err(|error| error.to_string())?;
        }
        Ok(())
    }
}

#[tauri::command]
fn resize_terminal(
    session_id: String,
    columns: u16,
    rows: u16,
    state: State<'_, StudioState>,
) -> Result<(), String> {
    #[cfg(target_os = "android")]
    {
        let _ = (session_id, columns, rows, state);
        return Ok(());
    }
    #[cfg(not(target_os = "android"))]
    {
        let terminals = state
            .terminals
            .lock()
            .map_err(|_| "terminal state is poisoned")?;
        let session = terminals
            .get(&session_id)
            .ok_or_else(|| "terminal session not found".to_string())?;
        session
            .master
            .resize(PtySize {
                rows,
                cols: columns,
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|error| error.to_string())
    }
}

#[tauri::command]
fn stop_terminal(session_id: String, state: State<'_, StudioState>) -> Result<(), String> {
    stop_session(&session_id, state.inner())
}

fn stop_session(session_id: &str, state: &StudioState) -> Result<(), String> {
    let mut session = state
        .terminals
        .lock()
        .map_err(|_| "terminal state is poisoned")?
        .remove(session_id)
        .ok_or_else(|| "terminal session not found".to_string())?;
    #[cfg(target_os = "windows")]
    {
        if let Some(pid) = session.child.process_id() {
            kill_process_tree(pid);
        }
        let _ = session.child.kill();
    }
    #[cfg(not(target_os = "windows"))]
    {
        session.child.kill().map_err(|error| error.to_string())?;
    }
    let _ = session.child.wait();
    if let Ok(mut active) = state.active_model.lock() {
        if active
            .as_ref()
            .is_some_and(|model| model.session_id == session_id)
        {
            *active = None;
        }
    }
    Ok(())
}

#[tauri::command]
fn plan_sweep(request: SweepRequest) -> Result<SweepPlan, String> {
    sweep::plan(&request)
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct RestoredTerminal {
    session_id: String,
    name: String,
    command: String,
}

#[tauri::command]
fn get_sweep_status(state: State<'_, StudioState>) -> Result<Option<SweepStatus>, String> {
    state.sweep.current()
}

#[tauri::command]
fn cancel_sweep(state: State<'_, StudioState>) {
    state.sweep.cancel();
}

#[tauri::command]
fn promote_sweep(state: State<'_, StudioState>) -> Result<ModelProfile, String> {
    let status = state
        .sweep
        .current()?
        .ok_or_else(|| "no sweep result is available".to_string())?;
    if status.state != "complete" {
        return Err("only a completed sweep can be applied".into());
    }

    let context = status
        .promoted_context
        .ok_or_else(|| "the completed sweep has no promoted context".to_string())?;
    let kv_type = status
        .best_kv_type
        .clone()
        .ok_or_else(|| "the completed sweep has no stable KV result".to_string())?;
    let batch_size = status
        .best_batch_size
        .ok_or_else(|| "the completed sweep has no stable batch result".to_string())?;
    let slots = status.best_slots.unwrap_or(1);
    let tensor_split = status
        .results
        .iter()
        .find(|result| {
            result.stable
                && result.context == context
                && result.kv_type == kv_type
                && result.batch_size == batch_size
                && result.slots == slots
        })
        .and_then(|result| result.tensor_split.clone());
    let path = status.request.model_path.clone();

    let mut config = load_config()?;
    let discovered = discover_models(&config)
        .into_iter()
        .find(|model| model.path == path);
    let mut profile = discovered.unwrap_or_else(|| ModelProfile {
        id: model_id(&path),
        name: model_name(&path),
        path: path.clone(),
        size_bytes: fs::metadata(&path).ok().map(|metadata| metadata.len()),
        available: path.is_file(),
        architecture: None,
        quantization: infer_quantization(&path),
        context: None,
        trained_context: None,
        context_configured: false,
        kv_type: None,
        batch_size: None,
        ubatch_size: None,
        tensor_split: None,
        memory_policy: None,
        gpu_layers: None,
        slots: None,
        launch_config: None,
        custom_flags_enabled: false,
        custom_flags_text: None,
        launch_profile_path: None,
        runtime_support: None,
        source: "discovered".into(),
    });
    profile.context = Some(context);
    profile.context_configured = true;
    profile.kv_type = Some(kv_type.clone());
    profile.batch_size = Some(batch_size);
    profile.ubatch_size = Some(batch_size.min(512));
    profile.tensor_split = tensor_split.clone();
    profile.slots = Some(slots);
    profile.source = "sweep".into();

    let mut flags_parts = vec![
        format!("-c {context}"),
        format!("--slots {slots}"),
        format!("--kv {kv_type}"),
        format!("--batch-size {batch_size}"),
        format!("--ubatch-size {}", batch_size.min(512)),
    ];
    if let Some(split) = &tensor_split {
        flags_parts.push(format!("--tensor-split {split}"));
    }
    let flags_doc = format!(
        "# ESE Launch Profile — {}\n# Promoted by ESE Studio Config Sweeper\n{}\n",
        profile.name,
        flags_parts.join(" ")
    );
    if let Ok(stored_path) = launch_profile_file_path(&profile.id) {
        if write_launch_profile_atomic(&stored_path, &flags_doc).is_ok() {
            profile.launch_profile_path = Some(stored_path);
        }
    }

    config.models.retain(|model| model.path != path);
    config.models.push(profile.clone());
    write_config(&config)?;
    Ok(profile)
}

#[tauri::command]
fn start_sweep(
    request: SweepRequest,
    confirmed: bool,
    app: AppHandle,
    state: State<'_, StudioState>,
) -> Result<SweepStatus, String> {
    if !confirmed {
        return Err("exclusive GPU access must be confirmed before starting a sweep".into());
    }

    let restore = state
        .active_model
        .lock()
        .map_err(|_| "model state is poisoned")?
        .clone();
    let restore_terminal = restore.as_ref().and_then(|model| {
        if model.session_id == "hotspot" {
            None
        } else {
            Some(model.clone())
        }
    });
    if let Some(model) = &restore {
        if model.session_id == "hotspot" {
            let _ = state.hotspot.stop();
            if let Ok(mut active) = state.active_model.lock() {
                if active.as_ref().is_some_and(|m| m.session_id == "hotspot") {
                    *active = None;
                }
            }
        } else {
            stop_session(&model.session_id, state.inner())?;
        }
        thread::sleep(Duration::from_millis(500));
    }
    if let Some(pid) = llama_server_pids().first() {
        if let Some(model) = restore_terminal.clone() {
            let _ = spawn_terminal(model.request, app.clone(), state.inner());
        }
        return Err(format!(
            "llama-server process {pid} is not managed by Studio; stop it before running an exclusive sweep"
        ));
    }
    if let Some(blocker_message) = gpu_blocker_message() {
        if let Some(model) = restore_terminal.clone() {
            let _ = spawn_terminal(model.request, app.clone(), state.inner());
        }
        return Err(blocker_message);
    }

    let ese_binary = locate_ese(Some(&app))
        .ok_or_else(|| "ESE launcher was not found in PATH or the Studio bundle".to_string())?;
    let checkpoint_root = app_config_dir()?.join("sweeps");
    let status = match state
        .sweep
        .start(request, ese_binary, checkpoint_root, app.clone())
    {
        Ok(status) => status,
        Err(error) => {
            if let Some(model) = restore_terminal {
                let _ = spawn_terminal(model.request, app, state.inner());
            }
            return Err(error);
        }
    };

    let expected_sweep_id = status.id.clone();
    let telemetry_manager = state.sweep.clone();
    let telemetry_sweep_id = expected_sweep_id.clone();
    thread::spawn(move || loop {
        thread::sleep(Duration::from_millis(500));
        let Ok(Some(completed)) = telemetry_manager.current() else {
            break;
        };
        if completed.id != telemetry_sweep_id {
            break;
        }
        match completed.state.as_str() {
            "complete" => {
                if load_config().is_ok_and(|config| config.help_improve_ese) {
                    let _ = telemetry::queue_and_upload(&completed);
                }
                break;
            }
            "failed" | "cancelled" => break,
            _ => {}
        }
    });

    if let Some(model) = restore_terminal {
        let watcher_app = app.clone();
        let manager = state.sweep.clone();
        let restore_sweep_id = expected_sweep_id;
        thread::spawn(move || loop {
            thread::sleep(Duration::from_millis(500));
            let Ok(Some(status)) = manager.current() else {
                break;
            };
            if status.id != restore_sweep_id {
                break;
            }
            if matches!(status.state.as_str(), "complete" | "failed" | "cancelled") {
                let managed_state = watcher_app.state::<StudioState>();
                if let Ok(session_id) = spawn_terminal(
                    model.request.clone(),
                    watcher_app.clone(),
                    managed_state.inner(),
                ) {
                    let model_path = model
                        .request
                        .args
                        .get(1)
                        .map(PathBuf::from)
                        .unwrap_or_default();
                    let _ = watcher_app.emit(
                        "terminal-restored",
                        RestoredTerminal {
                            session_id,
                            name: format!("Serving · {}", model_name(&model_path)),
                            command: model.request.command.clone(),
                        },
                    );
                }
                break;
            }
        });
    }
    Ok(status)
}

const GPU_BLOCKER_THRESHOLD_MIB: u64 = 512;

fn parse_gpu_consumers(output: &str) -> Vec<(u32, String, u64)> {
    let mut consumers: HashMap<u32, (String, u64)> = HashMap::new();
    for line in output.lines() {
        let mut fields = line.splitn(3, ',').map(str::trim);
        let (Some(pid), Some(name), Some(memory)) = (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let (Ok(pid), Ok(memory_mib)) = (pid.parse::<u32>(), memory.parse::<u64>()) else {
            continue;
        };
        let entry = consumers.entry(pid).or_insert_with(|| (name.to_owned(), 0));
        entry.1 = entry.1.saturating_add(memory_mib);
    }
    let current_pid = std::process::id();
    let mut blockers = consumers
        .into_iter()
        .filter(|(pid, (_, memory_mib))| {
            *pid != current_pid && *memory_mib >= GPU_BLOCKER_THRESHOLD_MIB
        })
        .map(|(pid, (name, memory_mib))| (pid, name, memory_mib))
        .collect::<Vec<_>>();
    blockers.sort_by_key(|blocker| std::cmp::Reverse(blocker.2));
    blockers
}

fn external_gpu_consumers() -> Vec<(u32, String, u64)> {
    let mut command = ProcessCommand::new(resolve_nvidia_smi());
    sanitize_process_command(&mut command);
    command
        .args([
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| parse_gpu_consumers(&String::from_utf8_lossy(&output.stdout)))
        .unwrap_or_default()
}

fn gpu_blocker_message() -> Option<String> {
    let blockers = external_gpu_consumers();
    if blockers.is_empty() {
        return None;
    }
    let details = blockers
        .iter()
        .map(|(pid, name, memory_mib)| {
            format!("{name} (PID {pid}, {:.1} GiB)", *memory_mib as f64 / 1024.0)
        })
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "GPU benchmark preflight blocked by active CUDA workloads: {details}. Pause or stop them, then retry the sweep"
    ))
}

#[cfg(target_os = "linux")]
fn llama_server_pids() -> Vec<u32> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .filter_map(|entry| entry.file_name().to_string_lossy().parse::<u32>().ok())
        .filter(|pid| {
            let is_server = fs::read_to_string(format!("/proc/{pid}/comm"))
                .is_ok_and(|name| name.trim() == "llama-server");
            let is_zombie = fs::read_to_string(format!("/proc/{pid}/stat"))
                .ok()
                .is_some_and(|stat| {
                    stat.rsplit_once(')')
                        .is_some_and(|(_, remainder)| remainder.trim_start().starts_with('Z'))
                });
            is_server && !is_zombie
        })
        .collect()
}

#[cfg(target_os = "windows")]
fn llama_server_pids() -> Vec<u32> {
    let mut command = ProcessCommand::new("tasklist.exe");
    sanitize_process_command(&mut command);
    let output = command
        .args(["/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"])
        .output();
    let Ok(output) = output else {
        return Vec::new();
    };
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| {
            let fields = line
                .trim()
                .trim_matches('"')
                .split("\",\"")
                .collect::<Vec<_>>();
            (fields
                .first()
                .is_some_and(|name| name.eq_ignore_ascii_case("llama-server.exe")))
            .then(|| fields.get(1)?.replace(',', "").parse().ok())
            .flatten()
        })
        .collect()
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn llama_server_pids() -> Vec<u32> {
    Vec::new()
}

#[tauri::command]
fn get_hotspot_status(state: State<'_, StudioState>) -> HotspotStatus {
    state.hotspot.status()
}

#[tauri::command]
fn start_hotspot(
    request: HotspotStartRequest,
    app: AppHandle,
    state: State<'_, StudioState>,
) -> Result<HotspotStatus, String> {
    let ese_binary = locate_ese(Some(&app));
    let status = state
        .hotspot
        .start(request.clone(), ese_binary.as_deref(), app.clone())?;
    #[cfg(not(target_os = "android"))]
    if request.remote_agent_enabled {
        let remote_port =
            if request.remote_control_port == 0 || request.remote_control_port == request.port {
                if request.port == lan_remote::DEFAULT_LAN_REMOTE_PORT {
                    request.port.saturating_add(1)
                } else {
                    lan_remote::DEFAULT_LAN_REMOTE_PORT
                }
            } else {
                request.remote_control_port
            };
        let _ = state.lan_remote.start_desktop(
            LanRemoteStartRequest {
                port: remote_port,
                host: request.host.clone(),
                api_key: request.api_key.clone(),
            },
            app.clone(),
        );
    }
    if let Ok(mut active) = state.active_model.lock() {
        let model_id = request.model_path.to_string_lossy().into_owned();
        *active = Some(ManagedModel {
            session_id: "hotspot".into(),
            request: LaunchRequest {
                command: "llama-server".into(),
                args: Vec::new(),
                working_directory: None,
                columns: None,
                rows: None,
                role: Some("model".into()),
                app_id: None,
                endpoint_aware: false,
                model_endpoint: None,
            },
            endpoint: ModelEndpoint {
                base_url: format!("http://127.0.0.1:{}/v1", request.port),
                api_key: request
                    .api_key
                    .clone()
                    .filter(|k| !k.trim().is_empty())
                    .unwrap_or_else(|| "sk-local-placeholder".into()),
                model_id,
                model_path: request.model_path,
                context: u64::from(request.context_size),
                architecture: None,
                quantization: None,
                kv_type: Some(request.kv_cache_type.clone()),
                batch_size: Some(512),
                ubatch_size: Some(256),
                slots: 1,
                resource_plan: None,
            },
        });
    }
    Ok(status)
}

#[tauri::command]
fn stop_hotspot(state: State<'_, StudioState>) -> Result<HotspotStatus, String> {
    let status = state.hotspot.stop()?;
    if let Ok(mut active) = state.active_model.lock() {
        if active
            .as_ref()
            .is_some_and(|model| model.session_id == "hotspot")
        {
            *active = None;
        }
    }
    Ok(status)
}

#[tauri::command]
fn launch_hermes_mobile() -> Result<String, String> {
    hotspot::launch_hermes_mobile_app()
}

#[tauri::command]
fn list_hotspot_profiles(app: AppHandle) -> Result<Vec<hotspot::HotspotModelProfile>, String> {
    hotspot::list_hotspot_profiles_for_app(&app)
}

#[tauri::command]
fn save_hotspot_profile(
    app: AppHandle,
    profile: hotspot::HotspotModelProfile,
) -> Result<Vec<hotspot::HotspotModelProfile>, String> {
    hotspot::save_hotspot_profile_for_app(&app, profile)
}

#[tauri::command]
fn delete_hotspot_profile(
    app: AppHandle,
    model_path: String,
) -> Result<Vec<hotspot::HotspotModelProfile>, String> {
    hotspot::delete_hotspot_profile_for_app(&app, &model_path)
}

#[tauri::command]
fn agent_configure(
    request: AgentConfigureRequest,
    app: AppHandle,
    state: State<'_, StudioState>,
) -> Result<(), String> {
    state.agent.configure(&app, &request)
}

#[tauri::command]
fn agent_send(
    id: String,
    prompt: String,
    app: AppHandle,
    state: State<'_, StudioState>,
) -> Result<(), String> {
    state
        .agent
        .start_turn(&app, None, Some(id), prompt, None)
        .map(|_| ())
}

#[tauri::command]
fn agent_approve(
    id: String,
    allow: bool,
    app: AppHandle,
    state: State<'_, StudioState>,
) -> Result<(), String> {
    state.agent.approve_tool(&app, &id, allow)
}

#[tauri::command]
fn agent_cancel(app: AppHandle, state: State<'_, StudioState>) -> Result<(), String> {
    state.agent.cancel_turn(&app)
}

#[tauri::command]
fn agent_clear(app: AppHandle, state: State<'_, StudioState>) -> Result<(), String> {
    state.agent.new_session(&app, None).map(|_| ())
}

#[tauri::command]
fn agent_list_memory(app: AppHandle, state: State<'_, StudioState>) -> Result<(), String> {
    let command = agent::build_simple_command("list_memory");
    state.agent.send_command(&app, &command)
}

#[tauri::command]
fn agent_clear_memory(app: AppHandle, state: State<'_, StudioState>) -> Result<(), String> {
    let command = agent::build_simple_command("clear_memory");
    state.agent.send_command(&app, &command)
}

#[tauri::command]
fn agent_stop(state: State<'_, StudioState>) -> Result<(), String> {
    state.agent.stop()
}

#[tauri::command]
fn get_lan_remote_status(state: State<'_, StudioState>) -> LanRemoteStatus {
    state.lan_remote.status()
}

#[tauri::command]
fn start_lan_remote(
    request: LanRemoteStartRequest,
    app: AppHandle,
    state: State<'_, StudioState>,
) -> Result<LanRemoteStatus, String> {
    state.lan_remote.start_desktop(request, app)
}

#[tauri::command]
fn stop_lan_remote(state: State<'_, StudioState>) -> Result<LanRemoteStatus, String> {
    state.lan_remote.stop()
}

#[tauri::command]
fn rotate_lan_remote_pin(state: State<'_, StudioState>) -> LanRemoteStatus {
    state.lan_remote.rotate_pin()
}

#[tauri::command]
fn revoke_lan_remote_clients(state: State<'_, StudioState>) -> LanRemoteStatus {
    state.lan_remote.revoke_clients()
}

#[tauri::command]
async fn lan_remote_ping(base_url: String) -> Result<serde_json::Value, String> {
    lan_client::lan_remote_ping_async(base_url).await
}

#[tauri::command]
async fn lan_remote_pair(
    base_url: String,
    pin: String,
    device_name: String,
) -> Result<serde_json::Value, String> {
    lan_client::lan_remote_pair_async(base_url, pin, device_name).await
}

#[tauri::command]
async fn lan_remote_request(
    base_url: String,
    path: String,
    method: String,
    token: Option<String>,
    body: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    lan_client::lan_remote_request_async(base_url, path, method, token, body).await
}

#[tauri::command]
fn lan_remote_stream_start(
    stream_id: String,
    base_url: String,
    token: String,
    since: u64,
    app: AppHandle,
    state: State<'_, StudioState>,
) -> Result<(), String> {
    state
        .lan_client
        .start_stream(stream_id, base_url, token, since, app)
}

#[tauri::command]
fn lan_remote_stream_stop(stream_id: String, state: State<'_, StudioState>) {
    state.lan_client.stop_stream(&stream_id);
}

#[tauri::command]
async fn probe_remote_endpoint(
    base_url: String,
    api_key: Option<String>,
) -> Result<RemoteProbeResult, String> {
    Ok(agent::probe_remote_endpoint_async(base_url, api_key).await)
}

#[tauri::command]
async fn pick_agent_workspace() -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(agent::pick_workspace_directory_blocking)
        .await
        .map_err(|error| format!("Workspace folder picker task failed: {error}"))?
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let builder = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_process::init());
    #[cfg(not(target_os = "android"))]
    let builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    builder
        .setup(|app| {
            if let Ok(dir) = app.path().app_data_dir() {
                let _ = fs::create_dir_all(&dir);
                let _ = APP_DATA_DIR_OVERRIDE.set(dir);
            }
            Ok(())
        })
        .manage(StudioState::default())
        .invoke_handler(tauri::generate_handler![
            get_studio_snapshot,
            search_hf_models,
            get_hf_model_details,
            start_hf_download,
            get_hf_download_status,
            cancel_hf_download,
            save_config,
            save_model_profile,
            open_external_url,
            read_launch_flags_file,
            write_launch_flags_file,
            locate_auto_tuner_script,
            apply_tuner_flags_file,
            set_help_improve_ese,
            get_chat_status,
            get_ese_telemetry,
            start_chat,
            cancel_chat,
            add_model_root,
            add_app_profile,
            launch_terminal,
            write_terminal,
            resize_terminal,
            stop_terminal,
            plan_sweep,
            get_sweep_status,
            start_sweep,
            cancel_sweep,
            promote_sweep,
            get_hotspot_status,
            start_hotspot,
            stop_hotspot,
            launch_hermes_mobile,
            list_hotspot_profiles,
            save_hotspot_profile,
            delete_hotspot_profile,
            agent_configure,
            agent_send,
            agent_approve,
            agent_cancel,
            agent_clear,
            agent_list_memory,
            agent_clear_memory,
            agent_stop,
            probe_remote_endpoint,
            pick_agent_workspace,
            get_lan_remote_status,
            start_lan_remote,
            stop_lan_remote,
            rotate_lan_remote_pin,
            revoke_lan_remote_clients,
            lan_remote_ping,
            lan_remote_pair,
            lan_remote_request,
            lan_remote_stream_start,
            lan_remote_stream_stop
        ])
        .build(tauri::generate_context!())
        .expect("error while building ESE Studio")
        .run(|app_handle, event| {
            if let tauri::RunEvent::Exit = event {
                let state = app_handle.state::<StudioState>();
                state.sweep.cancel();
                let _ = state.hotspot.stop();
                let _ = state.lan_remote.stop();
                state.lan_client.stop_all();
                let _ = state.agent.stop();
                let ids: Vec<String> = state
                    .terminals
                    .lock()
                    .map(|map| map.keys().cloned().collect())
                    .unwrap_or_default();
                for id in ids {
                    let _ = stop_session(&id, state.inner());
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacing_an_existing_config_preserves_the_new_contents() {
        let root = std::env::temp_dir().join(format!("ese-replace-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let destination = root.join("studio.toml");
        let temporary = root.join("studio.tmp");
        fs::write(&destination, "old").unwrap();
        fs::write(&temporary, "new").unwrap();

        replace_file(&temporary, &destination).unwrap();

        assert_eq!(fs::read_to_string(&destination).unwrap(), "new");
        assert!(!temporary.exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn chat_stream_parser_separates_reasoning_and_answer_deltas() {
        assert_eq!(
            chat_delta_chunks(r#"{"choices":[{"delta":{"content":"hello"}}]}"#),
            vec![("hello".into(), false)]
        );
        assert_eq!(
            chat_delta_chunks(
                r#"{"choices":[{"delta":{"reasoning_content":"checking","content":"answer"}}]}"#
            ),
            vec![("checking".into(), true), ("answer".into(), false)]
        );
        assert_eq!(
            chat_delta_chunks(r#"{"choices":[{"delta":{"reasoning":"legacy"}}]}"#),
            vec![("legacy".into(), true)]
        );
        assert!(chat_delta_chunks(r#"{"choices":[{"delta":{"role":"assistant"}}]}"#).is_empty());
        assert!(chat_delta_chunks("not json").is_empty());
    }

    #[test]
    fn quantization_is_inferred_from_common_names() {
        assert_eq!(
            infer_quantization(Path::new("model.Q4_K_M.gguf")).as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(infer_quantization(Path::new("model.gguf")), None);
    }

    #[test]
    fn qwen4exp_runtime_support_is_enabled_for_qwen4_family() {
        for arch in ["QWEN4EXP", "qwen4", "qwen4moe", "qwen4_moe", "qwen4air"] {
            let support = runtime_support_for(Some(arch)).unwrap();
            assert_eq!(support.tier, "supported");
            assert!(support.launchable);
            assert_eq!(support.text, "supported");
            assert_eq!(support.vision, "unsupported");
            assert_eq!(support.mtp, "supported");
        }
        assert!(runtime_support_for(Some("llama")).is_none());
    }

    #[test]
    fn gpu_preflight_aggregates_large_multi_gpu_consumers() {
        let sample = "508393, /opt/comfy/python, 5124\n508393, /opt/comfy/python, 216\n4356, /usr/bin/kwin_wayland, 115\n";
        let blockers = parse_gpu_consumers(sample);
        assert_eq!(blockers, vec![(508393, "/opt/comfy/python".into(), 5340)]);
    }
    #[test]
    fn ids_are_stable_and_safe() {
        assert_eq!(
            model_id(Path::new("/Models/My_Model.Q4.gguf")),
            "models-my-model-q4-gguf"
        );
    }

    #[test]
    fn auxiliary_ggufs_are_not_launchable_models() {
        assert!(!is_launchable_gguf(Path::new("mmproj-F16.gguf")));
        assert!(!is_launchable_gguf(Path::new("model.imatrix.gguf")));
        assert!(is_launchable_gguf(Path::new("model.Q4_K_M.gguf")));
    }

    #[test]
    fn only_the_first_split_gguf_is_a_launchable_model() {
        let first = Path::new("Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf");
        let second = Path::new("Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf");
        assert!(is_launchable_gguf(first));
        assert!(!is_launchable_gguf(second));
        assert_eq!(model_name(first), "Qwen3 8-Flash-Next-UD-IQ1 S");
    }

    #[test]
    fn discovers_real_qwen4exp_as_one_gated_model_when_configured() {
        let Ok(first_shard) = std::env::var("ESE_STUDIO_E2E_MODEL") else {
            return;
        };
        let first_shard = PathBuf::from(first_shard);
        let config = StudioConfig {
            version: 1,
            onboarding_complete: true,
            help_improve_ese: false,
            model_roots: vec![first_shard.parent().unwrap().to_path_buf()],
            models: Vec::new(),
            apps: Vec::new(),
            safe_context_margin: default_safe_margin(),
        };

        let matching: Vec<_> = discover_models(&config)
            .into_iter()
            .filter(|model| model.architecture.as_deref() == Some("qwen4exp"))
            .collect();
        assert_eq!(matching.len(), 1);
        assert_eq!(matching[0].path, first_shard);
        let support = matching[0].runtime_support.as_ref().unwrap();
        assert_eq!(support.tier, "supported");
        assert!(support.launchable);
        assert_eq!(matching[0].context, Some(262_144));
    }

    #[test]
    fn detected_apps_are_added_without_overwriting_user_profiles() {
        let mut configured = vec![AppProfile {
            id: "hermes".into(),
            name: "My Hermes".into(),
            command: "/custom/hermes".into(),
            args: vec!["--tui".into()],
            working_directory: Some(PathBuf::from("/workspace")),
            endpoint_aware: false,
        }];
        let detected = vec![
            AppProfile {
                id: "hermes".into(),
                name: "Hermes".into(),
                command: "/home/me/.local/bin/hermes".into(),
                args: vec!["chat".into()],
                working_directory: None,
                endpoint_aware: true,
            },
            AppProfile {
                id: "codex".into(),
                name: "Codex".into(),
                command: "/usr/bin/codex".into(),
                args: Vec::new(),
                working_directory: None,
                endpoint_aware: true,
            },
        ];

        assert!(merge_detected_apps(&mut configured, detected));
        assert_eq!(configured.len(), 2);
        assert_eq!(configured[0].name, "My Hermes");
        assert_eq!(configured[0].command, "/custom/hermes");
        assert!(!merge_detected_apps(&mut configured, Vec::new()));
    }

    #[test]
    fn endpoint_aware_apps_receive_the_complete_model_handoff() {
        let endpoint = ModelEndpoint {
            base_url: "http://127.0.0.1:8080/v1".into(),
            api_key: "sk-local-placeholder".into(),
            model_id: "/models/model.Q4_K_M.gguf".into(),
            model_path: PathBuf::from("/models/model.Q4_K_M.gguf"),
            context: 65_536,
            architecture: Some("qwen3moe".into()),
            quantization: Some("Q4_K_M".into()),
            kv_type: Some("q8_0".into()),
            batch_size: Some(512),
            ubatch_size: Some(256),
            slots: 2,
            resource_plan: Some(serde_json::json!({"policy": "resident"})),
        };
        let mut command = CommandBuilder::new("agent");
        apply_model_environment(&mut command, &endpoint);

        for (key, expected) in [
            ("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"),
            ("OPENAI_API_KEY", "sk-local-placeholder"),
            ("OPENAI_MODEL", "/models/model.Q4_K_M.gguf"),
            ("ESE_MODEL_PATH", "/models/model.Q4_K_M.gguf"),
            ("ESE_MODEL_CONTEXT", "65536"),
            ("ESE_MODEL_ARCHITECTURE", "qwen3moe"),
            ("ESE_MODEL_QUANTIZATION", "Q4_K_M"),
            ("ESE_KV_TYPE", "q8_0"),
            ("ESE_BATCH_SIZE", "512"),
            ("ESE_UBATCH_SIZE", "256"),
            ("ESE_CONCURRENT_SESSIONS", "2"),
            ("ESE_RESOURCE_PLAN_JSON", "{\"policy\":\"resident\"}"),
        ] {
            assert_eq!(
                command.get_env(key).and_then(|value| value.to_str()),
                Some(expected)
            );
        }
    }

    #[test]
    fn standard_sweep_promotes_the_safe_context() {
        let plan = plan_sweep(SweepRequest {
            model_path: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
            preset: "standard".into(),
            objective: "max-safe-context".into(),
            max_context: 131_072,
            safe_margin: 0.9,
        })
        .expect("sweep preview should be valid");

        assert_eq!(plan.promoted_context, 117_760);
        assert_eq!(plan.trial_count, 14);
        assert!(plan.requires_exclusive_gpu);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn appimage_child_env_strips_mount_python_and_preserves_host_entries() {
        let appdir = "/tmp/.mount_ESE-StmPbbcD";
        let env = HashMap::from([
            ("PYTHONHOME", "/tmp/.mount_ESE-StmPbbcD/usr/"),
            (
                "PYTHONPATH",
                "/tmp/.mount_ESE-StmPbbcD/usr/share/pyshared/:",
            ),
            (
                "LD_LIBRARY_PATH",
                "/tmp/.mount_ESE-StmPbbcD/usr/lib:/opt/cuda/lib64:/tmp/.mount_ESE-StmPbbcD/usr/lib/x86_64-linux-gnu",
            ),
            (
                "GSETTINGS_SCHEMA_DIR",
                "/tmp/.mount_ESE-StmPbbcD/usr/share/glib-2.0/schemas",
            ),
        ]);

        let changes = sanitized_appimage_env_changes(Some(appdir), |key| {
            env.get(key).map(|value| (*value).to_owned())
        });

        assert_eq!(
            changes,
            vec![
                ("PYTHONHOME", None),
                ("PYTHONPATH", None),
                ("LD_LIBRARY_PATH", Some("/opt/cuda/lib64".into())),
                ("GSETTINGS_SCHEMA_DIR", None),
            ]
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn appimage_child_env_preserves_custom_python_outside_appdir() {
        let appdir = "/tmp/.mount_ESE-StmPbbcD";
        let env = HashMap::from([
            ("PYTHONHOME", "/opt/custom-python"),
            (
                "PYTHONPATH",
                "/tmp/.mount_ESE-StmPbbcD/usr/share/pyshared/:/home/user/pylibs",
            ),
            ("LD_LIBRARY_PATH", "/usr/local/lib"),
        ]);

        let changes = sanitized_appimage_env_changes(Some(appdir), |key| {
            env.get(key).map(|value| (*value).to_owned())
        });

        assert_eq!(
            changes,
            vec![("PYTHONPATH", Some("/home/user/pylibs".into()))]
        );
        assert!(
            sanitized_appimage_env_changes(None, |_| Some("/tmp/.mount_x/usr".into())).is_empty()
        );
        assert!(!path_within_appdir(
            "/tmp/.mount_ESE-StmPbbcD-other/usr",
            appdir
        ));
    }

    #[test]
    fn tokenize_flags_text_ignores_comments_and_preserves_quotes() {
        let doc = "\
# ESE Launch Profile
--policy resident --gpu-layers 99 --kv f16 --no-auto-flash-kv --threads 8 -c 131072
-- -ot exps=CPU --expert-vram-cache-mib 9000 --swa-compress --flash-kv-dir \"/path/with spaces/kv\"
";
        let tokens = tokenize_flags_text(doc);
        assert_eq!(
            flag_value(&tokens, &["-c", "--context"]).as_deref(),
            Some("131072")
        );
        assert_eq!(
            flag_value(&tokens, &["--policy"]).as_deref(),
            Some("resident")
        );
        assert_eq!(
            flag_value(&tokens, &["--flash-kv-dir"]).as_deref(),
            Some("/path/with spaces/kv")
        );
        assert!(tokens.contains(&"--".to_string()));
        assert!(tokens.contains(&"--swa-compress".to_string()));
    }

    #[test]
    fn studio_config_toml_strips_null_launch_config_fields_and_roundtrips() {
        let profile = ModelProfile {
            id: "gemma-4-26b".into(),
            name: "gemma-4-26B-A4B-it-qat-UD-Q4 K XL".into(),
            path: PathBuf::from("/models/gemma-4-26B.gguf"),
            size_bytes: Some(16_000_000_000),
            available: true,
            architecture: Some("qwen4exp".into()),
            quantization: Some("Q4_K_M".into()),
            context: Some(131_072),
            trained_context: Some(262_144),
            context_configured: true,
            kv_type: Some("q8_0".into()),
            batch_size: None,
            ubatch_size: None,
            tensor_split: None,
            memory_policy: Some("resident".into()),
            gpu_layers: Some(99),
            slots: Some(1),
            custom_flags_enabled: true,
            custom_flags_text: Some("--policy resident -c 131072 --jinja\n".into()),
            launch_profile_path: Some(PathBuf::from("/tmp/gemma-4-26b.launch.txt")),
            source: "custom".into(),
            runtime_support: runtime_support_for(Some("qwen4exp")),
            launch_config: Some(serde_json::json!({
                "policy": "resident",
                "context": 131072,
                "threads": null,
                "batchSize": null,
                "gpuLayers": 99,
                "flashKvTopKPages": 512,
                "nested": { "keep": "yes", "drop": null },
                "list": [1, null, 2]
            })),
        };
        let config = StudioConfig {
            version: 1,
            onboarding_complete: true,
            help_improve_ese: false,
            model_roots: vec![PathBuf::from("/models")],
            models: vec![profile],
            apps: Vec::new(),
            safe_context_margin: default_safe_margin(),
        };

        let serialized = serialize_config_toml(&config)
            .expect("StudioConfig with JSON nulls and tables must serialize cleanly to TOML");
        let parsed: StudioConfig =
            toml::from_str(&serialized).expect("serialized StudioConfig TOML must parse back");
        assert_eq!(parsed.models.len(), 1);
        let saved = &parsed.models[0];
        assert_eq!(saved.source, "custom");
        assert!(saved.custom_flags_enabled);
        let lc = saved
            .launch_config
            .as_ref()
            .and_then(serde_json::Value::as_object)
            .expect("launch_config object should survive TOML round-trip");
        assert_eq!(
            lc.get("policy").and_then(serde_json::Value::as_str),
            Some("resident")
        );
        assert!(!lc.contains_key("threads"));
        assert!(!lc.contains_key("batchSize"));
        assert_eq!(
            lc.get("nested")
                .and_then(serde_json::Value::as_object)
                .and_then(|o| o.get("keep"))
                .and_then(serde_json::Value::as_str),
            Some("yes")
        );
        assert_eq!(
            lc.get("list")
                .and_then(serde_json::Value::as_array)
                .map(Vec::len),
            Some(2)
        );
    }

    #[test]
    fn external_url_allowlist_restricts_to_ese_repository() {
        assert!(is_allowed_external_url(
            "https://github.com/xero00000/expert-streaming-engine/issues/new?title=bug"
        ));
        assert!(!is_allowed_external_url("https://example.com/"));
        assert!(!is_allowed_external_url("file:///etc/passwd"));
    }

    #[test]
    fn windows_store_python_stub_detection_is_case_insensitive() {
        assert!(is_windows_store_python_stub(Path::new(
            r"C:\Users\alice\AppData\Local\Microsoft\WindowsApps\python.exe"
        )));
        assert!(is_windows_store_python_stub(Path::new(
            r"c:\users\alice\appdata\local\microsoft\windowsapps\PYTHON3.EXE"
        )));
        assert!(is_windows_store_python_stub(Path::new(
            "WindowsApps/python.exe"
        )));
        assert!(!is_windows_store_python_stub(Path::new(
            r"C:\Users\alice\AppData\Local\Programs\Python\Python313\python.exe"
        )));
        assert!(!is_windows_store_python_stub(Path::new(
            r"C:\Python312\python.exe"
        )));
        assert!(is_python_command_name("python"));
        assert!(is_python_command_name("Python3.EXE"));
        assert!(!is_python_command_name("ese"));
    }

    #[test]
    fn windows_python_candidate_selection_skips_store_stub_and_prefers_newest() {
        let root = std::env::temp_dir().join(format!("ese-win-py-test-{}", Uuid::new_v4()));
        let store_dir = root.join("Microsoft").join("WindowsApps");
        let programs_python = root.join("Programs").join("Python");
        let py311 = programs_python.join("Python311");
        let py313 = programs_python.join("Python313");
        let custom_dir = root.join("custom-py");
        let conda_dir = root.join("miniconda3");
        for dir in [&store_dir, &py311, &py313, &custom_dir, &conda_dir] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(store_dir.join("python.exe"), b"").unwrap();
        fs::write(py311.join("python.exe"), b"").unwrap();
        fs::write(py313.join("python.exe"), b"").unwrap();
        fs::write(custom_dir.join("python.exe"), b"").unwrap();
        fs::write(conda_dir.join("python.exe"), b"").unwrap();

        // 1. WindowsApps stub on PATH is skipped; falls through to newest Python313 > Python311.
        let picked = select_windows_python_candidate(
            std::slice::from_ref(&store_dir),
            None,
            std::slice::from_ref(&programs_python),
            std::slice::from_ref(&conda_dir),
            |p| p.is_file(),
        );
        assert_eq!(picked, Some(py313.join("python.exe")));

        // 2. Real custom PATH entry beats py launcher and install-root scan.
        let picked_custom = select_windows_python_candidate(
            &[store_dir.clone(), custom_dir.clone()],
            Some(py311.join("python.exe")),
            std::slice::from_ref(&programs_python),
            std::slice::from_ref(&conda_dir),
            |p| p.is_file(),
        );
        assert_eq!(picked_custom, Some(custom_dir.join("python.exe")));

        // 3. py.exe launcher result is used when PATH only contains the Store stub.
        let picked_launcher = select_windows_python_candidate(
            std::slice::from_ref(&store_dir),
            Some(py311.join("python.exe")),
            std::slice::from_ref(&programs_python),
            std::slice::from_ref(&conda_dir),
            |p| p.is_file(),
        );
        assert_eq!(picked_launcher, Some(py311.join("python.exe")));

        // 4. py.exe pointing at WindowsApps stub is rejected; falls back to conda when no standard installs exist.
        let picked_conda = select_windows_python_candidate(
            std::slice::from_ref(&store_dir),
            Some(store_dir.join("python.exe")),
            &[],
            std::slice::from_ref(&conda_dir),
            |p| p.is_file(),
        );
        assert_eq!(picked_conda, Some(conda_dir.join("python.exe")));

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn ese_agent_profile_prefers_ese_and_falls_back_to_python_module() {
        let primary = build_ese_agent_profile(
            Some(PathBuf::from("/usr/local/bin/ese")),
            Some(PathBuf::from("/usr/local/bin/ese-agent")),
            Some(PathBuf::from("/usr/bin/python3")),
            Some(PathBuf::from("/repo/agent")),
        )
        .expect("primary profile");
        assert_eq!(primary.id, "ese-agent");
        assert_eq!(primary.name, "ESE Agent");
        assert_eq!(primary.command, "/usr/local/bin/ese");
        assert!(primary.args.is_empty());
        assert!(primary.endpoint_aware);

        let fallback = build_ese_agent_profile(
            None,
            None,
            Some(PathBuf::from("/usr/bin/python3")),
            Some(PathBuf::from("/repo/agent")),
        )
        .expect("python fallback profile");
        assert_eq!(fallback.command, "/usr/bin/python3");
        assert_eq!(fallback.args, vec!["-m", "ese_agent"]);

        let mut configured = vec![AppProfile {
            id: "codex".into(),
            name: "Codex".into(),
            command: "/usr/bin/codex".into(),
            args: vec![],
            working_directory: None,
            endpoint_aware: true,
        }];
        assert!(merge_detected_apps(&mut configured, vec![primary.clone()]));
        assert_eq!(configured[0].id, "ese-agent");
        assert!(!merge_detected_apps(&mut configured, vec![primary]));
    }

    #[test]
    fn parses_windows_registry_path_output_with_env_expansion() {
        let sample = "\r\nHKEY_CURRENT_USER\\Environment\r\n    Path    REG_EXPAND_SZ    %LOCALAPPDATA%\\Microsoft\\WindowsApps;%LOCALAPPDATA%\\Programs\\Python\\Python313\\;\"C:\\Custom Py\"\r\n";
        let env = HashMap::from([("LOCALAPPDATA", r"C:\Users\alice\AppData\Local")]);
        let parsed = parse_reg_query_path_output(sample, &|key| {
            env.get(key).map(|value| (*value).to_owned())
        });
        assert_eq!(
            parsed,
            vec![
                PathBuf::from(r"C:\Users\alice\AppData\Local\Microsoft\WindowsApps"),
                PathBuf::from(r"C:\Users\alice\AppData\Local\Programs\Python\Python313\"),
                PathBuf::from(r"C:\Custom Py"),
            ]
        );
    }

    #[test]
    fn strip_windows_verbatim_prefix_handles_drive_unc_and_regular_paths() {
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(
                r"\\?\C:\Users\user\AppData\Local\ESE Studio\ese.exe"
            )),
            PathBuf::from(r"C:\Users\user\AppData\Local\ESE Studio\ese.exe")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(r"\\?\UNC\nas\models\qwen.gguf")),
            PathBuf::from(r"\\nas\models\qwen.gguf")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(r"\\?\unc\server\share\model.gguf")),
            PathBuf::from(r"\\server\share\model.gguf")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(r"C:\Models\llama.gguf")),
            PathBuf::from(r"C:\Models\llama.gguf")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from("/home/user/models/llama.gguf")),
            PathBuf::from("/home/user/models/llama.gguf")
        );
    }
}
