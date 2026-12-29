use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    cmp::Ordering,
    fs::{self, File},
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering as AtomicOrdering},
        Arc, Barrier, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
use tauri::{AppHandle, Emitter};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SweepRequest {
    pub model_path: PathBuf,
    pub preset: String,
    pub objective: String,
    pub max_context: u64,
    pub safe_margin: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SweepPlan {
    pub model_path: PathBuf,
    pub preset: String,
    pub objective: String,
    pub candidate_contexts: Vec<u64>,
    pub kv_types: Vec<String>,
    pub batch_sizes: Vec<u32>,
    pub slot_counts: Vec<u32>,
    #[serde(default)]
    pub flash_kv_modes: Vec<String>,
    #[serde(default)]
    pub speculative_modes: Vec<String>,
    pub promoted_context: u64,
    pub trial_count: usize,
    pub requires_exclusive_gpu: bool,
    pub safe_margin: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrialResult {
    pub phase: String,
    pub context: u64,
    pub kv_type: String,
    #[serde(default)]
    pub requested_kv_type: Option<String>,
    pub batch_size: u32,
    #[serde(default)]
    pub tensor_split: Option<String>,
    #[serde(default = "default_slots")]
    pub slots: u32,
    #[serde(default)]
    pub flash_kv_mode: Option<String>,
    #[serde(default)]
    pub speculative_mode: Option<String>,
    pub stable: bool,
    pub tokens_per_second: Option<f64>,
    pub elapsed_seconds: f64,
    pub error: Option<String>,
    pub log_path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SweepStatus {
    pub id: String,
    pub state: String,
    pub phase: String,
    pub request: SweepRequest,
    pub completed_trials: usize,
    pub total_trials: usize,
    pub current_label: String,
    pub verified_max_context: Option<u64>,
    pub promoted_context: Option<u64>,
    pub best_kv_type: Option<String>,
    pub best_batch_size: Option<u32>,
    pub best_slots: Option<u32>,
    pub best_tokens_per_second: Option<f64>,
    pub results: Vec<TrialResult>,
    pub error: Option<String>,
    pub checkpoint_path: PathBuf,
}

fn default_slots() -> u32 {
    1
}

#[derive(Clone, Default)]
pub struct SweepManager {
    status: Arc<Mutex<Option<SweepStatus>>>,
    cancel: Arc<AtomicBool>,
}

impl SweepManager {
    pub fn current(&self) -> Result<Option<SweepStatus>, String> {
        self.status
            .lock()
            .map(|status| status.clone())
            .map_err(|_| "sweep state is poisoned".into())
    }

    pub fn cancel(&self) {
        self.cancel.store(true, AtomicOrdering::SeqCst);
    }

    pub fn start(
        &self,
        request: SweepRequest,
        ese_binary: PathBuf,
        checkpoint_root: PathBuf,
        app: AppHandle,
    ) -> Result<SweepStatus, String> {
        // Atomically check-and-reserve "preparing" under the mutex to prevent TOCTOU concurrent sweeps.
        let placeholder_id = Uuid::new_v4().to_string();
        {
            let mut guard = self.status.lock().map_err(|_| "sweep state is poisoned")?;
            if guard.as_ref().is_some_and(|status| {
                matches!(
                    status.state.as_str(),
                    "preparing" | "running" | "cancelling"
                )
            }) {
                return Err("a sweep is already running".into());
            }
            *guard = Some(SweepStatus {
                checkpoint_path: checkpoint_root.join(format!("{placeholder_id}.json")),
                id: placeholder_id.clone(),
                state: "preparing".into(),
                phase: "capacity".into(),
                request: request.clone(),
                completed_trials: 0,
                total_trials: 0,
                current_label: "Preparing exclusive benchmark run".into(),
                verified_max_context: None,
                promoted_context: None,
                best_kv_type: None,
                best_batch_size: None,
                best_slots: None,
                best_tokens_per_second: None,
                results: Vec::new(),
                error: None,
            });
        }
        let release_placeholder = || {
            if let Ok(mut guard) = self.status.lock() {
                if guard.as_ref().is_some_and(|s| s.id == placeholder_id) {
                    *guard = None;
                }
            }
        };
        let plan = match plan(&request) {
            Ok(plan) => plan,
            Err(error) => {
                release_placeholder();
                return Err(error);
            }
        };
        if let Err(error) = fs::create_dir_all(&checkpoint_root) {
            release_placeholder();
            return Err(format!(
                "failed to create {}: {error}",
                checkpoint_root.display()
            ));
        }
        let mut status = resumable_status(&checkpoint_root, &request).unwrap_or_else(|| {
            let id = placeholder_id.clone();
            SweepStatus {
                checkpoint_path: checkpoint_root.join(format!("{id}.json")),
                id,
                state: "preparing".into(),
                phase: "capacity".into(),
                request: request.clone(),
                completed_trials: 0,
                total_trials: plan.trial_count,
                current_label: "Preparing exclusive benchmark run".into(),
                verified_max_context: None,
                promoted_context: None,
                best_kv_type: None,
                best_batch_size: None,
                best_slots: None,
                best_tokens_per_second: None,
                results: Vec::new(),
                error: None,
            }
        });
        status.state = "preparing".into();
        status.error = None;
        status.total_trials = plan.trial_count;
        status.current_label = if status.completed_trials > 0 {
            format!(
                "Resuming from {} checkpointed trials",
                status.completed_trials
            )
        } else {
            "Preparing exclusive benchmark run".into()
        };
        *self.status.lock().map_err(|_| "sweep state is poisoned")? = Some(status.clone());
        self.cancel.store(false, AtomicOrdering::SeqCst);

        let manager = self.clone();
        thread::spawn(move || manager.run(plan, ese_binary, app));
        Ok(status)
    }

    fn run(&self, plan: SweepPlan, ese_binary: PathBuf, app: AppHandle) {
        self.update(&app, |status| {
            status.state = "running".into();
            status.current_label = "Testing context allocation".into();
        });

        let mut contexts = plan.candidate_contexts.clone();
        contexts.sort_unstable_by(|left, right| right.cmp(left));
        let existing = self.current().ok().flatten();
        let mut verified_max = existing
            .as_ref()
            .and_then(|status| status.verified_max_context);

        for context in contexts {
            if verified_max.is_some() {
                break;
            }
            if existing.as_ref().is_some_and(|status| {
                status
                    .results
                    .iter()
                    .any(|result| result.phase == "capacity" && result.context == context)
            }) {
                continue;
            }
            if self.cancelled(&app) {
                return;
            }
            if let Some(message) = crate::gpu_blocker_message() {
                self.fail(&app, message);
                return;
            }
            self.update(&app, |status| {
                status.phase = "capacity".into();
                status.current_label = format!("Verifying {context} token context");
            });
            let result = run_trial(
                &ese_binary,
                &plan.model_path,
                context,
                "q8_0",
                512,
                false,
                1,
                1,
                "auto",
                "none",
                &self.cancel,
                &checkpoint_directory(&self.current().ok().flatten()),
            );
            if let Some(message) = crate::gpu_blocker_message() {
                self.fail(&app, message);
                return;
            }
            if result.error.as_deref() == Some("cancelled") {
                self.cancelled(&app);
                return;
            }
            let stable = result.stable;
            self.update(&app, |status| {
                status.completed_trials += 1;
                status.results.push(result);
            });
            if stable {
                verified_max = Some(context);
                break;
            }
        }

        let Some(verified_max) = verified_max else {
            let detail = self
                .current()
                .ok()
                .flatten()
                .and_then(|status| {
                    status
                        .results
                        .iter()
                        .rev()
                        .find_map(|result| result.error.as_deref())
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| "the server did not provide diagnostics".into());
            self.fail(
                &app,
                format!("no candidate context completed stable allocation and inference: {detail}"),
            );
            return;
        };
        let promoted = floor_context((verified_max as f64 * plan.safe_margin as f64) as u64);
        self.update(&app, |status| {
            status.verified_max_context = Some(verified_max);
            status.promoted_context = Some(promoted);
            status.phase = "tuning".into();
        });

        let repetitions = match plan.preset.as_str() {
            "exhaustive" => 3,
            "standard" => 2,
            _ => 1,
        };
        let flash_kv_modes = resolve_flash_kv_modes(&plan.flash_kv_modes, promoted);
        let speculative_modes = resolve_speculative_modes(&plan.speculative_modes);
        for kv_type in &plan.kv_types {
            for batch_size in &plan.batch_sizes {
                for slots in &plan.slot_counts {
                    for fkv_mode in &flash_kv_modes {
                        for spec_mode in &speculative_modes {
                            if existing.as_ref().is_some_and(|status| {
                                status.results.iter().any(|result| {
                                    let matched_kv = result
                                        .requested_kv_type
                                        .as_deref()
                                        .unwrap_or(result.kv_type.as_str());
                                    let matched_fkv =
                                        result.flash_kv_mode.as_deref().unwrap_or("auto");
                                    let matched_spec =
                                        result.speculative_mode.as_deref().unwrap_or("none");
                                    result.phase == "tuning"
                                        && result.context == promoted
                                        && matched_kv == kv_type.as_str()
                                        && result.batch_size == *batch_size
                                        && result.slots == *slots
                                        && matched_fkv == fkv_mode.as_str()
                                        && matched_spec == spec_mode.as_str()
                                })
                            }) {
                                continue;
                            }
                            if self.cancelled(&app) {
                                return;
                            }
                            if let Some(message) = crate::gpu_blocker_message() {
                                self.fail(&app, message);
                                return;
                            }
                            self.update(&app, |status| {
                                status.current_label = format!(
                                    "Benchmarking {promoted} context · {kv_type} KV · batch {batch_size} · {slots} session(s) · {fkv_mode}/{spec_mode}"
                                );
                            });
                            let result = run_trial(
                                &ese_binary,
                                &plan.model_path,
                                promoted,
                                kv_type,
                                *batch_size,
                                true,
                                repetitions,
                                *slots,
                                fkv_mode,
                                spec_mode,
                                &self.cancel,
                                &checkpoint_directory(&self.current().ok().flatten()),
                            );
                            if let Some(message) = crate::gpu_blocker_message() {
                                self.fail(&app, message);
                                return;
                            }
                            if result.error.as_deref() == Some("cancelled") {
                                self.cancelled(&app);
                                return;
                            }
                            self.update(&app, |status| {
                                status.completed_trials += 1;
                                if candidate_is_better(status, &result) {
                                    status.best_tokens_per_second = result.tokens_per_second;
                                    status.best_kv_type = Some(result.kv_type.clone());
                                    status.best_batch_size = Some(result.batch_size);
                                    status.best_slots = Some(result.slots);
                                }
                                status.results.push(result);
                            });
                        }
                    }
                }
            }
        }

        let has_valid_winner = self.current().ok().flatten().is_some_and(|status| {
            status.best_kv_type.is_some()
                && status
                    .best_tokens_per_second
                    .is_some_and(|tps| tps.is_finite() && tps > 0.0)
        });
        if !has_valid_winner {
            let detail = self
                .current()
                .ok()
                .flatten()
                .and_then(|status| {
                    status
                        .results
                        .iter()
                        .rev()
                        .find(|r| r.phase == "tuning")
                        .and_then(|r| r.error.as_deref())
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| "no tuning trial completed with valid throughput".into());
            self.fail(&app, format!("all tuning trials failed: {detail}"));
            return;
        }

        self.update(&app, |status| {
            status.state = "complete".into();
            status.phase = "complete".into();
            status.completed_trials = status.total_trials;
            status.current_label = "Sweep complete — verified profile ready for review".into();
        });
    }

    fn update(&self, app: &AppHandle, update: impl FnOnce(&mut SweepStatus)) {
        if let Ok(mut guard) = self.status.lock() {
            if let Some(status) = guard.as_mut() {
                update(status);
                persist(status);
                let _ = app.emit("sweep-progress", status.clone());
            }
        }
    }

    fn fail(&self, app: &AppHandle, message: impl Into<String>) {
        let message = message.into();
        self.update(app, |status| {
            status.state = "failed".into();
            status.phase = "failed".into();
            status.current_label = "Sweep failed".into();
            status.error = Some(message);
        });
    }

    fn cancelled(&self, app: &AppHandle) -> bool {
        if !self.cancel.load(AtomicOrdering::SeqCst) {
            return false;
        }
        self.update(app, |status| {
            status.state = "cancelled".into();
            status.phase = "cancelled".into();
            status.current_label = "Sweep cancelled; completed trials were checkpointed".into();
        });
        true
    }
}

fn checkpoint_directory(status: &Option<SweepStatus>) -> PathBuf {
    status
        .as_ref()
        .and_then(|status| status.checkpoint_path.parent().map(Path::to_path_buf))
        .unwrap_or_else(std::env::temp_dir)
}

fn persist(status: &SweepStatus) {
    if let Ok(serialized) = serde_json::to_vec_pretty(status) {
        let temporary = status.checkpoint_path.with_extension("json.tmp");
        if fs::write(&temporary, serialized).is_ok() {
            let _ = fs::rename(temporary, &status.checkpoint_path);
        }
    }
}

fn resolve_flash_kv_modes(planned: &[String], promoted_context: u64) -> Vec<String> {
    let mut modes = Vec::new();
    for mode in planned {
        let effective = if mode == "sparse" && promoted_context < 32768 {
            "auto"
        } else {
            mode.as_str()
        };
        if !modes.iter().any(|existing: &String| existing == effective) {
            modes.push(effective.to_owned());
        }
    }
    if modes.is_empty() {
        modes.push("auto".into());
    }
    modes
}

fn resolve_speculative_modes(planned: &[String]) -> Vec<String> {
    let mut modes = Vec::new();
    for mode in planned {
        if !modes.iter().any(|existing: &String| existing == mode) {
            modes.push(mode.clone());
        }
    }
    if modes.is_empty() {
        modes.push("none".into());
    }
    modes
}

fn floor_context(context: u64) -> u64 {
    if context < 512 {
        512
    } else {
        (context / 256) * 256
    }
}

fn kv_memory_rank(kv_type: &str) -> u8 {
    match kv_type {
        "turbo3_tcq" | "bc6h" => 0,
        "turbo4_0" | "bc5_tmu" => 1,
        "q4_0" => 2,
        "q8_0" => 3,
        "f16" => 4,
        _ => 5,
    }
}

fn balanced_score(result: &TrialResult) -> f64 {
    let tps = result.tokens_per_second.unwrap_or(0.0).max(0.0);
    // Discount higher-VRAM KV caches so heavy modes must earn their footprint with real speedups,
    // and gently prefer shorter trial wall-clock latency when throughput is similar.
    let vram_factor = match kv_memory_rank(&result.kv_type) {
        0..=2 => 1.0,
        3 => 0.95,
        4 => 0.80,
        _ => 0.75,
    };
    let latency_factor = 1.0 / (1.0 + result.elapsed_seconds.max(0.0) / 60.0);
    tps * vram_factor * (0.85 + 0.15 * latency_factor)
}

fn candidate_is_better(status: &SweepStatus, candidate: &TrialResult) -> bool {
    if !candidate.stable {
        return false;
    }
    let current = status.results.iter().find(|result| {
        result.stable
            && result.phase == candidate.phase
            && status.best_kv_type.as_deref() == Some(result.kv_type.as_str())
            && status.best_batch_size == Some(result.batch_size)
            && status.best_slots == Some(result.slots)
    });
    let Some(current) = current else {
        return true;
    };
    let cand_tps = candidate.tokens_per_second.unwrap_or(f64::NEG_INFINITY);
    let curr_tps = current.tokens_per_second.unwrap_or(f64::NEG_INFINITY);
    match status.request.objective.as_str() {
        "max-concurrency" => {
            (
                candidate.slots,
                cand_tps,
                std::cmp::Reverse(kv_memory_rank(&candidate.kv_type)),
            ) > (
                current.slots,
                curr_tps,
                std::cmp::Reverse(kv_memory_rank(&current.kv_type)),
            )
        }
        "minimum-vram" => {
            let cand_rank = (kv_memory_rank(&candidate.kv_type), candidate.batch_size);
            let curr_rank = (kv_memory_rank(&current.kv_type), current.batch_size);
            if cand_rank != curr_rank {
                cand_rank < curr_rank
            } else {
                cand_tps > curr_tps
            }
        }
        "lowest-latency" => {
            if (candidate.elapsed_seconds - current.elapsed_seconds).abs() > f64::EPSILON {
                candidate.elapsed_seconds < current.elapsed_seconds
            } else {
                cand_tps > curr_tps
            }
        }
        "max-safe-context" => {
            if candidate.context != current.context {
                candidate.context > current.context
            } else {
                let cand_headroom = std::cmp::Reverse(kv_memory_rank(&candidate.kv_type));
                let curr_headroom = std::cmp::Reverse(kv_memory_rank(&current.kv_type));
                if cand_headroom != curr_headroom {
                    cand_headroom > curr_headroom
                } else {
                    cand_tps > curr_tps
                }
            }
        }
        "balanced" => {
            if candidate.context != current.context {
                candidate.context > current.context
            } else {
                let cand_score = balanced_score(candidate);
                let curr_score = balanced_score(current);
                if (cand_score - curr_score).abs() > 1e-9 {
                    cand_score > curr_score
                } else {
                    cand_tps > curr_tps
                }
            }
        }
        _ => {
            if (cand_tps - curr_tps).abs() > 1e-9 {
                cand_tps > curr_tps
            } else {
                candidate.elapsed_seconds < current.elapsed_seconds
            }
        }
    }
}

pub fn plan(request: &SweepRequest) -> Result<SweepPlan, String> {
    if !request.model_path.is_file() {
        return Err(format!(
            "model does not exist: {}",
            request.model_path.display()
        ));
    }
    if !(0.5..=1.0).contains(&request.safe_margin) {
        return Err("safe margin must be between 0.5 and 1.0".into());
    }
    if request.max_context < 512 {
        return Err("maximum context must be at least 512".into());
    }
    if !matches!(
        request.objective.as_str(),
        "max-safe-context"
            | "balanced"
            | "max-throughput"
            | "minimum-vram"
            | "lowest-latency"
            | "max-concurrency"
    ) {
        return Err("unsupported sweep objective".into());
    }
    let sample_count = match request.preset.as_str() {
        "quick" => 4,
        "standard" => 7,
        "exhaustive" => 10,
        _ => return Err("preset must be quick, standard, or exhaustive".into()),
    };
    let minimum = 4096_u64.min(request.max_context);
    let step = ((request.max_context.saturating_sub(minimum)) / sample_count as u64).max(1);
    let mut candidate_contexts = (0..=sample_count)
        .map(|index| {
            minimum
                .saturating_add(step * index as u64)
                .min(request.max_context)
        })
        .collect::<Vec<_>>();
    candidate_contexts.sort_unstable();
    candidate_contexts.dedup();
    let kv_types = match request.preset.as_str() {
        "quick" => vec!["q8_0".into(), "f16".into()],
        "exhaustive" => vec![
            "turbo4_0".into(),
            "q4_0".into(),
            "q8_0".into(),
            "f16".into(),
        ],
        _ => vec!["q4_0".into(), "q8_0".into(), "f16".into()],
    };
    let batch_sizes = if request.preset == "exhaustive" {
        vec![128, 256, 512, 1024]
    } else {
        vec![256, 512]
    };
    let slot_counts = if request.objective == "max-concurrency" {
        if request.preset == "quick" {
            vec![1, 2]
        } else {
            vec![1, 2, 4]
        }
    } else {
        vec![1]
    };
    let promoted_context =
        floor_context((request.max_context as f64 * request.safe_margin as f64) as u64);
    let flash_kv_modes = if promoted_context >= 32768 && request.preset != "quick" {
        vec!["sparse".into()]
    } else {
        vec!["auto".into()]
    };
    let speculative_modes = if request.objective == "max-throughput" && request.preset != "quick" {
        vec!["sam".into()]
    } else {
        vec!["none".into()]
    };
    let trial_count = candidate_contexts.len()
        + kv_types.len()
            * batch_sizes.len()
            * slot_counts.len()
            * flash_kv_modes.len().max(1)
            * speculative_modes.len().max(1);
    Ok(SweepPlan {
        model_path: request.model_path.clone(),
        preset: request.preset.clone(),
        objective: request.objective.clone(),
        candidate_contexts,
        kv_types,
        batch_sizes,
        slot_counts,
        flash_kv_modes,
        speculative_modes,
        promoted_context,
        trial_count,
        requires_exclusive_gpu: true,
        safe_margin: request.safe_margin,
    })
}

fn resumable_status(root: &Path, request: &SweepRequest) -> Option<SweepStatus> {
    let mut checkpoints = fs::read_dir(root)
        .ok()?
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|extension| extension == "json")
        })
        .filter_map(|entry| {
            let modified = entry.metadata().ok()?.modified().ok()?;
            let status: SweepStatus = serde_json::from_slice(&fs::read(entry.path()).ok()?).ok()?;
            Some((modified, status))
        })
        .filter(|(_, status)| {
            matches!(
                status.state.as_str(),
                "cancelled" | "failed" | "running" | "preparing"
            ) && status.request.model_path == request.model_path
                && status.request.preset == request.preset
                && status.request.objective == request.objective
                && status.request.max_context == request.max_context
                && (status.request.safe_margin - request.safe_margin).abs() < f32::EPSILON
        })
        .collect::<Vec<_>>();
    checkpoints.sort_by_key(|checkpoint| std::cmp::Reverse(checkpoint.0));
    checkpoints.into_iter().next().map(|(_, status)| status)
}

#[allow(clippy::too_many_arguments)]
fn run_trial(
    ese_binary: &Path,
    model: &Path,
    context: u64,
    kv_type: &str,
    batch_size: u32,
    benchmark: bool,
    repetitions: usize,
    slots: u32,
    flash_kv_mode: &str,
    speculative_mode: &str,
    cancel: &AtomicBool,
    log_root: &Path,
) -> TrialResult {
    let started = Instant::now();
    let phase = if benchmark { "tuning" } else { "capacity" };
    let log_path = log_root.join(format!(
        "trial-{phase}-{context}-{kv_type}-{batch_size}-slots{slots}-{flash_kv_mode}-{speculative_mode}.log"
    ));
    let mut result = TrialResult {
        phase: phase.into(),
        context,
        kv_type: kv_type.into(),
        requested_kv_type: Some(kv_type.into()),
        batch_size,
        tensor_split: None,
        slots,
        flash_kv_mode: Some(flash_kv_mode.into()),
        speculative_mode: Some(speculative_mode.into()),
        stable: false,
        tokens_per_second: None,
        elapsed_seconds: 0.0,
        error: None,
        log_path: log_path.clone(),
    };

    let trial = (|| -> Result<Option<f64>, String> {
        let port = free_port()?;
        let model_str = model.to_string_lossy().into_owned();
        let ctx_str = context.to_string();
        let batch_str = batch_size.to_string();
        let ubatch_str = batch_size.min(512).to_string();
        let slots_str = slots.to_string();
        let port_str = port.to_string();
        let mut plan_args: Vec<&str> = vec![
            "plan",
            &model_str,
            "-c",
            &ctx_str,
            "--kv",
            kv_type,
            "--batch-size",
            &batch_str,
            "--ubatch-size",
            &ubatch_str,
            "--slots",
            &slots_str,
        ];
        if flash_kv_mode == "sparse" {
            plan_args.extend(["--flash-kv-stream", "--flash-kv-sparse"]);
        }
        if speculative_mode == "sam" {
            plan_args.extend(["--spec-type", "sam:n_max=6,n_min=2"]);
        } else if speculative_mode == "ngram-mod" {
            plan_args.extend(["--spec-type", "ngram-mod:n_max=6,n_min=2,ngram_size_n=4"]);
        }
        plan_args.extend(["--host", "127.0.0.1", "--port", &port_str, "--json"]);
        let ese_str = ese_binary.to_string_lossy();
        let mut plan_cmd = crate::process_command(&ese_str, &plan_args);
        let plan_output = plan_cmd
            .output()
            .map_err(|error| format!("failed to run ESE planner: {error}"))?;
        if !plan_output.status.success() {
            return Err(String::from_utf8_lossy(&plan_output.stderr)
                .trim()
                .to_owned());
        }
        let plan_json: Value = serde_json::from_slice(&plan_output.stdout)
            .map_err(|error| format!("invalid ESE plan JSON: {error}"))?;
        let command = plan_json["command"]
            .as_array()
            .ok_or_else(|| "ESE plan omitted command array".to_string())?
            .iter()
            .map(|part| {
                part.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| "invalid command part".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (program, arguments) = command
            .split_first()
            .ok_or_else(|| "empty ESE command".to_string())?;
        result.tensor_split = command_argument(arguments, &["--tensor-split", "-ts"]);
        let log = File::create(&log_path).map_err(|error| error.to_string())?;
        let error_log = log.try_clone().map_err(|error| error.to_string())?;
        let mut child_cmd = Command::new(program);
        crate::sanitize_process_command(&mut child_cmd);
        let mut child = child_cmd
            .args(arguments)
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(error_log))
            .spawn()
            .map_err(|error| format!("failed to launch planned server: {error}"))?;
        let server_result = wait_for_server(&mut child, port, cancel, &log_path);
        if let Err(error) = server_result {
            terminate(&mut child);
            return Err(error);
        }
        let workload = (|| -> Result<Option<f64>, String> {
            if benchmark {
                let mut samples = Vec::with_capacity(repetitions);
                for _ in 0..repetitions {
                    if cancel.load(AtomicOrdering::SeqCst) {
                        return Err("cancelled".into());
                    }
                    samples.push(completion_throughput(port, slots)?);
                }
                samples.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
                Ok(Some(samples[samples.len() / 2]))
            } else {
                completion_tokens(port)?;
                Ok(None)
            }
        })();
        terminate(&mut child);
        workload
    })();

    if let Ok(log) = fs::read_to_string(&log_path) {
        if let Some(actual_kv) = actual_kv_quality(&log) {
            result.kv_type = actual_kv;
        }
    }
    match trial {
        Ok(speed) => {
            result.stable = true;
            result.tokens_per_second = speed;
        }
        Err(error) => {
            result.error = Some(if error.is_empty() {
                "trial failed without diagnostics".into()
            } else {
                error
            })
        }
    }
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    result
}

fn command_argument(arguments: &[String], names: &[&str]) -> Option<String> {
    arguments
        .windows(2)
        .find_map(|pair| names.contains(&pair[0].as_str()).then(|| pair[1].clone()))
}

fn actual_kv_quality(log: &str) -> Option<String> {
    log.lines().rev().find_map(|line| {
        let json = line.strip_prefix("resource_plan: ")?;
        serde_json::from_str::<Value>(json)
            .ok()?
            .get("kv_quality")?
            .as_str()
            .map(str::to_owned)
    })
}

fn free_port() -> Result<u16, String> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|error| error.to_string())?;
    Ok(listener
        .local_addr()
        .map_err(|error| error.to_string())?
        .port())
}

fn wait_for_server(
    child: &mut Child,
    port: u16,
    cancel: &AtomicBool,
    log_path: &Path,
) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(180);
    while Instant::now() < deadline {
        if cancel.load(AtomicOrdering::SeqCst) {
            return Err("cancelled".into());
        }
        if let Some(status) = child.try_wait().map_err(|error| error.to_string())? {
            let diagnostic = log_tail(log_path, 12);
            return Err(if diagnostic.is_empty() {
                format!(
                    "server exited before becoming healthy ({status}); see {}",
                    log_path.display()
                )
            } else {
                format!("server exited before becoming healthy ({status}): {diagnostic}")
            });
        }
        if http_request(port, "GET", "/health", None).is_ok() {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(250));
    }
    Err("server health check timed out after 180 seconds".into())
}

fn log_tail(path: &Path, line_count: usize) -> String {
    let Ok(contents) = fs::read_to_string(path) else {
        return String::new();
    };
    let lines = contents.lines().collect::<Vec<_>>();
    let diagnostic = lines
        .iter()
        .filter(|line| {
            let lower = line.to_ascii_lowercase();
            [
                "error",
                "failed",
                "invalid",
                "unsupported",
                "exception",
                "cuda",
            ]
            .iter()
            .any(|needle| lower.contains(needle))
        })
        .take(line_count)
        .copied()
        .collect::<Vec<_>>();
    let selected = if diagnostic.is_empty() {
        &lines[lines.len().saturating_sub(line_count)..]
    } else {
        diagnostic.as_slice()
    };
    selected.join(" | ").chars().take(2_000).collect()
}

fn completion_speed(port: u16) -> Result<f64, String> {
    let parsed = completion_response(port)?;
    parsed["timings"]["predicted_per_second"]
        .as_f64()
        .or_else(|| {
            parsed["timings"]["predicted_n"]
                .as_f64()
                .zip(parsed["timings"]["predicted_ms"].as_f64())
                .map(|(tokens, ms)| tokens * 1000.0 / ms)
        })
        .ok_or_else(|| "completion response omitted throughput timing".into())
}

fn completion_tokens(port: u16) -> Result<f64, String> {
    completion_tokens_with_predict(port, 32)
}

fn completion_tokens_with_predict(port: u16, n_predict: u32) -> Result<f64, String> {
    completion_response_with_predict(port, n_predict)?["timings"]["predicted_n"]
        .as_f64()
        .ok_or_else(|| "completion response omitted generated token count".into())
}

fn completion_throughput(port: u16, slots: u32) -> Result<f64, String> {
    if slots <= 1 {
        return completion_speed(port);
    }
    // Synchronize all concurrent slot workers with a start barrier and generate enough
    // tokens per slot (96) that fast models reliably overlap while `/health` is polled.
    const CONCURRENT_N_PREDICT: u32 = 96;
    let start_barrier = Barrier::new(slots as usize + 1);
    let (total_tokens, elapsed) = thread::scope(|scope| {
        let handles = (0..slots)
            .map(|_| {
                let barrier = &start_barrier;
                scope.spawn(move || {
                    barrier.wait();
                    completion_tokens_with_predict(port, CONCURRENT_N_PREDICT)
                })
            })
            .collect::<Vec<_>>();
        start_barrier.wait();
        let started = Instant::now();
        let mut peak_processing = 0_u32;
        while handles.iter().any(|handle| !handle.is_finished()) {
            if let Ok(processing) = health_slots_processing(port) {
                peak_processing = peak_processing.max(processing);
            }
            thread::sleep(Duration::from_millis(5));
        }
        let elapsed = started.elapsed().as_secs_f64();
        if peak_processing < slots {
            return Err(format!(
                "server processed only {peak_processing} of {slots} requested concurrent sessions"
            ));
        }
        let tokens = handles.into_iter().try_fold(0.0, |total, handle| {
            let tokens = handle
                .join()
                .map_err(|_| "concurrent completion worker panicked".to_string())??;
            Ok::<_, String>(total + tokens)
        })?;
        Ok((tokens, elapsed))
    })?;
    if elapsed <= 0.0 {
        return Err("concurrent completion elapsed time was zero".into());
    }
    Ok(total_tokens / elapsed)
}

fn health_slots_processing(port: u16) -> Result<u32, String> {
    let response = http_request(port, "GET", "/health", None)?;
    let parsed: Value =
        serde_json::from_str(&response).map_err(|error| format!("invalid health JSON: {error}"))?;
    parsed["slots_processing"]
        .as_u64()
        .and_then(|value| value.try_into().ok())
        .ok_or_else(|| "health response omitted slots_processing".into())
}

fn completion_response(port: u16) -> Result<Value, String> {
    completion_response_with_predict(port, 32)
}

fn completion_response_with_predict(port: u16, n_predict: u32) -> Result<Value, String> {
    let prompt = "A careful local inference benchmark checks stable throughput. ".repeat(64);
    let body = serde_json::json!({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0,
        "cache_prompt": false,
    })
    .to_string();
    let response = http_request(port, "POST", "/completion", Some(&body))?;
    serde_json::from_str(&response).map_err(|error| format!("invalid completion JSON: {error}"))
}

fn http_request(port: u16, method: &str, path: &str, body: Option<&str>) -> Result<String, String> {
    let mut stream = TcpStream::connect_timeout(
        &format!("127.0.0.1:{port}")
            .parse()
            .map_err(|error| format!("invalid endpoint: {error}"))?,
        Duration::from_secs(2),
    )
    .map_err(|error| error.to_string())?;
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .map_err(|error| error.to_string())?;
    let payload = body.unwrap_or("");
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    )
    .map_err(|error| error.to_string())?;
    stream.flush().map_err(|error| error.to_string())?;
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .map_err(|error| error.to_string())?;
    let (headers, body) = response
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    if !headers
        .lines()
        .next()
        .is_some_and(|line| line.contains(" 200 "))
    {
        return Err(format!(
            "HTTP request failed: {}",
            headers.lines().next().unwrap_or("unknown status")
        ));
    }
    Ok(body.to_owned())
}

fn terminate(child: &mut Child) {
    crate::kill_process_tree(child.id());
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(preset: &str) -> SweepRequest {
        SweepRequest {
            model_path: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
            preset: preset.into(),
            objective: "max-safe-context".into(),
            max_context: 131_072,
            safe_margin: 0.9,
        }
    }

    #[test]
    fn standard_plan_separates_capacity_from_tuning_trials() {
        let plan = plan(&request("standard")).expect("plan should be valid");
        assert_eq!(plan.promoted_context, 117_760);
        assert_eq!(plan.trial_count, 14);
    }

    #[test]
    fn quick_plan_is_bounded() {
        let plan = plan(&request("quick")).expect("plan should be valid");
        assert!(plan.trial_count <= 10);
        assert_eq!(plan.kv_types, ["q8_0", "f16"]);
        assert_eq!(plan.slot_counts, [1]);
    }

    #[test]
    fn concurrency_objective_tests_bounded_session_counts() {
        let mut request = request("standard");
        request.objective = "max-concurrency".into();
        let plan = plan(&request).expect("concurrency plan should be valid");
        assert_eq!(plan.slot_counts, [1, 2, 4]);
        assert_eq!(plan.trial_count, 26);
    }

    #[test]
    fn cancelled_matching_checkpoint_is_resumable() {
        let root = std::env::temp_dir().join(format!("ese-studio-resume-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).expect("create resume fixture");
        let request = request("quick");
        let checkpoint_path = root.join("checkpoint.json");
        let status = SweepStatus {
            id: "resume-fixture".into(),
            state: "cancelled".into(),
            phase: "cancelled".into(),
            request: request.clone(),
            completed_trials: 1,
            total_trials: 9,
            current_label: "cancelled".into(),
            verified_max_context: Some(65_536),
            promoted_context: Some(58_880),
            best_kv_type: None,
            best_batch_size: None,
            best_slots: None,
            best_tokens_per_second: None,
            results: Vec::new(),
            error: None,
            checkpoint_path: checkpoint_path.clone(),
        };
        fs::write(
            &checkpoint_path,
            serde_json::to_vec_pretty(&status).expect("serialize checkpoint"),
        )
        .expect("write checkpoint");

        let resumed = resumable_status(&root, &request).expect("matching checkpoint");
        assert_eq!(resumed.id, status.id);
        assert_eq!(resumed.completed_trials, 1);

        let mut different = request;
        different.max_context += 256;
        assert!(resumable_status(&root, &different).is_none());
        fs::remove_dir_all(root).expect("remove resume fixture");
    }

    #[test]
    fn minimum_vram_prefers_quantized_kv_and_smaller_batches() {
        assert!(kv_memory_rank("turbo3_tcq") < kv_memory_rank("turbo4_0"));
        assert_eq!(kv_memory_rank("bc5_tmu"), kv_memory_rank("turbo4_0"));
        assert!(kv_memory_rank("bc6h") <= kv_memory_rank("turbo3_tcq"));
        assert!(kv_memory_rank("turbo4_0") < kv_memory_rank("q4_0"));
        assert!(kv_memory_rank("bc5_tmu") < kv_memory_rank("q4_0"));
        assert!(kv_memory_rank("q4_0") < kv_memory_rank("q8_0"));
        assert!(kv_memory_rank("q8_0") < kv_memory_rank("f16"));
    }

    #[test]
    fn exhaustive_and_max_throughput_plans_include_turbokv_and_sam() {
        let mut req = request("exhaustive");
        req.objective = "max-throughput".into();
        let plan = plan(&req).expect("exhaustive plan should be valid");
        assert!(plan.kv_types.iter().any(|k| k == "turbo4_0"));
        assert_eq!(plan.speculative_modes, ["sam"]);
        assert_eq!(plan.flash_kv_modes, ["sparse"]);
        assert_eq!(
            plan.trial_count,
            plan.candidate_contexts.len()
                + plan.kv_types.len()
                    * plan.batch_sizes.len()
                    * plan.slot_counts.len()
                    * plan.flash_kv_modes.len()
                    * plan.speculative_modes.len()
        );
    }

    #[test]
    fn resolved_flash_kv_modes_downgrade_sparse_below_32k_and_deduplicate() {
        assert_eq!(
            resolve_flash_kv_modes(&["auto".into(), "sparse".into()], 16_384),
            vec!["auto"]
        );
        assert_eq!(
            resolve_flash_kv_modes(&["auto".into(), "sparse".into()], 65_536),
            vec!["auto", "sparse"]
        );
        assert_eq!(resolve_speculative_modes(&[]), vec!["none"]);
    }

    #[test]
    fn concurrent_completion_barrier_observes_full_slot_overlap() {
        use std::sync::atomic::AtomicU32;

        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind mock server");
        let port = listener.local_addr().expect("mock addr").port();
        let active = Arc::new(AtomicU32::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let active_srv = Arc::clone(&active);
        let stop_srv = Arc::clone(&stop);

        listener
            .set_nonblocking(true)
            .expect("nonblocking listener");
        let server = thread::spawn(move || {
            let mut conns = Vec::new();
            while !stop_srv.load(AtomicOrdering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let active_conn = Arc::clone(&active_srv);
                        conns.push(thread::spawn(move || {
                            let _ = stream.set_nonblocking(false);
                            let mut raw = Vec::new();
                            let mut chunk = [0u8; 4096];
                            let mut header_end = None;
                            let mut content_len = 0_usize;
                            while let Ok(n) = stream.read(&mut chunk) {
                                if n == 0 {
                                    break;
                                }
                                raw.extend_from_slice(&chunk[..n]);
                                if header_end.is_none() {
                                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                        let end = pos + 4;
                                        header_end = Some(end);
                                        let hdr = String::from_utf8_lossy(&raw[..end]);
                                        for line in hdr.lines() {
                                            if let Some((k, v)) = line.split_once(':') {
                                                if k.eq_ignore_ascii_case("content-length") {
                                                    content_len = v.trim().parse().unwrap_or(0);
                                                }
                                            }
                                        }
                                    }
                                }
                                if let Some(end) = header_end {
                                    if raw.len() >= end + content_len {
                                        break;
                                    }
                                }
                            }
                            let req = String::from_utf8_lossy(&raw);
                            if req.starts_with("GET /health ") {
                                let cur = active_conn.load(AtomicOrdering::SeqCst);
                                let body = format!("{{\"status\":\"ok\",\"slots_processing\":{cur}}}");
                                let _ = write!(
                                    stream,
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                    body.len()
                                );
                            } else if req.starts_with("POST /completion ") {
                                active_conn.fetch_add(1, AtomicOrdering::SeqCst);
                                thread::sleep(Duration::from_millis(80));
                                active_conn.fetch_sub(1, AtomicOrdering::SeqCst);
                                let body = "{\"timings\":{\"predicted_n\":96,\"predicted_ms\":80.0}}";
                                let _ = write!(
                                    stream,
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                    body.len()
                                );
                            }
                            let _ = stream.flush();
                        }));
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(1));
                    }
                    Err(_) => break,
                }
            }
            for h in conns {
                let _ = h.join();
            }
        });

        let tps = completion_throughput(port, 3).expect("3 concurrent slots should overlap");
        stop.store(true, AtomicOrdering::SeqCst);
        let _ = server.join();
        assert!(tps > 0.0 && tps.is_finite());
    }

    fn make_trial(
        phase: &str,
        context: u64,
        kv_type: &str,
        batch_size: u32,
        tps: Option<f64>,
        elapsed: f64,
    ) -> TrialResult {
        TrialResult {
            phase: phase.into(),
            context,
            kv_type: kv_type.into(),
            requested_kv_type: Some(kv_type.into()),
            batch_size,
            tensor_split: None,
            slots: 1,
            flash_kv_mode: None,
            speculative_mode: None,
            stable: true,
            tokens_per_second: tps,
            elapsed_seconds: elapsed,
            error: None,
            log_path: PathBuf::from("trial.log"),
        }
    }

    fn make_status(objective: &str, current: TrialResult) -> SweepStatus {
        let mut req = request("standard");
        req.objective = objective.into();
        SweepStatus {
            id: "sweep-test".into(),
            state: "running".into(),
            phase: "tuning".into(),
            request: req,
            completed_trials: 1,
            total_trials: 2,
            current_label: String::new(),
            verified_max_context: Some(65536),
            promoted_context: Some(58880),
            best_kv_type: Some(current.kv_type.clone()),
            best_batch_size: Some(current.batch_size),
            best_slots: Some(current.slots),
            best_tokens_per_second: current.tokens_per_second,
            results: vec![current],
            error: None,
            checkpoint_path: PathBuf::from("sweep.json"),
        }
    }

    #[test]
    fn balanced_objective_trades_off_throughput_vram_and_latency() {
        let q8 = make_trial("tuning", 58880, "q8_0", 512, Some(118.0), 10.0);
        let f16_tiny_gain = make_trial("tuning", 58880, "f16", 512, Some(119.0), 10.0);
        let f16_huge_gain = make_trial("tuning", 58880, "f16", 512, Some(160.0), 10.0);
        let status = make_status("balanced", q8.clone());
        assert!(!candidate_is_better(&status, &f16_tiny_gain));
        assert!(candidate_is_better(&status, &f16_huge_gain));

        let q8_slower_wall = make_trial("tuning", 58880, "q8_0", 256, Some(118.0), 25.0);
        let status_slow = make_status("balanced", q8_slower_wall);
        assert!(candidate_is_better(&status_slow, &q8));
    }

    #[test]
    fn max_safe_context_prefers_larger_context_then_lower_kv_memory_and_ignores_capacity_phase() {
        let cap_q8 = make_trial("capacity", 65536, "q8_0", 512, None, 4.0);
        let mut status = make_status(
            "max-safe-context",
            make_trial("tuning", 58880, "q8_0", 512, Some(110.0), 12.0),
        );
        status.results.insert(0, cap_q8);
        let q4_safer = make_trial("tuning", 58880, "q4_0", 512, Some(108.0), 12.0);
        let f16_heavier = make_trial("tuning", 58880, "f16", 512, Some(120.0), 12.0);
        assert!(candidate_is_better(&status, &q4_safer));
        assert!(!candidate_is_better(&status, &f16_heavier));
        let higher_ctx = make_trial("tuning", 65536, "f16", 512, Some(90.0), 12.0);
        assert!(candidate_is_better(&status, &higher_ctx));
    }

    #[test]
    fn runtime_kv_quality_overrides_the_requested_label() {
        let log = "noise\nresource_plan: {\"kv_quality\":\"f16\",\"context\":58368}\n";
        assert_eq!(actual_kv_quality(log).as_deref(), Some("f16"));
    }

    #[test]
    fn winning_trial_records_the_exact_planned_tensor_split() {
        let arguments = vec![
            "-m".into(),
            "model.gguf".into(),
            "--tensor-split".into(),
            "32,32,36".into(),
            "-c".into(),
            "65536".into(),
        ];
        assert_eq!(
            command_argument(&arguments, &["--tensor-split", "-ts"]).as_deref(),
            Some("32,32,36")
        );
    }

    #[test]
    fn server_failure_log_tail_is_bounded_and_actionable() {
        let root = std::env::temp_dir().join(format!("ese-studio-log-tail-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).expect("create log fixture");
        let path = root.join("trial.log");
        fs::write(&path, "invalid parameter: --tensor-split\nhelp\nfooter\n")
            .expect("write log fixture");
        assert_eq!(log_tail(&path, 2), "invalid parameter: --tensor-split");
        fs::remove_dir_all(root).expect("remove log fixture");
    }

    #[test]
    fn real_server_trial_when_e2e_fixture_is_configured() {
        let Ok(model) = std::env::var("ESE_STUDIO_E2E_MODEL") else {
            return;
        };
        let Ok(ese) = std::env::var("ESE_STUDIO_E2E_BINARY") else {
            return;
        };
        let slots = std::env::var("ESE_STUDIO_E2E_SLOTS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(1);
        let log_root = std::env::temp_dir().join(format!("ese-studio-e2e-{}", Uuid::new_v4()));
        fs::create_dir_all(&log_root).expect("create e2e log directory");
        let result = run_trial(
            Path::new(&ese),
            Path::new(&model),
            1024,
            "q8_0",
            256,
            true,
            1,
            slots,
            "auto",
            "none",
            &AtomicBool::new(false),
            &log_root,
        );
        assert!(
            result.stable,
            "trial failed: {:?} ({})",
            result.error,
            result.log_path.display()
        );
        assert!(result.tokens_per_second.is_some_and(|speed| speed > 0.0));
    }
}
