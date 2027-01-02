# ESE Studio

ESE Studio is the Linux and Windows desktop control center for Expert Streaming Engine. Use it to see what your PC can run, inspect a launch plan and measure the result. ESE remains the technical model-planning and serving authority.

This foundation includes:

- automatic GGUF discovery from user-configured folders;
- a streaming local-model chat with stop, regenerate, clear, and persistent
  on-device conversation history;
- Hugging Face GGUF search, hardware-fit quant recommendations, and
  revision-pinned resumable downloads with speed and ETA;
- available models in the primary view and missing manual profiles in a collapsed **Unavailable profiles** section;
- user-configurable CLI app profiles with persistent embedded PTY terminals;
- configurable 1/2/4-session concurrent serving for both dense and GPU-cached MoE + FlashKV models, with total
  context divided visibly across independent local clients;
- a live **Mission Control Telemetry HUD** polling `/v1/ese/telemetry` with real-time 3-tier L1/L2/L3 expert gauges, Radix CoW zero-copy KV savings, `-np` slot activity, and a `16 GB PC FIT` Peak Host RSS badge;
- FlashKV Phase 6C/6D & `v2.20.0` controls including Hardware-Roofline Speedups (topology-aware single-GPU auto-pinning, pinned CUDA host logits + zero-alloc raw-float Top-K, Tensor-Core `LastKV + bc5_tmu` MMA LSE prefill, sharded server queues), Embedded `LastKV` (`--lastkv`), `Q8_0` GDN state (`--ssm-state-q8`), Native Elastic Growing KV (`--kv-auto` / `--kv-elastic`), `--auto-vram` Elastic VMM, `--expert-l2-ram-mib` 3-tier RAM cap, `--radix-prefix-sharing`, `--chunked-prefill-tokens`, Hardware Texture KV (`bc5_tmu` on CUDA & Vulkan + `--tmu-sparse-kv`), native GDN & KL-anchored TTT-LoRA cartridges (`--gdn-cartridge`), multi-GPU parallel `io_uring` GGUF loading, `TurboKV` (`turbo4_0` / `turbo3_tcq`) KV precision, shared multi-slot native GPU `MTP` with zero-replay SSM rollback, Workspace-Prewarmed `SAM` (`--spec-sam-corpus`), a dedicated **Desktop LAN Server** (with Desktop-only Vulkan GPU and Hybrid `dGPU + iGPU` modes), and a native **Desktop & Android → PC LAN Remote ESE Agent & Swarm UI**;
- Quick, Standard, and Exhaustive measured sweeps (including `turbo4_0` KV and `SAM` speculation) with a safe 90% context promotion default;
- an advanced concurrency objective that verifies simultaneous slot occupancy
  and ranks aggregate throughput before saving a session count;
- per-trial checkpoints, cancellation/resume, exclusive-GPU safety, and active-model restoration;
- one-click promotion of verified context, KV, and batch settings into future model launches;
- optional, off-by-default sharing of sanitized verified-sweep summaries through **Help improve ESE**;
- a bundled ESE launcher/native runtime and an updater interface that verifies signed artifacts;
- privacy-safe prefilled GitHub bug reports from visible errors;
- versioned TOML configuration in the operating system's application-config
  directory, with the exact path shown in Settings.

Sweep previews only describe the search matrix and never count as evidence. A verified result is shown only after Studio has launched the real ESE-planned `llama-server`, passed its health check, and measured completion throughput. Interrupted matching sweeps resume from their last per-trial checkpoint.

Concurrent 1/2/4-session serving supports both dense resident plans and GPU-resident MoE + FlashKV plans (`-np 2..4`, verified for multi-sequence output parity). Disk-deferred `stream` plans continue to use one session safely.

Qwen 4 family models (`qwen4exp`, `qwen4`, `qwen4moe`, and Day-1 `qwen4air`) are
first-class supported architectures in ESE Studio 2.0 (labeled **Qwen 4**), with
direct launch support for text inference, TurboKV, FlashKV Sparse, and `SAM` /
`MTP` speculative decoding.

Before a measured sweep starts, Studio stops its managed model and checks for
unmanaged `llama-server` instances and external CUDA processes using at least
512 MiB in aggregate. A blocked preflight identifies the process and PID rather
than recording performance while another workload owns substantial VRAM.

## Hugging Face model hub

Search results are limited to repositories tagged GGUF. Studio reads repository
file metadata, excludes auxiliary `mmproj`/imatrix files, combines split model
shards, and labels each recognized quant as **Resident**, **Hybrid/cache**, or
**Streamed** using the local ESE hardware report. The recommendation is the
highest quality that preserves conservative GPU headroom, then the best option
within currently available RAM; advanced users can choose any listed quant.

Downloads may target any configured model folder. Studio checks a 5% free-space
margin, pins the repository revision, rejects paths escaping the model folder,
refuses symlink replacement, verifies expected file sizes, and retains `.part`
files when cancelled so the next attempt can resume. Existing complete files
are recognized rather than overwritten. Use `HF_TOKEN` or
`HUGGING_FACE_HUB_TOKEN` for gated/private repositories.

## Linux install

The AppImage, DEB and RPM packages contain both Studio and ESE, with separate
CPU and CUDA variants. New users can follow the [first conversation guide](../docs/START_HERE.md).
The v2.20.0 candidate AppImage signatures and local installation/recovery checks
were verified before publication. AppImage and Windows NSIS packages use signed
automatic updates; DEB/RPM use their package manager. See the
[installation guide](../docs/install.md) for exact filenames and verification limits.

The Linux ESE launcher requires Python 3.10 or newer and the system OpenMP
runtime. DEB and RPM packages declare these dependencies. AppImage users must
provide them on the host (`python3` and `libgomp1` on Ubuntu/Debian, or `python3`
and `libgomp` on Fedora). The AppImage also uses the host's graphical session.

The CPU package runs without an NVIDIA driver. A Linux CUDA package bundles
the CUDA runtime, cuBLAS, and linked NCCL shared libraries and their license
notices; it requires a compatible NVIDIA driver on the host. The CUDA toolkit
is required to build that package from source. Select a CPU package for a
system without an NVIDIA driver.

Use `pnpm package:linux` when building the Linux release packages. This entry
point preserves NVIDIA runtime files and keeps host driver libraries out of
the AppImage. Linux release packaging currently targets x86_64.

For a local source build from the repository root, run:

```bash
./studio/scripts/install-local.sh
```

The installer checks commands and system libraries first. When required
packages are missing on a supported distribution, it prints them and asks
before using `sudo`; it never installs packages silently. It builds the ESE
runtime with CUDA when detected (CPU otherwise), installs it beside Studio,
and writes `ese-studio` plus `ese` launchers to `~/.local/bin`.

To run only the non-mutating preflight from the repository root, use
`./studio/install.sh --check`.

For development:

```bash
pnpm install
pnpm tauri dev
```

## Windows source install

The Windows installer bundles a CUDA-enabled ESE runtime for NVIDIA GPUs and
includes a separate driver-independent CPU runtime selected when CUDA hardware
is unavailable. Users do not
need CMake, a compiler, Python, or the CUDA toolkit to run the installed app.
The CUDA toolkit is only required when building the Windows package from
source.

Open PowerShell in `studio` and run:

```powershell
.\install.ps1 -Check
.\install.ps1
```

The preflight checks Python, CMake, Node.js, Rust, the Visual Studio C++ Build
Tools, WebView2, and pnpm. When required software is missing, the installer
shows the complete list and asks before using `winget`; nothing is installed
silently. It separately asks before installing the PyInstaller build dependency,
then builds a standalone `ese.exe` and native runtime before producing
signed-ready NSIS (`.exe`) and MSI installers under
`src-tauri\target\release\bundle\`.

## Updates

Open **Settings → Updates** and choose **Check for updates**. Studio uses the
public release manifest on GitHub and accepts only artifacts signed by the ESE
updater key. The download reports progress, is verified before installation,
and restarts Studio when complete. Windows NSIS and Linux AppImage installs
support the full in-app replacement flow; DEB/RPM users should install the next
native package with their package manager.

## Configuration

Studio creates no configuration file until settings are saved. Linux defaults
discover `~/models` and `~/.local/share/ese/models`; Windows defaults discover
`%USERPROFILE%\models` and `%USERPROFILE%\Documents\ESE\models`. Installed
agent CLIs are discovered from platform-appropriate PATH, Cargo, Bun, npm, NVM,
and Scoop locations.

The configuration file is stored under the platform application-config
directory selected by the operating system. On Linux this is normally
`$XDG_CONFIG_HOME/ese/studio.toml`, or `~/.config/ese/studio.toml` when
`XDG_CONFIG_HOME` is unset; on Windows it is under the user's roaming AppData
directory. Studio Settings displays the exact resolved path.

The first Studio launch presents one optional **Help improve ESE** switch. It
can be changed later in Settings. Turning it off also removes locally queued,
not-yet-uploaded benchmark summaries. Shared payloads exclude prompts,
responses, usernames, hostnames, local paths, raw logs, and raw error text.
Turning sharing off cannot retract an anonymous result already accepted by the
private collector or a grouped statistic already published on GitHub.

The TOML format is versioned and designed to remain editable outside the GUI. Both camelCase and snake_case field names are accepted when reading. Studio writes camelCase. Commands and paths live in TOML; secrets must use environment-variable references or the operating system credential manager rather than plaintext values.

```toml
version = 1
onboardingComplete = true
helpImproveEse = false
modelRoots = ["/home/me/models", "/run/media/me/model-drive"]
safeContextMargin = 0.9

[[apps]]
id = "codex"
name = "Codex"
command = "codex"
args = []
endpointAware = true
```

## Supported platforms

Linux packages are produced as DEB and RPM files. Windows packages are produced
as NSIS and MSI installers. Android (`arm64-v8a`) APKs are built natively from
the same Tauri v2 project with responsive mobile layouts (mobile header, 5-tab
bottom navigation bar, touch-friendly cards) and built-in **AI Hotspot** LAN
serving.

## Android & AI Hotspot

ESE Studio runs natively on Android (`arm64-v8a`, targeting Snapdragon 8 Elite
and modern ARMv8.6+ `i8mm` devices) both **rooted and rootless**:

- **Bundled Native Runtime**: `studio/scripts/build-android.sh` stages stripped
  `libggml.so` (custom Oryon v2 `i8mm SMMLA` + Prime-first weighted scheduler,
  Adreno 830 Vulkan 1.3, and Hexagon v79 HTP QNN backend), `libllama.so`,
  `libllama_server.so`, `libc++_shared.so`, and Qualcomm QNN HTP v79 runtime
  libraries into `jniLibs/arm64-v8a/` with `useLegacyPackaging = true` for
  rootless Android 15/16 execution.
- **Built-in AI Hotspot**: The **AI Hotspot** tab (available on Android and
  Desktop) binds `llama-server` to `0.0.0.0:8080`, auto-detects LAN / Mobile
  Hotspot IPv4 addresses and adjacent Engram files (`--ngram-file`), supports
  Oryon CPU / Hybrid Adreno GPU / Hexagon NPU profiles, bounded 8-thread UFS 4.0
  LFU expert caching or `MADV_RANDOM` zero-copy `mmap`, opt-in `K=6` EMNLP Eq. 4
  norm-compensated routing, optional Bearer API key auth, and keeps Android's
  `EseKeepAliveService` foreground service + WakeLock + WiFiLock active while
  serving LAN clients.
- **Build command** (requires Android NDK r29, JDK 17, and `aarch64-linux-android` Rust target):

```bash
./studio/scripts/build-android.sh
```

## Release validation

Use Node.js 22.22.2 (`../.node-version`), pnpm 11.19.0 (the
`packageManager` field) and Rust 1.96.0 (`../rust-toolchain.toml`). CI uses
the same versions. Keep `node_modules` local to this checkout; replacing a
symlinked dependency tree can modify another worktree. Corepack users can
run `corepack pnpm` in place of `pnpm`.

```bash
pnpm install --frozen-lockfile
pnpm build
cargo fmt --manifest-path src-tauri/Cargo.toml --all -- --check
cargo clippy --locked --manifest-path src-tauri/Cargo.toml --all-targets --all-features -- -D warnings
cargo test --locked --manifest-path src-tauri/Cargo.toml
pnpm package:linux --bundles appimage,deb,rpm --config src-tauri/tauri.unsigned.conf.json # Linux source packages
pnpm tauri build --bundles nsis,msi --config src-tauri/tauri.unsigned.conf.json      # Windows source package
```

GitHub Actions repeats these checks on Ubuntu and Windows and publishes the DEB,
RPM, NSIS, and MSI packages as CI artifacts. The protected tagged-release
workflow has separate Linux CPU/CUDA jobs, builds all six Linux packages and
both Windows installers, and signs updater artifacts with
`TAURI_SIGNING_PRIVATE_KEY`. Collection uses explicit platform/runtime names
and records each package set's source commit, SHA-256 and byte count. Release
preparation requires all eight packages from the tagged source commit before
generating checksums or updater metadata.

`pnpm package:linux` selects `latest-cpu.json` or `latest-cuda.json` from the
native build's CMake configuration; an explicit mismatched
`ESE_PACKAGE_VARIANT` is rejected before staging replaces an existing runtime.
`ESE_RUNTIME_BUILD_DIR` selects exactly that build directory, without falling
back to a different runtime. These feeds preserve the installed Linux variant.
The legacy `latest.json` uses the CPU AppImage for older CPU installations and
the dual-runtime Windows installer. AppImage automatic updates require signed
artifacts; DEB/RPM users install the matching variant manually.

The workflow attaches packages, signatures, provenance and checksum files to
the GitHub release. Its implementation/local checks do not establish that new
installers have been built, signed or qualified. The maintainer's
recoverable private-key backup is stored outside the repository with mode
`0600`; only the public key is committed.
