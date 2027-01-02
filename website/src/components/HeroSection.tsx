import { useRef, useState } from 'react';
import {
  Download,
  Volume2,
  VolumeX,
  RotateCcw,
  Maximize2,
  Play,
  Pause,
  ShieldCheck,
  FileText,
  Monitor,
  Terminal,
  Smartphone,
  ArrowRight,
} from 'lucide-react';
import { PlatformOS, ReleaseSnapshot } from '../types';
import { formatBytes } from '../hooks/useGitHubReleases';

interface HeroSectionProps {
  release: ReleaseSnapshot;
  detectedOS: PlatformOS;
}

const HERO_TELEMETRY = [
  { label: 'Concurrent Streams', value: '256 (1.05M Ctx)', accent: true },
  { label: 'All-Live / Peak Decode', value: '897.7 / 1,347.2 tok/s', accent: true },
  { label: 'Full Chat E2E (81K tok)', value: '556.5 tok/s', accent: true },
  { label: 'Peak VRAM (3 GPUs)', value: '21.82 GiB', accent: false },
  { label: 'KV + GDN Stack', value: 'LastKV MMA + BC5_TMU', accent: false },
];

const VERIFIED_PILLARS = [
  {
    metric: '788.4 tok/s · 64 Streams',
    sub: '12.3 tok/s/stream · 128K total ctx · 24.2 GiB VRAM',
    label: 'Qwen4-35B-Alembic-v5 (bc5_tmu + BF16 SSM)',
  },
  {
    metric: 'bc5_tmu · CUDA + Vulkan',
    sub: '3.88x smaller KV · 33/33 Vulkan parity · 71.83 tok/s @ 26K',
    label: 'Idle GPU Texture Units · Zero-Copy + Staging Fallback',
  },
  {
    metric: '330.9 tok/s pp512 · 1G GPU',
    sub: 'Non-DP4A uvec4 laptop shaders · 17.8x NTFS FlashKV reload',
    label: 'v2.15.0 Surface Book Maxwell 1 GiB (Vulkan + Windows QA)',
  },
  {
    metric: '128.49 tok/s (4.84x)',
    sub: '4.84x vs stock (26.53) · 13.25 GiB Peak RAM',
    label: 'Single 10 GB RTX 3080 · Gemma-4-26B',
  },
  {
    metric: '1M Ctx · 4.06 GiB KV',
    sub: '719.74 PP / 53.65 TG · 100% NIAH @ 500K+',
    label: 'Qwen4-35B TurboKV 3.0 on RTX 3080',
  },
  {
    metric: '145 GiB in 27.33 GiB',
    sub: '83.7% L1 hit · 100% Pooled DSA NIAH',
    label: 'Hy4.1-flash 512E/16A on 26 GB VRAM',
  },
];

const V220_HIGHLIGHTS = [
  {
    metric: '256 Streams · 1,347.2 tok/s',
    sub: '897.7 live / 556.5 full 1.05M-ctx chat E2E · 21.82 GiB VRAM',
    label: 'Sharded per-waiter server queue, uncapped target_argmax <= 2048, BF16 cross-GPU wire & Tensor-Core LastKV MMA prefill (+15.0% full chat / 2.78x pure decode)',
  },
  {
    metric: '+51.6% Zero-Flag Auto-Pin',
    sub: '96.4 -> 146.1 tok/s default · +37.9% non-greedy temp=0.7 (101.3 -> 139.7)',
    label: 'Topology-aware single-GPU auto-pinning bypasses PCIe x1/x4 splits; pinned CUDA_Host logits + zero-alloc raw-float Top-K eliminates 2.72 ms/tok CPU sampling overhead',
  },
  {
    metric: 'CUDA + ARMv9 Roofline',
    sub: 'IQ3_XXS +7.4% (register signs) · 30-layer SILU ssm_norm fusion · NEON/AVX2 GDN',
    label: 'Carry-free IQ2/IQ3 register signs, non-pow2 topk_moe (1..512), register-pipelined BC5_TMU, ARM YIELD/acq_rel barrier & auto-repack under --no-mmap',
  },
  {
    metric: 'Dead-Code Purge & Studio CI',
    sub: '-736 lines #if 0 dead code · Windows Rust clippy green · Android LAN Remote',
    label: 'Audited dead-code cleanup across 9 backends, fixed Windows ESE Studio CI clippy gate, and kept 197/197 Python + 58/58 Rust tests green',
  },
];

const ECON_COMPARISON_ROWS = [
  {
    metric: 'Hardware / Cloud Cost',
    consumer: '~$950 used (3060 Ti 8G + 2080S 8G + 3080 10G)',
    cloud: '~$12K-$15K hardware · ~$2/hr (~$1,450/mo 24/7)',
  },
  {
    metric: 'Memory & Bandwidth',
    consumer: '26 GiB VRAM (1,704 GB/s combined) + 3-Tier RAM/NVMe',
    cloud: '80 GiB HBM2e (1,935 GB/s)',
  },
  {
    metric: 'Verified Swarm Serving',
    consumer: '256 streams @ 897.7 live / 1,347.2 decode (Flash-10B, 1.05M ctx) · 788.4 Qwen4-35B (64x)',
    cloud: 'Comparable local inference capacity & decode bandwidth',
  },
  {
    metric: 'Long-Context KV Efficiency',
    consumer: 'LastKV MMA + bc5_tmu 38.8x compression (0 MiB dup, WikiText-2 +0.26%)',
    cloud: 'Standard FP16 / software quantized KV',
  },
];

export function HeroSection({ release, detectedOS }: HeroSectionProps) {
  const [selectedOS, setSelectedOS] = useState<PlatformOS>(detectedOS);
  const [muted, setMuted] = useState(true);
  const [paused, setPaused] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const base = import.meta.env.BASE_URL;

  const toggleMute = () => {
    const v = videoRef.current;
    if (!v) return;
    const next = !muted;
    v.muted = next;
    setMuted(next);
  };

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      void v.play();
      setPaused(false);
    } else {
      v.pause();
      setPaused(true);
    }
  };

  const handleReplay = () => {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = 0;
    void v.play();
    setPaused(false);
  };

  const handleFullscreen = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.requestFullscreen) {
      void v.requestFullscreen();
    }
  };

  return (
    <section id="top" className="hero-section">
      <div className="container">
        <div className="hero-header">
          <div className="eyebrow-row">
            <span className="eyebrow-badge mono">
              {release.tag} · 256-STREAM SWARMS · LASTKV MMA + BC5_TMU · HARDWARE ROOFLINE · MIT
            </span>
            <span className="eyebrow-sep">·</span>
            <span className="eyebrow-note mono">
              897.7 LIVE / 1,347.2 TOK/S DECODE (256x) · 1.05M CONTEXT · 21.82 GiB VRAM
            </span>
          </div>

          <h1 className="hero-title">
            Datacenter-class AI on everyday gaming GPUs &amp; laptops — faster, longer context, zero cloud rent.
          </h1>

          <p className="hero-subtitle">
            Built on <code className="inline-code">ik_llama.cpp</code> and{' '}
            <code className="inline-code">llama.cpp</code>, ESE puts your GPU&apos;s idle texture
            units to work compressing KV cache (<code className="inline-code">--kv bc5_tmu</code> +{' '}
            <code className="inline-code">--lastkv</code>) on <strong>CUDA and Desktop Vulkan</strong>,
            serves <strong>256 simultaneous streams (1.05M ctx)</strong> on consumer cards,
            auto-pins single-GPU fits (+51.6%), and streams 145 GiB MoEs + 1M-token contexts across
            VRAM, RAM, NVMe, laptops, and Android flagships.
          </p>
        </div>

        {/* Live 256-Stream Optical-Zoom Video Showcase */}
        <div className="hero-video-card">
          <div className="video-topbar">
            <div className="video-topbar-left">
              <span className="rec-dot" aria-hidden="true" />
              <span className="mono video-caption">
                1x REAL-TIME OPTICAL ZOOM · 256 SIMULTANEOUS ALEMBIC-FLASH-10B STREAMS · 1.05M CTX · 3x SUB-$400 GPUs
              </span>
            </div>
            <div className="video-controls" role="group" aria-label="Video controls">
              <button
                type="button"
                className="vid-btn"
                onClick={togglePlay}
                title={paused ? 'Play video' : 'Pause video'}
              >
                {paused ? <Play size={13} /> : <Pause size={13} />}
                <span>{paused ? 'Play' : 'Pause'}</span>
              </button>
              <button
                type="button"
                className={`vid-btn ${!muted ? 'vid-btn-active' : ''}`}
                onClick={toggleMute}
                title={muted ? 'Unmute audio' : 'Mute audio'}
              >
                {muted ? <VolumeX size={13} /> : <Volume2 size={13} />}
                <span>{muted ? 'Unmute' : 'Muted Off'}</span>
              </button>
              <button type="button" className="vid-btn" onClick={handleReplay} title="Replay">
                <RotateCcw size={13} />
                <span>Replay</span>
              </button>
              <button
                type="button"
                className="vid-btn"
                onClick={handleFullscreen}
                title="Fullscreen"
              >
                <Maximize2 size={13} />
                <span className="hide-xs">Fullscreen</span>
              </button>
            </div>
          </div>

          <div className="video-frame">
            <video
              ref={videoRef}
              src={`${base}media/hero-256-streams.mp4`}
              poster={`${base}media/hero-256-poster.jpg`}
              autoPlay
              muted
              loop
              playsInline
              preload="metadata"
              onPlay={() => setPaused(false)}
              onPause={() => setPaused(true)}
            />
          </div>

          <div className="hero-stat-strip">
            {HERO_TELEMETRY.map((stat) => (
              <div key={stat.label} className="stat-cell">
                <span className="stat-label">{stat.label}</span>
                <span className={`stat-value mono ${stat.accent ? 'text-emerald' : ''}`}>
                  {stat.value}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Dynamic OS-Aware Release Download Bar */}
        <div className="download-bar" id="download">
          <div className="download-bar-header">
            <div>
              <div className="download-kicker">
                <span className="mono text-emerald">ESE STUDIO + NATIVE RUNTIME</span>
                <span className="pill-subtle mono">{release.tag}</span>
                <span className="detected-tag">
                  Detected: <strong>{detectedOS.toUpperCase()}</strong>
                </span>
              </div>
              <p className="download-desc">
                Bundled desktop installers and native Android APK fetched directly from GitHub
                Releases.
              </p>
            </div>

            <div className="os-tabs" role="tablist" aria-label="Target operating system">
              <button
                type="button"
                role="tab"
                aria-selected={selectedOS === 'linux'}
                className={`os-tab ${selectedOS === 'linux' ? 'active' : ''}`}
                onClick={() => setSelectedOS('linux')}
              >
                <Terminal size={14} />
                <span>Linux</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={selectedOS === 'windows'}
                className={`os-tab ${selectedOS === 'windows' ? 'active' : ''}`}
                onClick={() => setSelectedOS('windows')}
              >
                <Monitor size={14} />
                <span>Windows</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={selectedOS === 'android'}
                className={`os-tab ${selectedOS === 'android' ? 'active' : ''}`}
                onClick={() => setSelectedOS('android')}
              >
                <Smartphone size={14} />
                <span>Android</span>
              </button>
            </div>
          </div>

          <div className="download-actions-grid">
            {selectedOS === 'linux' && (
              <>
                {release.linuxCudaAppImage && (
                  <a href={release.linuxCudaAppImage.url} className="btn-primary dl-primary">
                    <Download size={16} />
                    <div className="dl-btn-text">
                      <span>Linux CUDA AppImage</span>
                      <span className="mono dl-meta">
                        NVIDIA x86_64 · {formatBytes(release.linuxCudaAppImage.size)}
                      </span>
                    </div>
                  </a>
                )}
                {release.linuxCudaDeb && (
                  <a href={release.linuxCudaDeb.url} className="btn-secondary dl-secondary">
                    <Download size={15} />
                    <div className="dl-btn-text">
                      <span>CUDA .deb</span>
                      <span className="mono dl-meta">{formatBytes(release.linuxCudaDeb.size)}</span>
                    </div>
                  </a>
                )}
                {release.linuxCudaRpm && (
                  <a href={release.linuxCudaRpm.url} className="btn-secondary dl-secondary">
                    <Download size={15} />
                    <div className="dl-btn-text">
                      <span>CUDA .rpm</span>
                      <span className="mono dl-meta">{formatBytes(release.linuxCudaRpm.size)}</span>
                    </div>
                  </a>
                )}
                {release.linuxCpuAppImage && (
                  <a href={release.linuxCpuAppImage.url} className="btn-secondary dl-secondary">
                    <Download size={15} />
                    <div className="dl-btn-text">
                      <span>CPU AppImage</span>
                      <span className="mono dl-meta">
                        {formatBytes(release.linuxCpuAppImage.size)}
                      </span>
                    </div>
                  </a>
                )}
                {release.linuxCpuDeb && (
                  <a href={release.linuxCpuDeb.url} className="btn-secondary dl-secondary">
                    <Download size={15} />
                    <div className="dl-btn-text">
                      <span>CPU .deb</span>
                      <span className="mono dl-meta">{formatBytes(release.linuxCpuDeb.size)}</span>
                    </div>
                  </a>
                )}
                {release.linuxCpuRpm && (
                  <a href={release.linuxCpuRpm.url} className="btn-secondary dl-secondary">
                    <Download size={15} />
                    <div className="dl-btn-text">
                      <span>CPU .rpm</span>
                      <span className="mono dl-meta">{formatBytes(release.linuxCpuRpm.size)}</span>
                    </div>
                  </a>
                )}
              </>
            )}

            {selectedOS === 'windows' && (
              <>
                {release.windowsExe && (
                  <a href={release.windowsExe.url} className="btn-primary dl-primary">
                    <Download size={16} />
                    <div className="dl-btn-text">
                      <span>Windows x64 Installer (.exe)</span>
                      <span className="mono dl-meta">
                        CPU + CUDA bundle · {formatBytes(release.windowsExe.size)}
                      </span>
                    </div>
                  </a>
                )}
                {release.windowsMsi && (
                  <a href={release.windowsMsi.url} className="btn-secondary dl-secondary">
                    <Download size={15} />
                    <div className="dl-btn-text">
                      <span>Windows x64 (.msi)</span>
                      <span className="mono dl-meta">{formatBytes(release.windowsMsi.size)}</span>
                    </div>
                  </a>
                )}
                <a href="#planner" className="btn-secondary dl-secondary">
                  <ArrowRight size={15} />
                  <div className="dl-btn-text">
                    <span>Check Rig Fit</span>
                    <span className="mono dl-meta">Interactive ese plan</span>
                  </div>
                </a>
              </>
            )}

            {selectedOS === 'android' && (
              <>
                {release.androidApk && (
                  <a href={release.androidApk.url} className="btn-primary dl-primary">
                    <Download size={16} />
                    <div className="dl-btn-text">
                      <span>Android ARM64 (.apk)</span>
                      <span className="mono dl-meta">
                        {release.androidApk.tag} · UFS 4.0 FlashKV + AI Hotspot
                      </span>
                    </div>
                  </a>
                )}
                <a
                  href="https://huggingface.co/xero0000/Qwen4-35B-A3B-ESE-Mobile-GGUF"
                  target="_blank"
                  rel="noreferrer"
                  className="btn-secondary dl-secondary"
                >
                  <ArrowRight size={15} />
                  <div className="dl-btn-text">
                    <span>Qwen4-35B Mobile GGUF</span>
                    <span className="mono dl-meta">9.46 GiB ESE-JCD5</span>
                  </div>
                </a>
                <a
                  href="https://huggingface.co/xero0000/Gemma-4-26B-A4B-It-ESE-Mobile-GGUF"
                  target="_blank"
                  rel="noreferrer"
                  className="btn-secondary dl-secondary"
                >
                  <ArrowRight size={15} />
                  <div className="dl-btn-text">
                    <span>Gemma-4-26B Mobile GGUF</span>
                    <span className="mono dl-meta">7.49 GiB Pocket Trellis</span>
                  </div>
                </a>
              </>
            )}
          </div>

          <div className="download-footer">
            <div className="download-links">
              <a href={release.checksumUrl} target="_blank" rel="noreferrer" className="meta-link">
                <ShieldCheck size={14} />
                <span className="mono">SHA256SUMS</span>
              </a>
              <a href={release.releaseUrl} target="_blank" rel="noreferrer" className="meta-link">
                <FileText size={14} />
                <span className="mono">Release Notes ({release.tag})</span>
              </a>
              <a
                href="https://github.com/xero00000/expert-streaming-engine/blob/main/docs/install.md"
                target="_blank"
                rel="noreferrer"
                className="meta-link"
              >
                <span className="mono">Install &amp; Verification Guide</span>
              </a>
            </div>
            <span className="platform-footnote">
              Linux CUDA/CPU verified end-to-end; Windows CPU &amp; signed NSIS updates verified
              locally (physical Windows NVIDIA unqualified).
            </span>
          </div>
        </div>

        {/* What's New in v2.20.0 */}
        <div className="econ-card">
          <div className="econ-card-header">
            <div>
              <span className="section-kicker mono">
                NEW IN V2.20.0 · HARDWARE-ROOFLINE WAVES 1–4, 256-STREAM RECORD &amp; DEAD-CODE CLEANUP
              </span>
              <h2 className="econ-card-title">
                256-Stream Swarm Hits 897.7 tok/s Live (1,347.2 Decode), +51.6% Zero-Flag Auto-Pin &amp; +37.9% Non-Greedy Decode
              </h2>
              <p className="econ-card-subtitle">
                Full 4-wave roofline pass across CUDA, runtime/sampler, server queues, and ARMv9 CPU:
                <code className="inline-code">256</code> live{' '}
                <code className="inline-code">Qwen4-Alembic-Flash-10B</code> streams (
                <code className="inline-code">1.05M</code> ctx) jump from{' '}
                <code className="inline-code">484.1 → 556.5 tok/s</code> full chat E2E (
                <code className="inline-code">897.7</code> all-live /{' '}
                <code className="inline-code">998.0</code> peak /{' '}
                <code className="inline-code">1,347.2 tok/s</code> pure decode burst) in{' '}
                <code className="inline-code">21.82 GiB</code> VRAM, while zero-flag single-GPU
                auto-pinning lifts default <code className="inline-code">UD-IQ4_XS</code> from{' '}
                <code className="inline-code">96.4 → 146.1 tok/s</code> and pinned + zero-alloc
                Top-K lifts <code className="inline-code">--temp 0.7</code> decode{' '}
                <code className="inline-code">101.25 → 139.67 tok/s</code>.
              </p>
            </div>
            <div className="econ-hero-badge mono">
              <span className="econ-hero-num text-emerald">1,347.2 tok/s</span>
              <span className="econ-hero-cap">256 Streams · 897.7 Live · 21.82 GiB VRAM</span>
            </div>
          </div>

          <div className="pillars-grid">
            {V220_HIGHLIGHTS.map((item) => (
              <div key={item.metric} className="pillar-card">
                <div className="pillar-metric mono">{item.metric}</div>
                <div className="pillar-sub mono">{item.sub}</div>
                <div className="pillar-label">{item.label}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Consumer Rig vs Stock Cloud A100 80 GB Economics Card */}
        <div className="econ-card">
          <div className="econ-card-header">
            <div>
              <span className="section-kicker mono">
                REAL-WORLD ECONOMICS · HONEST HARDWARE COMPARISON
              </span>
              <h2 className="econ-card-title">
                ~$950 GeForce Rig vs. Stock Cloud A100 80 GB
              </h2>
              <p className="econ-card-subtitle">
                Three used consumer GPUs (RTX 3060 Ti 8G + RTX 2080S 8G + RTX 3080 10G) running
                ESE match a single NVIDIA A100 80 GB for local inference capacity and decode
                bandwidth — for less than three weeks of 24/7 cloud rent.
              </p>
            </div>
            <div className="econ-hero-badge mono">
              <span className="econ-hero-num text-emerald">1,347.2 tok/s</span>
              <span className="econ-hero-cap">256-stream Flash-10B · 788.4 Qwen4-35B (64x)</span>
            </div>
          </div>

          <div className="econ-table-wrap">
            <table className="econ-table">
              <thead>
                <tr>
                  <th>Dimension</th>
                  <th className="econ-col-highlight">~$950 Consumer 3-GPU Rig + ESE</th>
                  <th>1x NVIDIA A100 80 GB (Cloud / Stock)</th>
                </tr>
              </thead>
              <tbody>
                {ECON_COMPARISON_ROWS.map((row) => (
                  <tr key={row.metric}>
                    <td className="econ-metric-cell">{row.metric}</td>
                    <td className="econ-consumer-cell mono">{row.consumer}</td>
                    <td className="econ-cloud-cell mono">{row.cloud}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="econ-caveat">
            <strong>Honest caveat:</strong> Real A100/H100 accelerators still lead by{' '}
            <span className="mono">~2.5x+</span> on raw compute-bound training FLOPS and massive
            dense prefill. ESE specifically closes the gap where local AI is bottlenecked: VRAM
            capacity, KV cache compression, and multi-stream decode bandwidth.
          </p>
        </div>

        {/* Measured Highlights Grid */}
        <div className="pillars-grid">
          {VERIFIED_PILLARS.map((item) => (
            <div key={item.label} className="pillar-card">
              <div className="pillar-metric mono">{item.metric}</div>
              <div className="pillar-sub mono">{item.sub}</div>
              <div className="pillar-label">{item.label}</div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
