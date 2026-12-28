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
  { label: 'Concurrent Streams', value: '64', accent: true },
  { label: 'Sustained / Peak', value: '674.2 / 960 tok/s', accent: true },
  { label: 'Total VRAM Used', value: '19.4 GiB', accent: false },
  { label: 'Peak Host RAM', value: '13.8 GiB', accent: false },
  { label: 'Avg GPU Power', value: '326 W', accent: false },
];

const VERIFIED_PILLARS = [
  {
    metric: '128.49 tok/s',
    sub: '4.84x vs stock (26.53)',
    label: 'Single 10 GB RTX 3080 · Gemma-4-26B',
  },
  {
    metric: '1M Ctx · 4.06 GiB KV',
    sub: '719.74 PP / 53.65 TG · 100% NIAH @ 500K+',
    label: 'Qwen4-35B TurboKV 3.0 on RTX 3080',
  },
  {
    metric: '2,052 B/tok · 14.8x',
    sub: '6.19x-6.45x DoSA++ @ 128K (99.99% recall)',
    label: 'KVBits Split-K + Sparse Indexing',
  },
  {
    metric: '100% Hit · 7,040x',
    sub: 'Less PCIe KV · 67.7%-73.4% CacheSpec-MoE',
    label: 'FlashKV MGF + Zero-DMA Speculation',
  },
  {
    metric: '145 GiB in 27.33 GiB',
    sub: '83.7% L1 hit · 100% Pooled DSA NIAH',
    label: 'Hy4.1-flash 512E/16A on 26 GB VRAM',
  },
  {
    metric: '14.22x UFS 4.0 TTFT',
    sub: '4.92x TurboKV · +71.6% SER · 14.46-17.48 tok/s',
    label: 'Galaxy S25 Ultra (Android 12 GB)',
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
              CUDA-GRAPH 3-TIER MoE ENGINE · MIT LICENSE
            </span>
            <span className="eyebrow-sep">·</span>
            <span className="eyebrow-note mono">
              VRAM L1 -&gt; PINNED RAM L2 -&gt; io_uring NVMe L3
            </span>
          </div>

          <h1 className="hero-title">
            Stream 145 GiB MoE models and 1M-token contexts on consumer hardware.
          </h1>

          <p className="hero-subtitle">
            Built on <code className="inline-code">ik_llama.cpp</code> and{' '}
            <code className="inline-code">llama.cpp</code>, Expert Streaming Engine turns
            mismatched GPUs, bounded host RAM, NVMe storage, and Android flagships into a
            unified low-latency inference stack with zero-sync expert caching, TurboKV 3.0,
            and ESE Studio.
          </p>
        </div>

        {/* Live 64-Stream Video Showcase */}
        <div className="hero-video-card">
          <div className="video-topbar">
            <div className="video-topbar-left">
              <span className="rec-dot" aria-hidden="true" />
              <span className="mono video-caption">
                1x REAL-TIME CAPTURE · 64 SIMULTANEOUS GEMMA-4-26B (IQ4_XS) STREAMS · 3x SUB-$400 GPUs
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
              src={`${base}media/hero-64-streams.mp4`}
              poster={`${base}media/hero-64-poster.jpg`}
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
