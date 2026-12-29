import { Activity, SlidersHorizontal, Zap, Smartphone } from 'lucide-react';

const STUDIO_FEATURES = [
  {
    icon: SlidersHorizontal,
    title: 'Desktop LAN Server (CUDA, Vulkan & Dual-GPU)',
    desc: 'Cleanly separated from Android AI Hotspot with Desktop-only Vulkan GPU and Hybrid (dGPU + iGPU) LAN modes, Config Sweeper, and editable .launch.txt profiles.',
  },
  {
    icon: Activity,
    title: 'Native Desktop ESE Agent & Swarm UI',
    desc: 'Built-in coding agent and single-task swarm interface powered by bundled ese_agent — drive local models or a remote multi-GPU LAN workstation straight from your laptop.',
  },
  {
    icon: Zap,
    title: 'Mission Control HUD & Windows Hardening',
    desc: 'Live /v1/ese/telemetry gauges, $/kWh power vs. API cost estimator, legacy NVIDIA driver fallback, clean process-tree teardown, and 17.8x NTFS FlashKV reload speedup.',
  },
  {
    icon: Smartphone,
    title: 'Android AI Hotspot & 1-Tap Model Hub',
    desc: 'Native Tauri v2 Android client with LAN OpenAI server (0.0.0.0:8080), UFS 4.0 FlashKV prefix caching, Dynamic SER, and 1-tap Hugging Face discovery.',
  },
];

export function StudioSection() {
  const base = import.meta.env.BASE_URL;

  return (
    <section id="studio" className="section">
      <div className="container">
        <div className="section-head">
          <span className="section-kicker mono">NATIVE DESKTOP &amp; MOBILE WORKBENCH</span>
          <h2 className="section-title">ESE Studio (Desktop + Android)</h2>
          <p className="section-desc">
            Real unretouched interface captures from ESE Studio on Linux desktop and Samsung
            Galaxy S25 Ultra. Local chat stays local; model downloads pull straight from Hugging
            Face with automatic companion Engram bundling.
          </p>
        </div>

        <div className="studio-showcase-grid">
          {/* Desktop Frame */}
          <figure className="device-card desktop-device">
            <div className="device-chrome">
              <div className="chrome-dots" aria-hidden="true">
                <span />
                <span />
                <span />
              </div>
              <span className="mono chrome-title">
                ESE Studio · Mission Control HUD (-np 4 Radix CoW · 114.7 tok/s · 15.58 GiB RSS)
              </span>
            </div>
            <div className="device-media-wrap">
              <img
                src={`${base}media/studio-desktop.jpg`}
                alt="ESE Studio desktop Mission Control HUD displaying 114.7 tok/s across 4 concurrent Gemma-4-26B slots, 6.68 GiB VRAM, 15.58 GiB Peak RSS, and 1.35 GiB Radix CoW savings"
                loading="lazy"
              />
            </div>
          </figure>

          {/* Android Phone Frame */}
          <figure className="device-card android-device">
            <div className="device-chrome">
              <span className="mono chrome-title">Galaxy S25 Ultra · Android ARM64</span>
            </div>
            <div className="phone-bezel-wrap">
              <div className="phone-bezel">
                <img
                  src={`${base}media/studio-android.jpg`}
                  alt="ESE Studio Android app running on Samsung Galaxy S25 Ultra showing Hugging Face GGUF hub, AI Hotspot toggle, and hardware-aware model discovery"
                  loading="lazy"
                />
              </div>
            </div>
          </figure>
        </div>

        <div className="studio-features-grid">
          {STUDIO_FEATURES.map((feat) => {
            const Icon = feat.icon;
            return (
              <div key={feat.title} className="feature-card">
                <div className="feature-icon-box">
                  <Icon size={17} />
                </div>
                <h3 className="feature-title">{feat.title}</h3>
                <p className="feature-desc">{feat.desc}</p>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
