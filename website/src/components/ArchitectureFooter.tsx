import { useState } from 'react';
import { Copy, Check, ArrowRight, ExternalLink, Terminal } from 'lucide-react';

const QUICKSTART_RECIPES = [
  {
    id: 'cli-bc5',
    title: 'Hardware TMU KV (--kv bc5_tmu · CUDA & Vulkan)',
    code: `llama-server -m Qwen4-35B-Alembic-v5-UD-IQ4_XS.gguf -ngl 999 -fa on \\
  -c 32768 --kv bc5_tmu`,
  },
  {
    id: 'cli-vulkan-dual',
    title: 'Vulkan Dual-GPU (dGPU + iGPU) & Remote Agent',
    code: `# Auto-plan dGPU + iGPU over Vulkan with low-bandwidth iGPU guardrails
./ese serve /models/model.gguf --backend vulkan --dual-gpu --kv bc5_tmu

# Drive a remote multi-GPU LAN workstation from your laptop
./ese agent --endpoint http://192.168.1.50:8080/v1`,
  },
  {
    id: 'cli-64stream-qwen4',
    title: '64-Stream Qwen4-35B (788.4 tok/s · 128K Ctx)',
    code: `llama-server -m Qwen4-35B-Alembic-v5-UD-IQ4_XS.gguf -ngl 999 -fa on \\
  -np 64 -c 131072 --kv bc5_tmu -ictk q8_0 --ssm-state-bf16 \\
  -ts 32,32,36 -ub 256`,
  },
  {
    id: 'cli-64stream',
    title: '64-Stream Gemma-4-26B (674.2 sust. / 960 peak)',
    code: `llama-server -m gemma-4-26B-A4B-IQ4_XS.gguf -ngl 999 -cmoe -fa on \\
  -np 64 -c 32768 --expert-vram-cache-mib 5120,4096,4096 \\
  --ctx-checkpoints 1 --threads-http 80 --metrics`,
  },
  {
    id: 'cli-1m',
    title: '1M Context (4.06 GiB TurboKV 3.0) on RTX 3080',
    code: `llama-cli -m Qwen4-35B-A3B.gguf -c 1048576 -ngl 999 -cmoe -fa on \\
  --expert-vram-cache-mib 8192 --flash-kv-stream --flash-kv-sparse \\
  --flash-kv-mgf -ctk turbo3_tcq -ctv turbo3_tcq -b 512 -ub 512`,
  },
  {
    id: 'cli-basic',
    title: 'Source Build & Hardware Plan',
    code: `./ese doctor
./ese build
./ese plan /models/gemma-4-26B-A4B-IQ4_XS.gguf --context 65536
./ese serve /models/gemma-4-26B-A4B-IQ4_XS.gguf`,
  },
];

export function ArchitectureFooter() {
  const [activeRecipe, setActiveRecipe] = useState(QUICKSTART_RECIPES[0].id);
  const [copied, setCopied] = useState(false);

  const recipe =
    QUICKSTART_RECIPES.find((r) => r.id === activeRecipe) ?? QUICKSTART_RECIPES[0];

  const copySnippet = async () => {
    try {
      await navigator.clipboard.writeText(recipe.code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failure
    }
  };

  return (
    <section className="section arch-footer-section">
      <div className="container">
        <div className="section-head">
          <span className="section-kicker mono">SYSTEMS ARCHITECTURE &amp; QUICKSTART</span>
          <h2 className="section-title">3-Tier Memory Hierarchy</h2>
          <p className="section-desc">
            Hot routed experts execute inside unbroken CUDA Graphs on GPU VRAM; warm experts and
            sparse FlashKV pages stay in bounded pinned host RAM; cold experts and lazy FP8/MXFP8
            Engram tables stream directly from NVMe over <code className="inline-code">io_uring O_DIRECT</code>.
          </p>
        </div>

        {/* Precision 3-Tier Flow Diagram */}
        <div className="arch-diagram">
          <div className="arch-tier arch-tier-l1">
            <div className="arch-tier-badge mono">TIER 1 · HOT L1</div>
            <h3>GPU VRAM SLRU Cache</h3>
            <ul className="arch-list mono">
              <li>Hardware TMU KV (--kv bc5_tmu · CUDA + Vulkan · 3.88x vs FP16)</li>
              <li>Desktop Vulkan uvec4 laptop shaders + Dual-GPU (dGPU + iGPU)</li>
              <li>Split Hot-L1 + Batched DeltaNet/QSA (-np 2..64 · 788.4 tok/s)</li>
              <li>64-slot LRU CUDA Graphs · BF16 SSM · KVBits &amp; Nemotron MTP</li>
            </ul>
          </div>

          <div className="arch-arrow" aria-hidden="true">
            <ArrowRight size={18} />
            <span className="mono">Zero-Sync DMA</span>
          </div>

          <div className="arch-tier arch-tier-l2">
            <div className="arch-tier-badge mono">TIER 2 · WARM L2</div>
            <h3>Bounded Pinned Host RAM</h3>
            <ul className="arch-list mono">
              <li>Explicit --expert-l2-ram-mib cap (16 GB PC fit)</li>
              <li>FlashKV Phase 6D MGF-Variance (100% hit · 7,040x)</li>
              <li>TurboKV 3.0 (4.06 GiB @ 1M · 4.92x vs FP16)</li>
              <li>DoSA++ folded-query indexer (6.19x-6.45x @ 128K)</li>
            </ul>
          </div>

          <div className="arch-arrow" aria-hidden="true">
            <ArrowRight size={18} />
            <span className="mono">io_uring O_DIRECT</span>
          </div>

          <div className="arch-tier arch-tier-l3">
            <div className="arch-tier-badge mono">TIER 3 · COLD L3</div>
            <h3>NVMe SSD &amp; UFS 4.0 Storage</h3>
            <ul className="arch-list mono">
              <li>Contiguous 4 KiB slot-packed .ese-expert-store</li>
              <li>Cross-layer L-&gt;L+1 predictive NVMe-&gt;L2 prefetch</li>
              <li>Zero-RAM lazy FP8 / MXFP8 Engram (--defer-ple)</li>
              <li>Android UFS 4.0 FlashKV prefix cache (14.22x TTFT)</li>
            </ul>
          </div>
        </div>

        {/* Quickstart CLI Panel */}
        <div className="panel quickstart-panel">
          <div className="quickstart-top">
            <div className="quickstart-tabs" role="tablist" aria-label="CLI recipes">
              {QUICKSTART_RECIPES.map((r) => (
                <button
                  key={r.id}
                  type="button"
                  role="tab"
                  aria-selected={activeRecipe === r.id}
                  className={`qs-tab mono ${activeRecipe === r.id ? 'active' : ''}`}
                  onClick={() => setActiveRecipe(r.id)}
                >
                  <Terminal size={13} />
                  <span>{r.title}</span>
                </button>
              ))}
            </div>
            <button type="button" className="copy-btn mono" onClick={copySnippet}>
              {copied ? <Check size={13} /> : <Copy size={13} />}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
          </div>
          <pre className="cmd-pre qs-pre">
            <code>{recipe.code}</code>
          </pre>
        </div>

        {/* Footer */}
        <footer className="site-footer">
          <div className="footer-left">
            <div className="footer-brand">
              <span className="brand-wordmark">ESE</span>
              <span className="mono footer-license">MIT License</span>
            </div>
            <p className="footer-note">
              Built on <code className="inline-code">ik_llama.cpp</code> and{' '}
              <code className="inline-code">llama.cpp</code> with original attribution retained.
              All benchmark figures are verified measurements on recorded hardware.
            </p>
          </div>

          <div className="footer-links">
            <a
              href="https://github.com/xero00000/expert-streaming-engine"
              target="_blank"
              rel="noreferrer"
            >
              <span>GitHub</span>
              <ExternalLink size={12} />
            </a>
            <a
              href="https://huggingface.co/xero0000"
              target="_blank"
              rel="noreferrer"
            >
              <span>Hugging Face (@xero0000)</span>
              <ExternalLink size={12} />
            </a>
            <a
              href="https://x.com/Xero_vrc"
              target="_blank"
              rel="noreferrer"
            >
              <span>X (@Xero_vrc)</span>
              <ExternalLink size={12} />
            </a>
            <a
              href="https://discord.gg/A7cHGupjKx"
              target="_blank"
              rel="noreferrer"
            >
              <span>Discord Community</span>
              <ExternalLink size={12} />
            </a>
            <a
              href="https://github.com/xero00000/expert-streaming-engine/blob/main/docs/paper/ese_paper.md"
              target="_blank"
              rel="noreferrer"
            >
              <span>Technical Paper</span>
              <ExternalLink size={12} />
            </a>
          </div>
        </footer>
      </div>
    </section>
  );
}
