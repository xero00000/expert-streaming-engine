import { useMemo, useState } from 'react';
import { X, ExternalLink, Copy, Check } from 'lucide-react';
import { BenchmarkCategory } from '../types';

interface SubmitBenchmarkModalProps {
  open: boolean;
  onClose: () => void;
}

const CATEGORIES: Exclude<BenchmarkCategory, 'All'>[] = [
  'Single GPU',
  'Multi-GPU Budget',
  'Workstation',
  'Android Mobile',
  'Long Context',
];

export function SubmitBenchmarkModal({ open, onClose }: SubmitBenchmarkModalProps) {
  const [gpu, setGpu] = useState('Single RTX 3080 10 GB (PCIe 4.0 x16)');
  const [vram, setVram] = useState('10');
  const [ram, setRam] = useState('32');
  const [os, setOs] = useState('Linux CUDA');
  const [category, setCategory] = useState<Exclude<BenchmarkCategory, 'All'>>('Single GPU');
  const [model, setModel] = useState('Gemma-4-26B-A4B');
  const [quant, setQuant] = useState('IQ4_XS (13.3 GiB)');
  const [contextLabel, setContextLabel] = useState('64K');
  const [slots, setSlots] = useState('1');
  const [kvMode, setKvMode] = useState('TurboKV 3.0 (turbo3_tcq)');
  const [prefill, setPrefill] = useState('');
  const [decode, setDecode] = useState('');
  const [powerW, setPowerW] = useState('');
  const [rawTelemetry, setRawTelemetry] = useState('');
  const [copied, setCopied] = useState(false);

  const payload = useMemo(() => {
    const parseOptNum = (val: string): number | null => {
      const n = Number(val.trim());
      return val.trim() !== '' && Number.isFinite(n) ? n : null;
    };
    const ctxUpper = contextLabel.trim().toUpperCase();
    let ctxTokens = 4096;
    if (ctxUpper.endsWith('M')) ctxTokens = Math.round(parseFloat(ctxUpper) * 1048576) || 1048576;
    else if (ctxUpper.endsWith('K')) ctxTokens = Math.round(parseFloat(ctxUpper) * 1024) || 4096;
    else if (Number.isFinite(Number(ctxUpper)) && Number(ctxUpper) > 0) ctxTokens = Number(ctxUpper);

    const jsonObj = {
      category,
      model: model.trim() || 'Model',
      quant: quant.trim() || 'GGUF',
      gpu: gpu.trim() || 'GPU',
      vram_gib: Number(vram) || 0,
      vram_total_gib: Number(vram) || 0,
      ram_gib: Number(ram) || 0,
      os: os.trim() || 'Linux',
      context_label: contextLabel.trim() || '4K',
      context_tokens: ctxTokens,
      slots: Math.max(1, Number(slots) || 1),
      kv_mode: kvMode.trim() || 'Q4_0',
      prefill_tps: parseOptNum(prefill),
      decode_tps: parseOptNum(decode),
      power_w: parseOptNum(powerW),
      verification: 'Submitted via ESE benchmark form',
    };

    const jsonStr = JSON.stringify(jsonObj, null, 2);
    const title = `[Benchmark] ${jsonObj.gpu} — ${jsonObj.model} (${
      jsonObj.decode_tps ? `${jsonObj.decode_tps} tok/s` : jsonObj.context_label
    })`;

    const body = [
      '### Hardware & Workload Summary',
      `- **GPU / Accelerator:** ${jsonObj.gpu}`,
      `- **VRAM / System RAM:** ${jsonObj.vram_gib} GiB VRAM / ${jsonObj.ram_gib} GiB RAM`,
      `- **OS / Runtime:** ${jsonObj.os}`,
      `- **Model & Quant:** ${jsonObj.model} (${jsonObj.quant})`,
      `- **Context / Slots:** ${jsonObj.context_label} · \`-np ${jsonObj.slots}\` · \`${jsonObj.kv_mode}\``,
      `- **Prefill / Decode:** ${jsonObj.prefill_tps ?? 'N/A'} PP / ${jsonObj.decode_tps ?? 'N/A'} TG tok/s${
        jsonObj.power_w ? ` @ ${jsonObj.power_w} W` : ''
      }`,
      '',
      '### Structured Benchmark JSON (Auto-Merged once `benchmark-verified`)',
      '```json',
      jsonStr,
      '```',
      '',
      '### Raw `ese bench` / `/v1/ese/telemetry` Output',
      '```text',
      rawTelemetry.trim() || '(Paste exact command flags and timing output here)',
      '```',
    ].join('\n');

    const issueUrl = `https://github.com/xero00000/expert-streaming-engine/issues/new?labels=benchmark-submission&title=${encodeURIComponent(
      title
    )}&body=${encodeURIComponent(body)}`;

    return { jsonStr, body, issueUrl };
  }, [
    category,
    model,
    quant,
    gpu,
    vram,
    ram,
    os,
    contextLabel,
    slots,
    kvMode,
    prefill,
    decode,
    powerW,
    rawTelemetry,
  ]);

  if (!open) return null;

  const copyPayload = async () => {
    try {
      await navigator.clipboard.writeText(payload.body);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failure
    }
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="submit-bench-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-panel">
        <div className="modal-header">
          <div>
            <span className="mono section-kicker">COMMUNITY LEADERBOARD</span>
            <h3 id="submit-bench-title" className="modal-title">
              Submit Your Hardware Benchmark
            </h3>
          </div>
          <button type="button" className="icon-close-btn" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </div>

        <p className="modal-subtitle">
          Fill in your verified run below. Clicking <strong>Open Pre-Filled GitHub Issue</strong>{' '}
          creates a structured submission tagged <code className="inline-code">benchmark-submission</code>.
          Once labeled <code className="inline-code">benchmark-verified</code>, your row merges
          live onto this leaderboard.
        </p>

        <div className="modal-form-grid">
          <label className="form-field">
            <span>GPU / Accelerator</span>
            <input value={gpu} onChange={(e) => setGpu(e.target.value)} />
          </label>
          <label className="form-field">
            <span>Category</span>
            <select
              value={category}
              onChange={(e) => setCategory(e.target.value as Exclude<BenchmarkCategory, 'All'>)}
            >
              {CATEGORIES.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
          <label className="form-field">
            <span>VRAM (GiB)</span>
            <input
              type="number"
              min={0}
              step={0.5}
              value={vram}
              onChange={(e) => setVram(e.target.value)}
            />
          </label>
          <label className="form-field">
            <span>Peak / System RAM (GiB)</span>
            <input
              type="number"
              min={1}
              step={0.5}
              value={ram}
              onChange={(e) => setRam(e.target.value)}
            />
          </label>
          <label className="form-field">
            <span>OS &amp; Backend</span>
            <input value={os} onChange={(e) => setOs(e.target.value)} />
          </label>
          <label className="form-field">
            <span>Model</span>
            <input value={model} onChange={(e) => setModel(e.target.value)} />
          </label>
          <label className="form-field">
            <span>Quantization</span>
            <input value={quant} onChange={(e) => setQuant(e.target.value)} />
          </label>
          <label className="form-field">
            <span>KV Mode</span>
            <input value={kvMode} onChange={(e) => setKvMode(e.target.value)} />
          </label>
          <label className="form-field">
            <span>Context (e.g. 64K, 1M)</span>
            <input value={contextLabel} onChange={(e) => setContextLabel(e.target.value)} />
          </label>
          <label className="form-field">
            <span>Slots (-np)</span>
            <input
              type="number"
              min={1}
              value={slots}
              onChange={(e) => setSlots(e.target.value)}
            />
          </label>
          <label className="form-field">
            <span>Prefill (tok/s, optional)</span>
            <input
              type="number"
              step="0.01"
              placeholder="e.g. 719.74"
              value={prefill}
              onChange={(e) => setPrefill(e.target.value)}
            />
          </label>
          <label className="form-field">
            <span>Decode (tok/s)</span>
            <input
              type="number"
              step="0.01"
              placeholder="e.g. 128.49"
              value={decode}
              onChange={(e) => setDecode(e.target.value)}
            />
          </label>
          <label className="form-field">
            <span>GPU Power (W, optional)</span>
            <input
              type="number"
              step="1"
              placeholder="e.g. 265"
              value={powerW}
              onChange={(e) => setPowerW(e.target.value)}
            />
          </label>
        </div>

        <label className="form-field form-field-full">
          <span>Raw `ese bench` / `/v1/ese/telemetry` Paste (Optional)</span>
          <textarea
            rows={4}
            placeholder="Paste launch flags, ESE version, and timing / telemetry lines..."
            value={rawTelemetry}
            onChange={(e) => setRawTelemetry(e.target.value)}
          />
        </label>

        <div className="modal-json-preview">
          <span className="mono muted-xs">STRUCTURED JSON PAYLOAD PREVIEW</span>
          <pre className="cmd-pre modal-pre">
            <code>{payload.jsonStr}</code>
          </pre>
        </div>

        <div className="modal-actions">
          <button type="button" className="btn-secondary" onClick={copyPayload}>
            {copied ? <Check size={15} /> : <Copy size={15} />}
            <span>{copied ? 'Markdown Copied' : 'Copy Markdown'}</span>
          </button>
          <a
            href={payload.issueUrl}
            target="_blank"
            rel="noreferrer"
            className="btn-primary"
          >
            <span>Open Pre-Filled GitHub Issue</span>
            <ExternalLink size={15} />
          </a>
        </div>
      </div>
    </div>
  );
}
