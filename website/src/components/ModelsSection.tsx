import { useMemo, useState } from 'react';
import { Download, Heart, ExternalLink, GitBranch, Cpu, Sparkles } from 'lucide-react';
import { ALEMBIC_V5_SPOTLIGHT, ALEMBIC_V6_PREVIEW } from '../data/models';
import { CuratedModelItem, ModelFilterCategory } from '../types';

interface ModelsSectionProps {
  models: CuratedModelItem[];
  totalDownloads: number;
  isLive: boolean;
}

const MODEL_FILTERS: ModelFilterCategory[] = [
  'All',
  'Alembic Series',
  'Mobile / Compressed GGUF',
  'Palimpsest',
  'Tools & Trainer',
];

function formatCount(n: number): string {
  if (n >= 1000) return `${(n / 1000).toFixed(1)}K`;
  return String(n);
}

export function ModelsSection({ models, totalDownloads, isLive }: ModelsSectionProps) {
  const [filter, setFilter] = useState<ModelFilterCategory>('All');

  const visibleModels = useMemo(() => {
    if (filter === 'All') return models;
    return models.filter((m) => m.category === filter);
  }, [models, filter]);

  return (
    <section id="models" className="section">
      <div className="container">
        <div className="section-head section-head-split">
          <div>
            <span className="section-kicker mono">HUGGING FACE @xero0000 &amp; OPEN-SOURCE STACK</span>
            <h2 className="section-title">Models, Quants &amp; Companion Ecosystem</h2>
            <p className="section-desc">
              Public checkpoints trained on consumer hardware, Trellis mobile GGUFs calibrated
              for 6–12 GB targets, and the open-source training and compiler toolchain.
            </p>
          </div>
          <div className="section-head-actions">
            <span className="sync-pill mono">
              <span className="live-dot" aria-hidden="true" />
              <span>
                {totalDownloads.toLocaleString()} HF downloads{isLive ? ' · Live' : ''}
              </span>
            </span>
            <a
              href="https://huggingface.co/xero0000"
              target="_blank"
              rel="noreferrer"
              className="btn-secondary"
            >
              <span>Browse @xero0000</span>
              <ExternalLink size={14} />
            </a>
          </div>
        </div>

        {/* Spotlight Row: Alembic v5 + Coming Next Alembic v6 */}
        <div className="spotlight-grid">
          <div className="spotlight-card spotlight-primary">
            <div className="spotlight-head">
              <span className="badge-emerald mono">FLAGSHIP LOCAL RELEASE</span>
              <a
                href={ALEMBIC_V5_SPOTLIGHT.url}
                target="_blank"
                rel="noreferrer"
                className="meta-link mono"
              >
                <span>Hugging Face</span>
                <ExternalLink size={12} />
              </a>
            </div>
            <h3 className="spotlight-title">{ALEMBIC_V5_SPOTLIGHT.title}</h3>
            <p className="spotlight-sub">{ALEMBIC_V5_SPOTLIGHT.subtitle}</p>
            <p className="spotlight-body">{ALEMBIC_V5_SPOTLIGHT.details}</p>

            <div className="spotlight-metrics">
              {ALEMBIC_V5_SPOTLIGHT.metrics.map((m) => (
                <div key={m.label} className="spot-metric">
                  <span className="muted-xs mono">{m.label}</span>
                  <span className="spot-metric-val mono text-emerald">{m.value}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="spotlight-card spotlight-next">
            <div className="spotlight-head">
              <span className="badge-mint mono">
                <Sparkles size={12} /> ROADMAP · NEXT RELEASE
              </span>
            </div>
            <h3 className="spotlight-title">{ALEMBIC_V6_PREVIEW.title}</h3>
            <div className="equation-box mono">{ALEMBIC_V6_PREVIEW.equation}</div>
            <p className="spotlight-body">{ALEMBIC_V6_PREVIEW.summary}</p>
            <div className="tag-list">
              {ALEMBIC_V6_PREVIEW.tags.map((t) => (
                <span key={t} className="tag-chip mono">
                  {t}
                </span>
              ))}
            </div>
          </div>
        </div>

        {/* Filter Pills */}
        <div className="filter-pills models-filter-bar" role="tablist" aria-label="Model categories">
          {MODEL_FILTERS.map((cat) => (
            <button
              key={cat}
              type="button"
              role="tab"
              aria-selected={filter === cat}
              className={`filter-pill ${filter === cat ? 'active' : ''}`}
              onClick={() => setFilter(cat)}
            >
              {cat}
            </button>
          ))}
        </div>

        {/* Models & Repos Grid */}
        <div className="models-grid">
          {visibleModels.map((item) => (
            <a
              key={item.id}
              href={item.url}
              target="_blank"
              rel="noreferrer"
              className={`model-card ${item.featured ? 'model-card-featured' : ''}`}
            >
              <div className="model-card-top">
                <span className="badge-cat mono">
                  {item.kind === 'github-repo' ? (
                    <>
                      <GitBranch size={11} /> Repo
                    </>
                  ) : (
                    <>
                      <Cpu size={11} /> {item.category}
                    </>
                  )}
                </span>
                <div className="model-card-stats mono">
                  {item.kind === 'hf-model' && (
                    <>
                      <span title="Hugging Face downloads">
                        <Download size={12} /> {formatCount(item.downloads)}
                      </span>
                      {item.likes > 0 && (
                        <span title="Likes">
                          <Heart size={11} /> {item.likes}
                        </span>
                      )}
                    </>
                  )}
                  <ExternalLink size={12} className="card-ext" />
                </div>
              </div>

              <h3 className="model-card-title">{item.name}</h3>
              <div className="model-card-highlight mono text-emerald">{item.highlightMetric}</div>
              <p className="model-card-summary">{item.summary}</p>

              <div className="model-card-footer">
                <span className="mono muted-xs">{item.sizeLabel}</span>
                <div className="tag-list">
                  {item.tags.slice(0, 3).map((tag) => (
                    <span key={tag} className="tag-chip mono">
                      {tag}
                    </span>
                  ))}
                </div>
              </div>
            </a>
          ))}
        </div>
      </div>
    </section>
  );
}
