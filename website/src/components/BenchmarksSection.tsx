import { useMemo, useState } from 'react';
import { ArrowUpDown, Plus, Search, ExternalLink, CheckCircle2 } from 'lucide-react';
import { BenchmarkCategory, BenchmarkEntry } from '../types';
import { SubmitBenchmarkModal } from './SubmitBenchmarkModal';

interface BenchmarksSectionProps {
  benchmarks: BenchmarkEntry[];
  liveCommunityCount: number;
  loading: boolean;
}

const FILTER_CATEGORIES: BenchmarkCategory[] = [
  'All',
  'Single GPU',
  'Multi-GPU Budget',
  'Workstation',
  'Android Mobile',
  'Long Context',
];

type SortKey = 'decode_tps' | 'prefill_tps' | 'context_tokens' | 'ram_gib' | 'slots';

export function BenchmarksSection({
  benchmarks,
  liveCommunityCount,
  loading,
}: BenchmarksSectionProps) {
  const [activeCategory, setActiveCategory] = useState<BenchmarkCategory>('All');
  const [query, setQuery] = useState('');
  const [sortKey, setSortKey] = useState<SortKey>('decode_tps');
  const [sortAsc, setSortAsc] = useState<boolean>(false);
  const [modalOpen, setModalOpen] = useState<boolean>(false);

  const featuredCards = useMemo(
    () => benchmarks.filter((b) => b.featured).slice(0, 6),
    [benchmarks]
  );

  const filteredRows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = benchmarks.filter((row) => {
      const matchesCat =
        activeCategory === 'All' ||
        row.category === activeCategory ||
        row.categories.includes(activeCategory);
      if (!matchesCat) return false;
      if (!q) return true;
      return (
        row.model.toLowerCase().includes(q) ||
        row.gpu.toLowerCase().includes(q) ||
        row.quant.toLowerCase().includes(q) ||
        row.kv_mode.toLowerCase().includes(q) ||
        row.verification.toLowerCase().includes(q)
      );
    });

    return [...list].sort((a, b) => {
      const av = a[sortKey] ?? -1;
      const bv = b[sortKey] ?? -1;
      return sortAsc ? av - bv : bv - av;
    });
  }, [benchmarks, activeCategory, query, sortKey, sortAsc]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc((prev) => !prev);
    } else {
      setSortKey(key);
      setSortAsc(false);
    }
  };

  return (
    <section id="benchmarks" className="section">
      <div className="container">
        <div className="section-head section-head-split">
          <div>
            <span className="section-kicker mono">MEASURED HARDWARE EVIDENCE</span>
            <h2 className="section-title">Verified Benchmarks Leaderboard</h2>
            <p className="section-desc">
              Every row records exact hardware, quant, context, and verification gates. Community
              submissions labeled <code className="inline-code">benchmark-verified</code> on GitHub
              Issues merge automatically.
            </p>
          </div>
          <div className="section-head-actions">
            <span className="sync-pill mono">
              <CheckCircle2 size={13} className="text-emerald" />
              <span>
                {benchmarks.length} verified runs
                {liveCommunityCount > 0 ? ` (+${liveCommunityCount} live GH)` : ''}
              </span>
            </span>
            <button
              type="button"
              className="btn-primary"
              onClick={() => setModalOpen(true)}
            >
              <Plus size={16} />
              <span>Submit Your Benchmark</span>
            </button>
          </div>
        </div>

        {/* Highlight Cards */}
        {featuredCards.length > 0 && (
          <div className="bench-highlights-grid">
            {featuredCards.map((item) => (
              <div key={item.id} className="bench-highlight-card">
                <div className="bench-card-top">
                  <span className="badge-cat mono">{item.category}</span>
                  <span className="mono muted-xs">{item.release}</span>
                </div>
                <div className="bench-card-model">{item.model}</div>
                <div className="bench-card-gpu">{item.gpu}</div>
                <div className="bench-card-metric mono">
                  {item.decode_tps !== null ? (
                    <>
                      <span className="text-emerald">{item.decode_tps} tok/s</span>
                      {item.peak_tps ? (
                        <span className="muted-xs"> / {item.peak_tps} peak</span>
                      ) : item.prefill_tps ? (
                        <span className="muted-xs"> · {item.prefill_tps} PP</span>
                      ) : null}
                    </>
                  ) : item.prefill_tps !== null ? (
                    <>
                      <span className="text-emerald">{item.prefill_tps} tok/s</span>
                      <span className="muted-xs"> · pp512 (Vulkan)</span>
                    </>
                  ) : (
                    <span className="text-mint">Verified MXFP8 · 64C Pool</span>
                  )}
                </div>
                <div className="bench-card-meta mono">
                  <span>Ctx: {item.context_label}</span>
                  {item.ram_gib > 0 ? (
                    <span>RAM: {item.ram_gib} GiB</span>
                  ) : item.vram_gib > 0 ? (
                    <span>VRAM: {item.vram_gib} GiB</span>
                  ) : item.kv_size_label ? (
                    <span>KV: {item.kv_size_label}</span>
                  ) : null}
                  {item.power_w ? <span>{item.power_w} W</span> : <span>-np {item.slots}</span>}
                </div>
                <div className="bench-card-verify">{item.verification}</div>
              </div>
            ))}
          </div>
        )}

        {/* Filter & Search Bar */}
        <div className="table-toolbar">
          <div className="filter-pills" role="tablist" aria-label="Filter benchmarks by category">
            {FILTER_CATEGORIES.map((cat) => (
              <button
                key={cat}
                type="button"
                role="tab"
                aria-selected={activeCategory === cat}
                className={`filter-pill ${activeCategory === cat ? 'active' : ''}`}
                onClick={() => setActiveCategory(cat)}
              >
                {cat}
              </button>
            ))}
          </div>

          <label className="search-box">
            <Search size={14} className="search-icon" />
            <input
              type="search"
              placeholder="Filter model, GPU, KV..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
        </div>

        {/* Sortable Table */}
        <div className="table-shell">
          <table className="bench-table">
            <thead>
              <tr>
                <th>Model &amp; Quant</th>
                <th>Hardware &amp; OS</th>
                <th>
                  <button
                    type="button"
                    className={`sort-th ${sortKey === 'context_tokens' ? 'active' : ''}`}
                    onClick={() => toggleSort('context_tokens')}
                  >
                    <span>Context / KV</span>
                    <ArrowUpDown size={12} />
                  </button>
                </th>
                <th className="num">
                  <button
                    type="button"
                    className={`sort-th ${sortKey === 'slots' ? 'active' : ''}`}
                    onClick={() => toggleSort('slots')}
                  >
                    <span>-np</span>
                    <ArrowUpDown size={12} />
                  </button>
                </th>
                <th className="num">
                  <button
                    type="button"
                    className={`sort-th ${sortKey === 'prefill_tps' ? 'active' : ''}`}
                    onClick={() => toggleSort('prefill_tps')}
                  >
                    <span>Prefill</span>
                    <ArrowUpDown size={12} />
                  </button>
                </th>
                <th className="num">
                  <button
                    type="button"
                    className={`sort-th ${sortKey === 'decode_tps' ? 'active' : ''}`}
                    onClick={() => toggleSort('decode_tps')}
                  >
                    <span>Decode</span>
                    <ArrowUpDown size={12} />
                  </button>
                </th>
                <th className="num">
                  <button
                    type="button"
                    className={`sort-th ${sortKey === 'ram_gib' ? 'active' : ''}`}
                    onClick={() => toggleSort('ram_gib')}
                  >
                    <span>RAM / VRAM</span>
                    <ArrowUpDown size={12} />
                  </button>
                </th>
                <th>Verification Gate</th>
              </tr>
            </thead>
            <tbody>
              {loading && (
                <tr>
                  <td colSpan={8} className="empty-cell mono">
                    Loading verified benchmarks...
                  </td>
                </tr>
              )}
              {!loading && filteredRows.length === 0 && (
                <tr>
                  <td colSpan={8} className="empty-cell mono">
                    No matching benchmarks found for current filters.
                  </td>
                </tr>
              )}
              {filteredRows.map((row) => (
                <tr key={row.id}>
                  <td>
                    <div className="cell-strong">{row.model}</div>
                    <div className="cell-sub mono">{row.quant}</div>
                  </td>
                  <td>
                    <div className="cell-main">{row.gpu}</div>
                    <div className="cell-sub mono">
                      {row.os}
                      {row.power_w ? ` · ${row.power_w} W` : ''}
                    </div>
                  </td>
                  <td>
                    <div className="mono cell-main">{row.context_label}</div>
                    <div className="cell-sub mono">{row.kv_mode}</div>
                  </td>
                  <td className="num mono">{row.slots}</td>
                  <td className="num mono">
                    {row.prefill_tps !== null ? `${row.prefill_tps.toFixed(1)}` : '—'}
                  </td>
                  <td className="num mono">
                    {row.decode_tps !== null ? (
                      <div>
                        <span className="text-emerald cell-strong">
                          {row.decode_tps.toFixed(row.decode_tps >= 100 ? 1 : 2)}
                        </span>
                        {row.peak_tps && (
                          <div className="cell-sub">{row.peak_tps} peak</div>
                        )}
                      </div>
                    ) : (
                      <span className="text-mint">Verified</span>
                    )}
                  </td>
                  <td className="num mono">
                    <div>
                      {row.ram_gib > 0
                        ? `${row.ram_gib}G RAM`
                        : row.kv_size_label
                          ? row.kv_size_label
                          : '—'}
                    </div>
                    <div className="cell-sub">
                      {row.vram_gib > 0
                        ? `${row.vram_gib}G VRAM`
                        : row.os.includes('Android')
                          ? 'ARM64/UFS'
                          : '0 MiB dup'}
                    </div>
                  </td>
                  <td>
                    <div className="verify-cell">
                      <span>{row.verification}</span>
                      <div className="verify-tags">
                        <span
                          className={`source-tag mono ${
                            row.source === 'Community Verified' ? 'tag-community' : ''
                          }`}
                        >
                          {row.source}
                        </span>
                        {row.issue_url && (
                          <a
                            href={row.issue_url}
                            target="_blank"
                            rel="noreferrer"
                            className="issue-link mono"
                          >
                            Issue <ExternalLink size={11} />
                          </a>
                        )}
                      </div>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <SubmitBenchmarkModal open={modalOpen} onClose={() => setModalOpen(false)} />
    </section>
  );
}
