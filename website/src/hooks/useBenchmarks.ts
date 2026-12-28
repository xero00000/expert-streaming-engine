import { useEffect, useState } from 'react';
import { BenchmarkCategory, BenchmarkEntry } from '../types';

const VALID_CATEGORIES: Set<Exclude<BenchmarkCategory, 'All'>> = new Set([
  'Single GPU',
  'Multi-GPU Budget',
  'Workstation',
  'Android Mobile',
  'Long Context',
]);

interface RawIssue {
  number: number;
  html_url: string;
  body: string | null;
  user?: { login?: string };
}

function parseIssueBenchmark(issue: RawIssue): BenchmarkEntry | null {
  if (!issue.body) return null;
  const jsonBlocks = Array.from(issue.body.matchAll(/```json\s*([\s\S]*?)```/gi));
  for (const match of jsonBlocks) {
    try {
      const parsed = JSON.parse(match[1]) as Record<string, unknown>;
      const model = typeof parsed.model === 'string' ? parsed.model.trim() : '';
      const gpu = typeof parsed.gpu === 'string' ? parsed.gpu.trim() : '';
      if (!model || !gpu || model.length > 140 || gpu.length > 160) continue;

      const rawCat = typeof parsed.category === 'string' ? parsed.category.trim() : 'Single GPU';
      const category: Exclude<BenchmarkCategory, 'All'> = VALID_CATEGORIES.has(
        rawCat as Exclude<BenchmarkCategory, 'All'>
      )
        ? (rawCat as Exclude<BenchmarkCategory, 'All'>)
        : 'Single GPU';

      const decodeNum =
        typeof parsed.decode_tps === 'number' && Number.isFinite(parsed.decode_tps)
          ? parsed.decode_tps
          : null;
      const prefillNum =
        typeof parsed.prefill_tps === 'number' && Number.isFinite(parsed.prefill_tps)
          ? parsed.prefill_tps
          : null;
      const powerNum =
        typeof parsed.power_w === 'number' && Number.isFinite(parsed.power_w)
          ? parsed.power_w
          : null;

      return {
        id: `gh-issue-${issue.number}`,
        category,
        categories: [category],
        featured: false,
        source: 'Community Verified',
        model,
        quant: typeof parsed.quant === 'string' ? parsed.quant : 'Custom',
        gpu,
        vram_gib: typeof parsed.vram_gib === 'number' ? parsed.vram_gib : 0,
        vram_total_gib: typeof parsed.vram_total_gib === 'number' ? parsed.vram_total_gib : 0,
        ram_gib: typeof parsed.ram_gib === 'number' ? parsed.ram_gib : 0,
        os: typeof parsed.os === 'string' ? parsed.os : 'Linux',
        context_label: typeof parsed.context_label === 'string' ? parsed.context_label : '4K',
        context_tokens: typeof parsed.context_tokens === 'number' ? parsed.context_tokens : 4096,
        slots: typeof parsed.slots === 'number' ? parsed.slots : 1,
        kv_mode: typeof parsed.kv_mode === 'string' ? parsed.kv_mode : 'Q4_0',
        prefill_tps: prefillNum,
        decode_tps: decodeNum,
        peak_tps: typeof parsed.peak_tps === 'number' ? parsed.peak_tps : null,
        power_w: powerNum,
        verification:
          typeof parsed.verification === 'string'
            ? parsed.verification
            : `Verified GitHub submission #${issue.number}`,
        release: typeof parsed.release === 'string' ? parsed.release : 'Community',
        issue_url: issue.html_url,
        author: issue.user?.login,
      };
    } catch {
      // Ignore malformed json block
    }
  }
  return null;
}

export function useBenchmarks(): {
  benchmarks: BenchmarkEntry[];
  liveCommunityCount: number;
  loading: boolean;
} {
  const [benchmarks, setBenchmarks] = useState<BenchmarkEntry[]>([]);
  const [liveCommunityCount, setLiveCommunityCount] = useState(0);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const controller = new AbortController();

    async function load() {
      let baseRows: BenchmarkEntry[] = [];
      try {
        const baseUrl = `${import.meta.env.BASE_URL}data/community_benchmarks.json`;
        const res = await fetch(baseUrl, { signal: controller.signal });
        if (res.ok) {
          const payload = (await res.json()) as { benchmarks?: BenchmarkEntry[] };
          baseRows = payload.benchmarks ?? [];
        }
      } catch {
        // Keep empty if cancelled
      }

      setBenchmarks(baseRows);
      setLoading(false);

      // Merge live GitHub issues labeled benchmark-verified
      try {
        const ghRes = await fetch(
          'https://api.github.com/repos/xero00000/expert-streaming-engine/issues?labels=benchmark-verified&state=all&per_page=30',
          {
            headers: { Accept: 'application/vnd.github+json' },
            signal: controller.signal,
          }
        );
        if (!ghRes.ok) return;
        const issues = (await ghRes.json()) as RawIssue[];
        const parsed = issues
          .map(parseIssueBenchmark)
          .filter((item): item is BenchmarkEntry => item !== null);
        if (parsed.length > 0) {
          setLiveCommunityCount(parsed.length);
          setBenchmarks((prev) => {
            const seen = new Set(prev.map((r) => r.id));
            return [...prev, ...parsed.filter((p) => !seen.has(p.id))];
          });
        }
      } catch {
        // Ignore network/rate-limit errors gracefully
      }
    }

    load();
    return () => controller.abort();
  }, []);

  return { benchmarks, liveCommunityCount, loading };
}
