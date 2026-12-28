import { useEffect, useState } from 'react';
import { CURATED_MODELS, isAllowedPublicRepo } from '../data/models';
import { CuratedModelItem, ModelFilterCategory } from '../types';

interface RawHFModel {
  id: string;
  downloads?: number;
  likes?: number;
  tags?: string[];
  private?: boolean;
}

function inferCategory(id: string, tags: string[]): Exclude<ModelFilterCategory, 'All'> {
  const lower = id.toLowerCase();
  const tagSet = new Set(tags.map((t) => t.toLowerCase()));
  if (lower.includes('alembic') || lower.includes('brisk')) return 'Alembic Series';
  if (lower.includes('palimpsest')) return 'Palimpsest';
  if (
    lower.includes('mobile') ||
    lower.includes('gguf') ||
    lower.includes('pruned') ||
    lower.includes('vram') ||
    lower.includes('mixed-q2k') ||
    lower.includes('imat') ||
    tagSet.has('gguf')
  ) {
    return 'Mobile / Compressed GGUF';
  }
  return 'Tools & Trainer';
}

export function useHFModels(): {
  models: CuratedModelItem[];
  totalDownloads: number;
  isLive: boolean;
} {
  const [models, setModels] = useState<CuratedModelItem[]>(CURATED_MODELS);
  const [isLive, setIsLive] = useState(false);

  useEffect(() => {
    const controller = new AbortController();

    async function load() {
      try {
        const res = await fetch(
          'https://huggingface.co/api/models?author=xero0000&sort=downloads&direction=-1',
          { signal: controller.signal }
        );
        if (!res.ok) return;
        const remote = (await res.json()) as RawHFModel[];
        if (!Array.isArray(remote)) return;

        const remoteMap = new Map<string, RawHFModel>();
        for (const m of remote) {
          if (!m.id || m.private || !isAllowedPublicRepo(m.id)) continue;
          remoteMap.set(m.id, m);
        }

        const merged: CuratedModelItem[] = CURATED_MODELS.map((item) => {
          if (item.kind !== 'hf-model') return item;
          const live = remoteMap.get(item.id);
          if (!live) return item;
          remoteMap.delete(item.id);
          return {
            ...item,
            downloads: typeof live.downloads === 'number' ? live.downloads : item.downloads,
            likes: typeof live.likes === 'number' ? live.likes : item.likes,
          };
        });

        // Include additional public @xero0000 GGUF/model repos beyond our curated set (excluding checkpoints & private)
        for (const [id, live] of remoteMap.entries()) {
          if (id.toLowerCase().includes('checkpoints') || id.toLowerCase().includes('framepack')) {
            continue;
          }
          const shortName = id.replace(/^xero0000\//, '');
          const tags = (live.tags ?? []).filter((t) => !t.includes(':') && t.length <= 20).slice(0, 4);
          merged.push({
            id,
            name: shortName,
            kind: 'hf-model',
            url: `https://huggingface.co/${id}`,
            category: inferCategory(id, live.tags ?? []),
            downloads: live.downloads ?? 0,
            likes: live.likes ?? 0,
            sizeLabel: tags.includes('gguf') ? 'GGUF Quantized' : 'Hugging Face Repo',
            highlightMetric: `${(live.downloads ?? 0).toLocaleString()} downloads`,
            summary: `Public @xero0000 release on Hugging Face calibrated for consumer-GPU inference with ESE.`,
            tags,
          });
        }

        setModels(merged);
        setIsLive(true);
      } catch {
        // Snapshot fallback already rendered
      }
    }

    load();
    return () => controller.abort();
  }, []);

  const totalDownloads = models.reduce(
    (sum, item) => sum + (item.kind === 'hf-model' ? item.downloads : 0),
    0
  );

  return { models, totalDownloads, isLive };
}
