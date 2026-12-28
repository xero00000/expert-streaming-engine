import { useEffect, useState } from 'react';
import { PlatformOS, ReleaseAsset, ReleaseSnapshot } from '../types';

const REPO = 'xero00000/expert-streaming-engine';
const FALLBACK_TAG = 'v2.14.0';
const FALLBACK_APK_TAG = 'v2.13.0';

function assetUrl(tag: string, name: string): string {
  return `https://github.com/${REPO}/releases/download/${tag}/${name}`;
}

const FALLBACK_RELEASE: ReleaseSnapshot = {
  tag: FALLBACK_TAG,
  publishedAt: '2026-12-28',
  releaseUrl: `https://github.com/${REPO}/releases/tag/${FALLBACK_TAG}`,
  checksumUrl: assetUrl(FALLBACK_TAG, 'SHA256SUMS'),
  windowsExe: {
    name: 'ESE-Studio_2.14.0_windows-x64-setup.exe',
    size: 783886542,
    url: assetUrl(FALLBACK_TAG, 'ESE-Studio_2.14.0_windows-x64-setup.exe'),
  },
  windowsMsi: {
    name: 'ESE-Studio_2.14.0_windows-x64.msi',
    size: 918360064,
    url: assetUrl(FALLBACK_TAG, 'ESE-Studio_2.14.0_windows-x64.msi'),
  },
  linuxCudaAppImage: {
    name: 'ESE-Studio_2.14.0_linux-x86_64_cuda.AppImage',
    size: 1571662328,
    url: assetUrl(FALLBACK_TAG, 'ESE-Studio_2.14.0_linux-x86_64_cuda.AppImage'),
  },
  linuxCudaDeb: {
    name: 'ESE-Studio_2.14.0_linux-x86_64_cuda.deb',
    size: 1547130160,
    url: assetUrl(FALLBACK_TAG, 'ESE-Studio_2.14.0_linux-x86_64_cuda.deb'),
  },
  linuxCudaRpm: {
    name: 'ESE-Studio_2.14.0_linux-x86_64_cuda.rpm',
    size: 2009613741,
    url: assetUrl(FALLBACK_TAG, 'ESE-Studio_2.14.0_linux-x86_64_cuda.rpm'),
  },
  linuxCpuAppImage: {
    name: 'ESE-Studio_2.14.0_linux-x86_64_cpu.AppImage',
    size: 98650616,
    url: assetUrl(FALLBACK_TAG, 'ESE-Studio_2.14.0_linux-x86_64_cpu.AppImage'),
  },
  linuxCpuDeb: {
    name: 'ESE-Studio_2.14.0_linux-x86_64_cpu.deb',
    size: 24730238,
    url: assetUrl(FALLBACK_TAG, 'ESE-Studio_2.14.0_linux-x86_64_cpu.deb'),
  },
  linuxCpuRpm: {
    name: 'ESE-Studio_2.14.0_linux-x86_64_cpu.rpm',
    size: 70549553,
    url: assetUrl(FALLBACK_TAG, 'ESE-Studio_2.14.0_linux-x86_64_cpu.rpm'),
  },
  androidApk: {
    name: 'ESE-Studio-2.13.0-android-arm64.apk',
    size: 56000000,
    url: assetUrl(FALLBACK_APK_TAG, 'ESE-Studio-2.13.0-android-arm64.apk'),
    tag: FALLBACK_APK_TAG,
  },
  isLive: false,
};

export function detectVisitorOS(): PlatformOS {
  if (typeof navigator === 'undefined') return 'linux';
  const ua = (navigator.userAgent || '').toLowerCase();
  if (ua.includes('android')) return 'android';
  if (ua.includes('windows') || ua.includes('win64') || ua.includes('win32')) {
    return 'windows';
  }
  return 'linux';
}

interface RawGitHubAsset {
  name: string;
  size: number;
  browser_download_url: string;
}

interface RawGitHubRelease {
  tag_name: string;
  draft: boolean;
  prerelease: boolean;
  published_at: string;
  html_url: string;
  assets: RawGitHubAsset[];
}

function pickAsset(assets: RawGitHubAsset[], test: (name: string) => boolean): ReleaseAsset | null {
  const found = assets.find((a) => test(a.name));
  if (!found) return null;
  return {
    name: found.name,
    size: found.size,
    url: found.browser_download_url,
  };
}

export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return '';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(0)} MiB`;
  return `${(bytes / 1024).toFixed(0)} KiB`;
}

export function useGitHubReleases(): {
  release: ReleaseSnapshot;
  detectedOS: PlatformOS;
} {
  const [release, setRelease] = useState<ReleaseSnapshot>(FALLBACK_RELEASE);
  const [detectedOS] = useState<PlatformOS>(() => detectVisitorOS());

  useEffect(() => {
    const controller = new AbortController();

    async function load() {
      try {
        const res = await fetch(
          `https://api.github.com/repos/${REPO}/releases?per_page=8`,
          {
            headers: { Accept: 'application/vnd.github+json' },
            signal: controller.signal,
          }
        );
        if (!res.ok) return;
        const list = (await res.json()) as RawGitHubRelease[];
        const stable = list.filter((r) => !r.draft && !r.prerelease);
        const latest = stable[0];
        if (!latest || !latest.tag_name) return;

        const assets = latest.assets || [];
        let androidApk: (ReleaseAsset & { tag: string }) | null = null;
        for (const rel of stable) {
          const apk = pickAsset(rel.assets || [], (n) => n.endsWith('.apk'));
          if (apk) {
            androidApk = { ...apk, tag: rel.tag_name };
            break;
          }
        }

        const checksum = pickAsset(assets, (n) => n === 'SHA256SUMS');

        setRelease({
          tag: latest.tag_name,
          publishedAt: (latest.published_at || '').slice(0, 10) || FALLBACK_RELEASE.publishedAt,
          releaseUrl: latest.html_url || `https://github.com/${REPO}/releases/tag/${latest.tag_name}`,
          checksumUrl: checksum?.url || assetUrl(latest.tag_name, 'SHA256SUMS'),
          windowsExe:
            pickAsset(assets, (n) => n.endsWith('-setup.exe')) ?? FALLBACK_RELEASE.windowsExe,
          windowsMsi:
            pickAsset(assets, (n) => n.endsWith('.msi')) ?? FALLBACK_RELEASE.windowsMsi,
          linuxCudaAppImage:
            pickAsset(assets, (n) => n.includes('_cuda.AppImage') && !n.endsWith('.sig')) ??
            FALLBACK_RELEASE.linuxCudaAppImage,
          linuxCudaDeb:
            pickAsset(assets, (n) => n.includes('_cuda.deb')) ?? FALLBACK_RELEASE.linuxCudaDeb,
          linuxCudaRpm:
            pickAsset(assets, (n) => n.includes('_cuda.rpm')) ?? FALLBACK_RELEASE.linuxCudaRpm,
          linuxCpuAppImage:
            pickAsset(assets, (n) => n.includes('_cpu.AppImage') && !n.endsWith('.sig')) ??
            FALLBACK_RELEASE.linuxCpuAppImage,
          linuxCpuDeb:
            pickAsset(assets, (n) => n.includes('_cpu.deb')) ?? FALLBACK_RELEASE.linuxCpuDeb,
          linuxCpuRpm:
            pickAsset(assets, (n) => n.includes('_cpu.rpm')) ?? FALLBACK_RELEASE.linuxCpuRpm,
          androidApk: androidApk ?? FALLBACK_RELEASE.androidApk,
          isLive: true,
        });
      } catch {
        // Fallback snapshot already active
      }
    }

    load();
    return () => controller.abort();
  }, []);

  return { release, detectedOS };
}
