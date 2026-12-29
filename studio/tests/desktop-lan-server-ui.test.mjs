import assert from "node:assert/strict";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import {
  defaultHotspotBackend,
  defaultHotspotKvCacheType,
  defaultHotspotThreads,
  formatDisplayPath,
  getHotspotBackendOptions,
  getHotspotKvOptions,
  getMissionControlL3Copy,
  getServerViewMeta,
  normalizeHotspotBackend,
  normalizeHotspotKvCacheType,
} from "../src/platform-ui.ts";

const studioRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

const sampleModels = [
  {
    id: "m1",
    name: "Qwen3 Coder 30B A3B",
    path: "\\\\?\\C:\\Users\\user\\Models\\Qwen3-Coder-30B-A3B.Q4_K_M.gguf",
    sizeBytes: 18_800_000_000,
    available: true,
    architecture: "qwen3moe",
    quantization: "Q4_K_M",
    context: 131072,
    source: "discovered",
  },
];

const ANDROID_ONLY_STRINGS = [
  "Tri-Silicon",
  "Oryon",
  "Adreno",
  "Hexagon",
  "UFS 4.0",
  "UFS/RAM",
  "IQK NEON",
  "Hermes Mobile",
  "Root Performance Boost",
  "OLED Dim",
  "MADV_WILLNEED",
  "io_uring",
  "AI Hotspot",
  "Mobile Hotspot",
];

test("formatDisplayPath strips Windows verbatim drive and UNC prefixes cleanly", () => {
  assert.equal(
    formatDisplayPath("\\\\?\\C:\\Users\\user\\AppData\\Local\\ESE Studio\\ese.exe"),
    "C:\\Users\\user\\AppData\\Local\\ESE Studio\\ese.exe",
  );
  assert.equal(
    formatDisplayPath("\\\\?\\UNC\\fileserver\\models\\qwen.gguf"),
    "\\\\fileserver\\models\\qwen.gguf",
  );
  assert.equal(
    formatDisplayPath("\\\\?\\unc\\nas\\share\\llama.gguf"),
    "\\\\nas\\share\\llama.gguf",
  );
  assert.equal(
    formatDisplayPath("C:\\Models\\llama.gguf"),
    "C:\\Models\\llama.gguf",
  );
  assert.equal(
    formatDisplayPath("/home/user/models/llama.gguf"),
    "/home/user/models/llama.gguf",
  );
});

test("Desktop vs Android view metadata, backend normalization, KV defaults, and thread sizing", () => {
  for (const platform of ["windows", "linux", "macos"]) {
    const meta = getServerViewMeta(platform);
    assert.equal(meta.navLabel, "LAN Server");
    assert.equal(meta.title, "LAN Server");
    assert.match(meta.subtitle, /Wi-Fi or Ethernet LAN/);
    assert.equal(defaultHotspotBackend(platform), "auto");
    assert.equal(normalizeHotspotBackend(platform, "tri"), "auto");
    assert.equal(normalizeHotspotBackend(platform, "npu"), "auto");
    assert.equal(normalizeHotspotBackend(platform, "gpu"), "gpu");
    assert.equal(normalizeHotspotBackend(platform, "vulkan"), "vulkan");
    assert.equal(normalizeHotspotBackend(platform, "dual_gpu"), "dual_gpu");
    assert.equal(normalizeHotspotBackend(platform, "cpu"), "cpu");
    assert.equal(defaultHotspotKvCacheType(platform), "turbo4_0");
    assert.equal(normalizeHotspotKvCacheType(platform, "bc5_tmu"), "bc5_tmu");
    assert.deepEqual(
      getHotspotBackendOptions(platform).map((o) => o.id),
      ["auto", "gpu", "vulkan", "dual_gpu", "cpu"],
    );
    assert.ok(getHotspotKvOptions(platform).some((o) => o.value === "turbo4_0"));
    assert.ok(getHotspotKvOptions(platform).some((o) => o.value === "bc5_tmu"));
  }

  const androidMeta = getServerViewMeta("android");
  assert.equal(androidMeta.navLabel, "AI Hotspot");
  assert.equal(androidMeta.title, "AI Hotspot");
  assert.match(androidMeta.subtitle, /Mobile Hotspot/);
  assert.equal(defaultHotspotBackend("android"), "tri");
  assert.equal(normalizeHotspotBackend("android", "auto"), "tri");
  assert.equal(normalizeHotspotBackend("android", "npu"), "npu");
  assert.equal(defaultHotspotKvCacheType("android"), "turbo3_tcq");
  assert.deepEqual(
    getHotspotBackendOptions("android").map((o) => o.id),
    ["tri", "cpu", "gpu", "npu"],
  );

  // Laptop thread sizing prevents 2x oversubscription on 2C/4T machines.
  assert.equal(defaultHotspotThreads("windows", 4), 2);
  assert.equal(defaultHotspotThreads("linux", 16), 8);
  assert.equal(defaultHotspotThreads("windows", 64), 16);
  assert.equal(defaultHotspotThreads("windows", 2), 1);
  assert.equal(defaultHotspotThreads("windows", undefined), 4);
  assert.equal(defaultHotspotThreads("android", 4), 8);

  assert.equal(getMissionControlL3Copy("windows").hierarchySubtitle, "VRAM L1 → Bounded Pinned RAM L2 → Direct NVMe / SSD L3");
  assert.equal(getMissionControlL3Copy("macos").hierarchySubtitle, "VRAM L1 → Bounded Pinned RAM L2 → NVMe / SSD L3");
  assert.equal(getMissionControlL3Copy("linux").hierarchySubtitle, "VRAM L1 → Bounded Pinned RAM L2 → io_uring O_DIRECT NVMe L3");
});

test("HotspotPane and MissionControlPane render cleanly separated Desktop vs Android UI", async () => {
  const vite = await createServer({
    root: studioRoot,
    logLevel: "error",
    server: { middlewareMode: true, hmr: false, watch: null },
    appType: "custom",
    optimizeDeps: { noDiscovery: true },
  });
  try {
    const [{ HotspotPane }, { MissionControlPane }] = await Promise.all([
      vite.ssrLoadModule("/src/components/HotspotPane.tsx"),
      vite.ssrLoadModule("/src/components/MissionControlPane.tsx"),
    ]);

    for (const desktopPlatform of ["windows", "linux"]) {
      const html = renderToStaticMarkup(
        React.createElement(HotspotPane, {
          native: false,
          platform: desktopPlatform,
          models: sampleModels,
          selectedModel: sampleModels[0],
        }),
      );
      assert.match(html, /LAN Server Offline/);
      assert.match(html, /Start LAN Server/);
      assert.match(html, /Auto \(GPU \+ CPU\)/);
      assert.match(html, /GPU Offload/);
      assert.match(html, /Vulkan GPU/);
      assert.match(html, /Hybrid \(dGPU \+ iGPU\)/);
      assert.match(html, /CPU Only/);
      assert.match(html, /TurboKV 4-bit \(3\.88× smaller, Recommended\)/);
      assert.match(html, /BC5 TMU Hardware Texture \(CUDA \/ Vulkan GPU, ~4\.1-bit\)/);
      assert.match(html, /Fast Memory-Mapped Streaming \(Recommended\)/);
      assert.match(html, /Hard-Capped Expert RAM Cache \(SSD \+ LFU\)/);
      assert.match(html, /FlashKV SSD Prefix Cache/);
      assert.match(html, /OpenAI API \/ Coding Agent Quick-Connect/);
      assert.match(html, /Detected LAN IPs:/);
      assert.match(html, /Start LAN Server to stream live llama-server logs here\./);
      assert.match(html, /click <strong>Copy<\/strong>/);

      for (const forbidden of ANDROID_ONLY_STRINGS) {
        assert.ok(
          !html.includes(forbidden),
          `Desktop (${desktopPlatform}) LAN Server UI leaked Android string "${forbidden}"`,
        );
      }
    }

    const androidHtml = renderToStaticMarkup(
      React.createElement(HotspotPane, {
        native: false,
        platform: "android",
        models: sampleModels,
        selectedModel: sampleModels[0],
      }),
    );
    for (const required of [
      "AI Hotspot Offline",
      "Start AI Hotspot",
      "Tri-Silicon (All)",
      "Oryon / CPU",
      "Adreno / GPU",
      "Hexagon NPU",
      "Fast Anon-Dense + Batch MADV_WILLNEED (Recommended)",
      "Hard-Capped Expert RAM Cache (8T UFS 4.0 + LFU)",
      "TurboKV 3-bit TCQ (36 MiB @ 8K, Recommended)",
      "Q4_0 (Fast IQK NEON)",
      "FlashKV UFS 4.0 Prefix Cache (io_uring + HW CRC32C)",
      "Root Performance Boost",
      "Hermes Mobile Quick-Connect",
      "Open Hermes",
      "Detected LAN / Hotspot IPs:",
      "Start AI Hotspot to stream live llama-server logs here.",
    ]) {
      assert.ok(androidHtml.includes(required), `Android AI Hotspot UI missing "${required}"`);
    }

    const winMcHtml = renderToStaticMarkup(
      React.createElement(MissionControlPane, { native: false, platform: "windows" }),
    );
    assert.match(winMcHtml, /Direct NVMe \/ SSD L3/);
    assert.ok(!winMcHtml.includes("io_uring"), "Windows Mission Control leaked io_uring");

    const macMcHtml = renderToStaticMarkup(
      React.createElement(MissionControlPane, { native: false, platform: "macos" }),
    );
    assert.match(macMcHtml, /NVMe \/ SSD L3/);
    assert.ok(!macMcHtml.includes("io_uring"), "macOS Mission Control leaked io_uring");

    const linuxMcHtml = renderToStaticMarkup(
      React.createElement(MissionControlPane, { native: false, platform: "linux" }),
    );
    assert.match(linuxMcHtml, /io_uring O_DIRECT NVMe L3/);
  } finally {
    await vite.close();
  }
});
