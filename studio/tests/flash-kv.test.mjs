import assert from "node:assert/strict";
import test from "node:test";
import {
  buildFlashKvArgs,
  DEFAULT_FLASH_KV_SETTINGS,
  parseFlashKvSettings,
  sanitizeFlashKvSettings,
  summarizeFlashKv,
} from "../src/flash-kv.ts";

test("default FlashKV settings emit no extra CLI flags so ese auto-plans overflow", () => {
  assert.deepEqual(buildFlashKvArgs(DEFAULT_FLASH_KV_SETTINGS), []);
  assert.equal(summarizeFlashKv(DEFAULT_FLASH_KV_SETTINGS), "FlashKV: Auto overflow");
});

test("stream modes map cleanly to ese launcher flags", () => {
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, streamMode: "all" }),
    ["--flash-kv-stream"],
  );
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, streamMode: "budget", vramBudgetMib: 768 }),
    ["--flash-kv-vram", "768MiB"],
  );
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, streamMode: "off" }),
    ["--no-auto-flash-kv"],
  );
});

test("prefix cache options are emitted only when prefixDir is configured", () => {
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, prefixDir: "   ", ramMib: 4096, diskMib: 32768 }),
    [],
  );
  assert.deepEqual(
    buildFlashKvArgs({
      ...DEFAULT_FLASH_KV_SETTINGS,
      streamMode: "budget",
      vramBudgetMib: 1536,
      prefixDir: " /var/cache/ese-flash-kv ",
      ramMib: 0,
      diskMib: 32768,
    }),
    [
      "--flash-kv-vram", "1536MiB",
      "--flash-kv-dir", "/var/cache/ese-flash-kv",
      "--flash-kv-ram", "0MiB",
      "--flash-kv-disk", "32768MiB",
    ],
  );
  assert.deepEqual(
    buildFlashKvArgs({
      ...DEFAULT_FLASH_KV_SETTINGS,
      prefixDir: "/tmp/kv-pool",
      ramMib: null,
      diskMib: null,
    }),
    ["--flash-kv-dir", "/tmp/kv-pool"],
  );
});

test("parseFlashKvSettings recovers gracefully from corrupt or partial JSON", () => {
  assert.deepEqual(parseFlashKvSettings(null), DEFAULT_FLASH_KV_SETTINGS);
  assert.deepEqual(parseFlashKvSettings("{bad json"), DEFAULT_FLASH_KV_SETTINGS);
  assert.deepEqual(
    parseFlashKvSettings(JSON.stringify({
      streamMode: "invalid-mode",
      vramBudgetMib: -50,
      prefixDir: "  /nvme/kv  ",
      ramMib: -10,
      diskMib: 0,
    })),
    {
      streamMode: "auto",
      vramBudgetMib: 1024,
      hostBudgetMib: null,
      sparseTopKPages: null,
      kvType: "auto",
      specMode: "off",
      samWorkspaceDir: "",
      autoVram: false,
      expertVramCacheMode: "auto",
      expertVramCacheMib: 4096,
      expertL2RamMib: null,
      radixPrefixSharing: true,
      chunkedPrefillTokens: null,
      jinjaMode: "auto",
      prefixDir: "/nvme/kv",
      ramMib: null,
      diskMib: null,
    },
  );
});

test("Phase 5A host RAM spill cap and Phase 5B sparse Top-K emit expected launcher flags", () => {
  assert.deepEqual(
    buildFlashKvArgs({
      ...DEFAULT_FLASH_KV_SETTINGS,
      streamMode: "all",
      sparseTopKPages: 128,
      hostBudgetMib: 2048,
      prefixDir: "/nvme/pool",
      ramMib: 1024,
      diskMib: 8192,
    }),
    [
      "--flash-kv-stream",
      "--flash-kv-top-k-pages", "128",
      "--flash-kv-dir", "/nvme/pool",
      "--flash-kv-host", "2048MiB",
      "--flash-kv-ram", "1024MiB",
      "--flash-kv-disk", "8192MiB",
    ],
  );
  // Streaming off suppresses both sparse and live host spill flags.
  assert.deepEqual(
    buildFlashKvArgs({
      ...DEFAULT_FLASH_KV_SETTINGS,
      streamMode: "off",
      sparseTopKPages: 128,
      hostBudgetMib: 2048,
      prefixDir: "/nvme/pool",
      ramMib: null,
      diskMib: null,
    }),
    ["--no-auto-flash-kv", "--flash-kv-dir", "/nvme/pool"],
  );
  assert.equal(
    summarizeFlashKv({
      ...DEFAULT_FLASH_KV_SETTINGS,
      streamMode: "all",
      sparseTopKPages: 128,
      hostBudgetMib: 2048,
      prefixDir: "/nvme/pool",
      ramMib: 1024,
      diskMib: 8192,
    }),
    "FlashKV: Stream all layers · Sparse Top-128 · NVMe spill (2048 MiB RAM) · Prefix cache (1024 MiB RAM / 8192 MiB NVMe)",
  );
});

test("summarizeFlashKv reflects stream mode and active prefix cache tiers", () => {
  assert.equal(
    summarizeFlashKv(sanitizeFlashKvSettings({
      streamMode: "budget",
      vramBudgetMib: 512,
      prefixDir: "/nvme/kv",
      ramMib: 2048,
      diskMib: 16384,
    })),
    "FlashKV: 512 MiB KV budget · Prefix cache (2048 MiB RAM / 16384 MiB NVMe)",
  );
  assert.equal(
    summarizeFlashKv(sanitizeFlashKvSettings({
      streamMode: "off",
      prefixDir: "",
    })),
    "FlashKV: Streaming off",
  );
});

test("GPU-resident MoE expert VRAM cache override emits expected launcher flags", () => {
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, expertVramCacheMode: "custom", expertVramCacheMib: 5120 }),
    ["--expert-vram-cache", "5120MiB"],
  );
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, expertVramCacheMode: "off" }),
    ["--expert-vram-cache", "0"],
  );
  assert.equal(
    summarizeFlashKv({ ...DEFAULT_FLASH_KV_SETTINGS, expertVramCacheMode: "custom", expertVramCacheMib: 5120 }),
    "FlashKV: Auto overflow · Expert VRAM 5120 MiB",
  );
  assert.equal(
    summarizeFlashKv({ ...DEFAULT_FLASH_KV_SETTINGS, expertVramCacheMode: "off" }),
    "FlashKV: Auto overflow · Expert VRAM off",
  );
});

test("TurboKV precision and SAM self-speculative modes emit expected launcher flags", () => {
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, kvType: "turbo4_0", specMode: "sam" }),
    ["--kv", "turbo4_0", "--spec-type", "sam:n_max=6,n_min=2"],
  );
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, kvType: "turbo3_tcq", streamMode: "all", sparseTopKPages: 128 }),
    ["--kv", "turbo3_tcq", "--flash-kv-stream", "--flash-kv-top-k-pages", "128"],
  );
  assert.equal(
    summarizeFlashKv({ ...DEFAULT_FLASH_KV_SETTINGS, kvType: "turbo4_0", specMode: "sam" }),
    "FlashKV: Auto overflow · KV turbo4_0 · SAM Spec",
  );
  assert.deepEqual(
    parseFlashKvSettings(JSON.stringify({ kvType: "turbo3_tcq", specMode: "sam" })),
    { ...DEFAULT_FLASH_KV_SETTINGS, kvType: "turbo3_tcq", specMode: "sam" },
  );
  assert.deepEqual(
    parseFlashKvSettings(JSON.stringify({ kvType: "turbo4_qjl", specMode: "invalid" })),
    DEFAULT_FLASH_KV_SETTINGS,
  );
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, kvType: "bc5_tmu" }),
    ["--kv", "bc5_tmu"],
  );
  assert.equal(
    summarizeFlashKv({ ...DEFAULT_FLASH_KV_SETTINGS, kvType: "bc5_tmu" }),
    "FlashKV: Auto overflow · KV bc5_tmu",
  );
  assert.deepEqual(
    parseFlashKvSettings(JSON.stringify({ kvType: "bc5_tmu" })),
    { ...DEFAULT_FLASH_KV_SETTINGS, kvType: "bc5_tmu" },
  );
  assert.deepEqual(
    parseFlashKvSettings(JSON.stringify({ kvType: "bc6h" })),
    { ...DEFAULT_FLASH_KV_SETTINGS, kvType: "bc6h" },
  );
});

test("v2.0.0 auto-vram, 3-tier L2 RAM cap, workspace SAM, Radix CoW, and chunked prefill flags", () => {
  assert.deepEqual(
    buildFlashKvArgs({
      ...DEFAULT_FLASH_KV_SETTINGS,
      autoVram: true,
      expertL2RamMib: 6144,
      specMode: "sam",
      samWorkspaceDir: "/src/repo",
      radixPrefixSharing: false,
      chunkedPrefillTokens: 256,
    }),
    [
      "--spec-type", "sam:n_max=6,n_min=2,workspace=/src/repo",
      "--auto-vram",
      "--expert-l2-ram-mib", "6144",
      "--no-radix-prefix-sharing",
      "--chunked-prefill-tokens", "256",
    ],
  );
  assert.equal(
    summarizeFlashKv({
      ...DEFAULT_FLASH_KV_SETTINGS,
      autoVram: true,
      expertL2RamMib: 6144,
      specMode: "sam",
      samWorkspaceDir: "/src/repo",
    }),
    "FlashKV: Auto overflow · Workspace SAM · Auto-VRAM VMM · L2 RAM 6144 MiB",
  );
});

test("Jinja chat template mode maps cleanly to --jinja / --no-jinja launcher flags", () => {
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, jinjaMode: "auto" }),
    [],
  );
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, jinjaMode: "on" }),
    ["--jinja"],
  );
  assert.deepEqual(
    buildFlashKvArgs({ ...DEFAULT_FLASH_KV_SETTINGS, jinjaMode: "off" }),
    ["--no-jinja"],
  );
  assert.equal(
    summarizeFlashKv({ ...DEFAULT_FLASH_KV_SETTINGS, jinjaMode: "on" }),
    "FlashKV: Auto overflow · Jinja on",
  );
  assert.equal(
    summarizeFlashKv({ ...DEFAULT_FLASH_KV_SETTINGS, jinjaMode: "off" }),
    "FlashKV: Auto overflow · Jinja off",
  );
  assert.deepEqual(
    parseFlashKvSettings(JSON.stringify({ jinjaMode: "on" })),
    { ...DEFAULT_FLASH_KV_SETTINGS, jinjaMode: "on" },
  );
  assert.deepEqual(
    parseFlashKvSettings(JSON.stringify({ jinjaMode: "bogus" })),
    DEFAULT_FLASH_KV_SETTINGS,
  );
});
