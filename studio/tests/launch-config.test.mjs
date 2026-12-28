import assert from "node:assert/strict";
import test from "node:test";
import {
  buildEseLaunchArgs,
  buildLaunchProfileTxt,
  buildModelFlagsArgv,
  DEFAULT_MODEL_LAUNCH_CONFIG,
  extractConfiguredContext,
  LAUNCH_PRESETS,
  sanitizeModelLaunchConfig,
  tokenizeLaunchFlags,
} from "../src/launch-config.ts";

test("default launch config emits minimal clean ESE args with no trailing -- separator", () => {
  assert.deepEqual(buildModelFlagsArgv(DEFAULT_MODEL_LAUNCH_CONFIG), ["--slots", "1"]);
  assert.deepEqual(
    buildEseLaunchArgs("serve", "/models/qwen4.gguf", DEFAULT_MODEL_LAUNCH_CONFIG),
    ["serve", "/models/qwen4.gguf", "--slots", "1"],
  );
});

test("resident + CPU experts + SWA preset reproduces the 40+ tok/s flag structure cleanly", () => {
  const preset = LAUNCH_PRESETS.find((p) => p.id === "resident-exps-fast");
  assert.ok(preset);
  const cfg = sanitizeModelLaunchConfig(preset.patch);
  const argv = buildModelFlagsArgv(cfg);
  const sep = argv.indexOf("--");
  assert.ok(sep > 0, "native flags must follow -- separator");
  const esePart = argv.slice(0, sep);
  const nativePart = argv.slice(sep + 1);

  assert.ok(esePart.includes("--policy") && esePart.includes("resident"));
  assert.ok(esePart.includes("--gpu-layers") && esePart.includes("99"));
  assert.ok(esePart.includes("--kv") && esePart.includes("f16"));
  assert.ok(esePart.includes("--no-auto-flash-kv"));
  assert.ok(esePart.includes("--threads") && esePart.includes("8"));
  assert.ok(esePart.includes("-c") && esePart.includes("131072"));
  assert.ok(esePart.includes("--jinja"));

  assert.deepEqual(nativePart, [
    "--expert-vram-cache-mib", "9000",
    "--swa-compress",
    "-ot", "exps=CPU",
  ]);
});

test("Qwen4 PLE cartridges, auto-router, DoSA++ fast, LoRA, and SAM emit strictly after --", () => {
  const cfg = sanitizeModelLaunchConfig({
    context: 65536,
    slots: 2,
    kvType: "f16",
    dosaPpFast: true,
    esePleMode: "mmap",
    esePleCacheMib: 256,
    pleCartridges: "/carts/cuda.gguf:0.5\n/carts/antt.gguf:0.5",
    pleCartridgeRouter: "auto",
    loraPath: "/loras/alembic-v4.gguf",
    specMode: "sam",
    samWorkspaceDir: "/src/repo",
    swaCompress: true, // must be omitted when slots > 1!
  });
  const argv = buildModelFlagsArgv(cfg);
  const sep = argv.indexOf("--");
  assert.ok(sep > 0);
  const nativePart = argv.slice(sep + 1);
  assert.ok(!nativePart.includes("--swa-compress"), "--swa-compress requires slots == 1");
  assert.ok(nativePart.includes("--dosa-pp-fast"));
  assert.ok(nativePart.includes("--ese-ple-mode") && nativePart.includes("mmap"));
  assert.ok(nativePart.includes("--ese-ple-cache-mib") && nativePart.includes("256"));
  assert.equal(nativePart.filter((t) => t === "--ple-cartridge").length, 2);
  assert.ok(nativePart.includes("--ple-cartridge-router") && nativePart.includes("auto"));
  assert.ok(nativePart.includes("--lora") && nativePart.includes("/loras/alembic-v4.gguf"));
  assert.ok(nativePart.includes("--spec-type") && nativePart.includes("sam:n_max=6,n_min=2,workspace=/src/repo"));
});

test("tokenizeLaunchFlags handles comments, newlines, and quoted paths", () => {
  const txt = [
    "# Generated profile",
    "--policy resident -c 98304 --threads 8",
    '-- -ot exps=CPU --lora "/my models/alembic v4.gguf" # inline comment',
  ].join("\n");
  assert.deepEqual(tokenizeLaunchFlags(txt), [
    "--policy", "resident", "-c", "98304", "--threads", "8",
    "--", "-ot", "exps=CPU", "--lora", "/my models/alembic v4.gguf",
  ]);
});

test("custom raw flags override is honored verbatim and extracts -c accurately", () => {
  const txt = "# custom\n--policy resident --gpu-layers 99 -c 131072 -- -ot exps=CPU --swa-compress";
  const args = buildEseLaunchArgs("serve", "/models/q4.gguf", DEFAULT_MODEL_LAUNCH_CONFIG, true, txt);
  assert.deepEqual(args, [
    "serve",
    "/models/q4.gguf",
    "--policy", "resident",
    "--gpu-layers", "99",
    "-c", "131072",
    "--",
    "-ot", "exps=CPU",
    "--swa-compress",
  ]);
  assert.equal(extractConfiguredContext(DEFAULT_MODEL_LAUNCH_CONFIG, true, txt), 131072);
  const doc = buildLaunchProfileTxt("Qwen4", sanitizeModelLaunchConfig({ context: 131072, kvType: "f16" }));
  assert.match(doc, /-c 131072/);
  assert.match(doc, /--kv f16/);
});

test("v2.12 FlashKV MGF scorer and CacheSpec-MoE vram-draft emit native flags while preserving defaults", () => {
  assert.equal(DEFAULT_MODEL_LAUNCH_CONFIG.flashKvMgf, false);
  assert.equal(DEFAULT_MODEL_LAUNCH_CONFIG.specMode, "off");
  assert.deepEqual(buildModelFlagsArgv(DEFAULT_MODEL_LAUNCH_CONFIG), ["--slots", "1"]);

  const mgfCfg = sanitizeModelLaunchConfig({ flashKvMgf: true });
  assert.equal(mgfCfg.flashKvMgf, true);
  assert.deepEqual(buildModelFlagsArgv(mgfCfg), ["--slots", "1", "--", "--flash-kv-mgf"]);

  const vramDraftCfg = sanitizeModelLaunchConfig({ specMode: "vram-draft" });
  assert.equal(vramDraftCfg.specMode, "vram-draft");
  assert.deepEqual(buildModelFlagsArgv(vramDraftCfg), [
    "--slots", "1",
    "--",
    "--spec-type", "vram-draft:n_max=3,p_min=0.0",
  ]);

  const combined = sanitizeModelLaunchConfig({
    flashKvStreamMode: "all",
    flashKvTopKPages: 256,
    flashKvMgf: true,
    specMode: "vram-draft",
  });
  const argv = buildModelFlagsArgv(combined);
  const sep = argv.indexOf("--");
  assert.ok(sep > 0);
  const esePart = argv.slice(0, sep);
  const nativePart = argv.slice(sep + 1);
  assert.ok(esePart.includes("--flash-kv-stream"));
  assert.ok(esePart.includes("--flash-kv-top-k-pages") && esePart.includes("256"));
  assert.deepEqual(nativePart, [
    "--flash-kv-mgf",
    "--spec-type", "vram-draft:n_max=3,p_min=0.0",
  ]);
});

test("hardware TMU KV types (bc5_tmu and experimental bc6h) round-trip through ModelLaunchConfig", () => {
  const bc5Cfg = sanitizeModelLaunchConfig({ kvType: "bc5_tmu" });
  assert.equal(bc5Cfg.kvType, "bc5_tmu");
  assert.deepEqual(buildModelFlagsArgv(bc5Cfg), ["--slots", "1", "--kv", "bc5_tmu"]);

  const bc6hCfg = sanitizeModelLaunchConfig({ kvType: "bc6h" });
  assert.equal(bc6hCfg.kvType, "bc6h");
  assert.deepEqual(buildModelFlagsArgv(bc6hCfg), ["--slots", "1", "--kv", "bc6h"]);
});
