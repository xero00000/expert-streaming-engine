# Your first local AI conversation

**ESE Studio** is the desktop app. **ESE** (Expert Streaming Engine) is the native inference engine that loads and runs your model across your NVIDIA GPU(s), system RAM, and NVMe SSD.

You choose the model; Studio helps you find one that fits your hardware, launch it, and chat locally with full privacy.

## 1. Install the right package

Open the [latest release page](https://github.com/xero00000/expert-streaming-engine/releases/latest) and follow the [installation guide](install.md) for your operating system:

- **Linux (NVIDIA GPU):** download the `_cuda` AppImage, DEB, or RPM package. The CUDA runtime libraries are bundled; only a compatible NVIDIA driver is required.
- **Linux (CPU-only):** download the `_cpu` AppImage, DEB, or RPM package.
- **Windows x64:** download the Setup EXE (recommended) or MSI installer. Both include the CUDA and CPU runtimes, falling back to CPU when NVIDIA hardware is unavailable. *(Physical Windows GPU inference remains unqualified for the current release.)*

Download `SHA256SUMS` from the same release and verify your package before running it. Model files (GGUFs) are downloaded separately.

## 2. Find a model your PC can run

Open **ESE Studio**. The optional **Help improve ESE** benchmark-sharing switch starts off; you can leave it off and continue.

- **Already have GGUF files?** In **Models**, click **Add model folder** and point Studio at your directory.
- **Need a model?** Open **Model hub** to search Hugging Face for GGUF models and choose a download folder.

A **GGUF** is a single-file (or split-shard) model format, usually offered in several **quantizations** (`Q4_K_M`, `IQ4_XS`, `IQ3_XXS`, `Q8_0`, etc.) that trade file size for fidelity. Studio reads your hardware via `ese doctor` and labels each quant as **Resident** (fits in VRAM), **Hybrid / Cache** (streams routed MoE experts from RAM into a GPU VRAM cache), or **Streamed** (streams from SSD/RAM).

> **Tip:** With **GPU-Resident MoE Expert Streaming** and **FlashKV**, a single 8–10 GB NVIDIA GPU paired with 32–48 GB system RAM can comfortably run 26B–35B sparse MoE models (such as Gemma-4-26B-A4B or Qwen3/Qwen4-35B-A3B) even at long context lengths (64K–1M tokens).

Keep every shard of a split model (`-00001-of-00002.gguf`, etc.) in the same folder.

[Check what your PC can run →](WHAT_CAN_MY_PC_RUN.md)

## 3. Launch it and say hello

In **Models**, select your model and review **Inspect plan**. The plan shows the exact memory layout ESE will use (GPU VRAM, RAM cache, KV cache, and context size) before launching anything.

Start with a moderate context size (for example `8192` or `32768`), then scale up to `65536`–`131072+` (with FlashKV streaming enabled for long contexts) once you confirm normal replies work well.

Click **Start model** and wait for the server to become ready. Open **Chat** and send a test prompt, for example:

> Explain how a rainbow forms in three simple sentences.

The answer is generated completely locally on your computer. You can stop a reply, regenerate it, or clear the conversation; chat history stays on your device.

## 4. Tune for your hardware

Once your first conversation works, try **Config sweeper**:

- **Quick / Standard / Exhaustive sweeps** launch the real `llama-server`, verify stability and throughput, and let you promote the winning settings into a saved profile with one click.
- A **preview** shows planned trials; a **verified result** records actual measured tokens/sec on your machine.

For CLI flags (`--expert-vram-cache-mib`, `--flash-kv-stream`, `--flash-kv-sparse`, `--flash-kv-dir`, `--swa-compress`, `--spec-type`), see [Profiles and tuning](ESE_PROFILES.md) and the [Engineering guide](ENGINEERING_GUIDE.md). For desktop app details, read the [Studio guide](../studio/README.md).

## Troubleshooting

| What you see | What to try |
| --- | --- |
| No models in the library | Add the folder containing your `.gguf` files and verify all split shards are present and completely downloaded |
| Not enough memory / OOM | Close other GPU-heavy apps, lower context size, enable FlashKV streaming (`--flash-kv-stream --flash-kv-sparse`), or choose a smaller quant |
| Slow long-context replies | Enable FlashKV sparse streaming (`--flash-kv-stream --flash-kv-sparse`) and `--swa-compress` on sliding-window models like Gemma-4; avoid `-nkvo` host KV fallback |
| Slow MoE replies | Ensure GPU-resident expert caching is active (`-cmoe --expert-vram-cache-mib N` on CUDA) rather than pure CPU-only MoE |
| Missing release package | Verify you are viewing the matching version on the [releases page](https://github.com/xero00000/expert-streaming-engine/releases) |

Model searches/downloads contact Hugging Face and update checks contact GitHub. Chat connects only to your local ESE server. Benchmark sharing is optional and off by default.
