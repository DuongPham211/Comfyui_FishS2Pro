# Fish S2 Pro for ComfyUI

Custom ComfyUI nodes for [Fish Audio S2 Pro](https://huggingface.co/fishaudio/s2-pro)
(4B dual-AR TTS + DAC codec), with native ComfyUI model management and optional
W8A8 / W4A8 quantization.

## Nodes

| Node | Purpose |
| --- | --- |
| **Fish S2 Pro TTS** | Long-form text to speech, inline control tags, optional reference clip |
| **Fish S2 Pro Voice Clone TTS** | Clone a voice from a reference clip + transcript |
| **Fish S2 Pro Multi-Speaker TTS** | Dialogue between up to four cloned voices |
| **Fish S2 Pro Quantize Model** | Quantize a checkpoint to W8A8 or W4A8 and save the packed weights |

Inline tags are free-form, for example `[whisper]`, `[laughing]`, `[sigh]`,
`[excited tone]`. Speaker turns use the model's tags:

```text
<|speaker:0|>Hello there.
<|speaker:1|>Hi! How are you?
```

The multi-speaker node also accepts the friendlier `[Speaker_1]:` form and
converts it to `<|speaker:0|>`.

## Installation

1. Put this folder in `ComfyUI/custom_nodes/Comfyui_FishS2Pro`.
2. Run `python install.py` with ComfyUI's Python. It installs only missing
   packages and never touches torch or transformers.
3. Download the model into `ComfyUI/models/fish_s2pro/s2-pro`:

   ```bash
   hf download fishaudio/s2-pro --local-dir ComfyUI/models/fish_s2pro/s2-pro
   ```

   The folder should contain `config.json`, the tokenizer files, the
   safetensors shards (or `model.safetensors.index.json`) and `codec.pth`.
   Selecting the `s2-pro (auto download)` entry in a node downloads it
   automatically instead.

4. Restart ComfyUI.

## Model management

Models are discovered through ComfyUI's native `folder_paths` registration
under `ComfyUI/models/fish_s2pro/`. Each subfolder is one model and appears in
the `model` dropdown. No files are copied outside that folder.

## Quantization

The TTS nodes expose a `quantization` option:

- `none` - original BF16 weights.
- `w8a8` - INT8 weights, per-row scales, dynamic INT8 activations.
- `w4a8` - grouped INT4 weights (group size configurable, default 16),
  per-group + per-channel scales, decoded to an INT8 grid with INT8
  activations.

If `<model>/quant/<scheme>.safetensors` and `.json` exist they are loaded
directly. Otherwise the quantization is computed on the fly when the model
loads. Use **Fish S2 Pro Quantize Model** (or the CLI below) to persist it:

```bash
python tools/quantize_s2pro.py \
  --model-dir ComfyUI/models/fish_s2pro/s2-pro \
  --scheme w4a8 --group-size 16
```

This writes `s2-pro/quant/w4a8.safetensors` + `w4a8.json`. The next TTS run with
`quantization = w4a8` loads the packed weights instead of re-quantizing.

Quantization mainly reduces weight memory. Large batches (prefill) use
`torch._int_mm`; single-token decode falls back to a dequantized linear, which
is correct but not faster than BF16.

## Low VRAM (8 GB GPUs)

The loader keeps the checkpoint on CPU and quantizes one layer at a time on the
GPU, so the full BF16 model is never resident on the device. The loaded model is
registered with ComfyUI's memory manager: when another model needs VRAM, S2 Pro
is moved to system RAM and brought back on the next run.

The KV cache is sized per run from the tokens that will actually be generated
and from the VRAM that is free at that moment, instead of always reserving
`max_seq_len`. If generation would not fit, the token budget is capped (and a
warning is logged) rather than allocating the whole context.

`kv_cache = int8` (the default) stores K/V as INT8 with per-group scales and
dequantizes them before attention, which halves KV VRAM. `bf16` keeps full
precision. INT8 KV is a lossy compression: for the same seed the generated
tokens can diverge from the BF16 run, so use `bf16` when you need bit-stable
output.

Prefill (multi-token) matmuls use ComfyUI's `comfy_kitchen` INT8 kernel when it
is available. Single-token decode uses the same INT8 kernel by default
(`int8_decode = true`, ~2x faster in our tests); disable it to keep the accurate
BF16 decode path.

Recommended settings for an 8 GB card:

- `quantization = w8a8` (or `w4a8` for less VRAM)
- `max_seq_len = 4096` or `8192` (it caps the attention mask and the hard limit)
- `kv_cache = int8` for long generations, `bf16` for maximum fidelity
- `keep_model_loaded = false` if other models run in the same workflow

## Notes

- Voice cloning needs **both** the reference audio and its transcript. Connect
  any ASR node's text output to `ref_text`.
- The checkpoint is memory-mapped and the model is built on the `meta` device
  before weights are assigned, so loading does not copy or randomly initialize
  the full model.
- The codec runs at 44.1 kHz.
- `keep_model_loaded = true` keeps the model cached; ComfyUI can still move it to
  system RAM when another model needs VRAM. Set it to false to offload right
  after every run.

## License

Built with Fish Audio.

The node code is MIT licensed. The vendored Fish Speech runtime and the S2 Pro
weights are covered by the Fish Audio Community License and the Fish Audio
Research License. See `NOTICE` and `_vendor/fish_speech/LICENSE`.
