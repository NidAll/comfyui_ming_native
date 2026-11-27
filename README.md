# ComfyUI Ming-Image Native Speed Pack (0.1 & 0.2 Design)

High-performance, native-style ComfyUI custom nodes for **Ming-Image 0.1 & 0.2 Design** (`inclusionAI/Ming-Image-0.2-Design` / `Comfy-Org/Ming-Image`). Built strictly as a standalone custom node pack — **zero ComfyUI core edits**, clean coexistence with upstream `comfy.supported_models.MingImage`, and beyond-upstream optimizations for both the **Ling Mini 2.0 MoE text encoder** and **Ming NextDiT**.

---

## Sample Outputs

All three posters below were generated with official `ming_image_0.2_design_int8_convrot.safetensors`, official `ming_image_0.2_ling_mini_2.0_w4a8.safetensors`, and `Optimize Ming-Image DiT` (`sol_balanced`, `sol_tau=0.50`, `skip_layers=0,1,16,17,18,28,29`, `12 steps`, `CFG 1.0`, `euler / simple`) using the official Ming-Image structured JSON prompt format:

| Swiss Product Editorial (`1:1`, `1024×1024`) | Chiaroscuro Exhibition (`3:4`, `864×1152`) | Hand-Painted Dry-Brush & Gouache (`3:4`, `864×1152`) |
| :---: | :---: | :---: |
| ![Chrono Lab 1:1 Poster](assets/samples/chrono_lab_1x1.jpg) | ![Nocturne 3:4 Poster](assets/samples/nocturne_3x4.jpg) | ![Wild Ink 3:4 Poster](assets/samples/wild_ink_3x4.jpg) |

---

## Key Technical Findings (`0.1` vs `0.2`)

Header-only layout and SHA-256 comparison between `inclusionAI/Ming-Image-0.1-Design`, `inclusionAI/Ming-Image-0.2-Design`, and `Comfy-Org/Ming-Image`:

- **DiT (`transformer/`):** `0.2` has **0 missing keys, 0 extra keys, and 0 shape mismatches** vs `0.1`. Both `Comfy-Org` `int8_convrot` checkpoints follow the exact **882-tensor** native ComfyUI NextDiT contract (202 `int8_tensorwise` ConvRot `groupsize=256` linears, 249 BF16 weights/biases, and 27 per-layer `comfy_attention.config` entries running `comfy_kitchen_int8` while skipping middle layers `16, 17, 18`).
- **Text Encoder (`mllm/` + `connector/` + `mlp/`):**
  - `mllm/` (Ling Mini 2.0 MoE + Qwen2-VL vision tower) and `vae/` are **100% byte-identical** between `0.1` and `0.2`.
  - `connector/` (28-layer Qwen2) and `mlp/` (`query_tokens`, `proj_in`, `proj_out`, `proj_directvlm`) were updated in `0.2` with **identical shapes and keys**.
  - Both official `0.1` and `0.2` W4A8 text encoders share the exact **1,783-tensor** layout: 38 `asym_w4a8_int8` MoE expert banks (`group_size=16`, `convrot_groupsize=256`, `float8_e4m3fn` group scales, 16-entry `float32` codebook) + 297 `int8_tensorwise` ConvRot linears + 663 BF16 weights/biases + 38 F32 `expert_bias` + `tokenizer_json`.

---

## Beyond-Upstream Speed Optimizations

### 1. Text Encoder (`Load Ming-Image Text Encoder` / `MingNativeTextEncoderLoader`)

Upstream ComfyUI's Ming text encoder initializes `mixed_precision_ops(..., full_precision_mm=True)`, which dequantizes quantized linear weights and full 256-expert MoE banks to BF16/FP32 on every forward pass and does not enable VBAR layer prefetching. This node goes further:

- **Native CUDA W4A8 / INT8 Tensor Core GEMMs (`compute_mode="fast_quantized"`):**
  - Runs `comfy_kitchen`'s native `w4a8_int8_linear` and `int8_linear` directly on packed weights without materializing full BF16/FP32 expert banks (**~3.5× faster** W4A8 MoE layers, **~2.7× faster** 28-layer INT8 ConvRot `connector`, and **~6× lower** peak MoE working memory, with cosine similarity `> 0.9998`).
  - **In-place MMA-packed W4A8 MoE (`comfy_gemv_optimized`) & hoisted routing scaling:** Packs resident VBAR W4A8 expert banks in-place into 16-row slabs with a cached `decode_lut` for fast small-M `w4a8_packed_linear` dispatch, and hoists FP32 routing weight scaling out of the per-expert loop.
  - **Fused Connector & dense MLP blocks (`MingConnectorBlock`):** Fuses `post_attention_layernorm` -> `CombinedLinear(gate, up)` -> `SwiGLU` -> `down_proj` and folds `+ residual` into the native INT8 GEMM epilogue across all 28 connector layers, Thinker layer 0, `BailingAttention.dense`, and `shared_experts`.
  - **Pre-extracted expert bank views:** Eliminates per-expert `dataclasses.fields()` reflection and `QuantizedTensor` wrapper overhead inside the MoE routing loop.
  - **Selective active-expert transfer:** When an expert bank resides in plain host memory (non-VBAR) and `<75%` of experts are routed, transfers only the active expert slices.
  - Keep `compute_mode="full_precision_mm"` selectable anytime for exact upstream dequantized parity.
- **VBAR Async Layer Prefetch (`vbar_prefetch=True`):** Wires `comfy.model_prefetch` lookahead across all 20 `thinker` layers and all 28 `connector` layers to overlap weight transfers with compute.
- **Zero-Sync Split Routing & Fused Attention Norm:** Routes only text tokens through `gate` and only image/query tokens through `image_gate` using a CPU-planned routing schedule (zero GPU→CPU sync), fuses `input_layernorm` into `BailingAttention.query_key_value` via `comfy.ops.linear_input_act`, and decodes `tokenizer_json` via `.numpy().tobytes()` (eliminating a large Python integer-list allocation).
- **Accurate Working Memory Estimation:** Reports packed quantized MoE working memory in `memory_estimation_function` instead of assuming full FP32 dequantized banks.

### 2. DiT Speed Patch (`Optimize Ming-Image DiT` / `MingNativeSpeedPatch`)

Place between **Load Diffusion Model (`UNETLoader`)** and **KSampler** (works non-destructively via a cloned `ModelPatcher` on both upstream `comfy.model_base.MingImage` and the fallback `MingNextDiT`):

- **`vbar_prefetch=True`:** Wires one continuous `comfy.model_prefetch` async VBAR lookahead queue across `noise_refiner`, all 30 DiT blocks, and `final_layer` (eliminating the cold transfer boundary before `layers[0]`).
- **`cache_static_cond=True`:** Exact lossless cross-step caching of `cap_embedder`, both 3840-dim `context_refiner` blocks, RoPE embeddings, and Edit `ref_frames` projections — skips 2 full transformer blocks on steps `2..N` with zero-sync object/version fast-hits and automatic invalidation on prompt, reference, or resolution changes (`cos = 0.999999`).
- **`fuse_rms_mod_qkv=True` & in-place RoPE:** Folds `(1 + scale_msa)` into `attention_norm1.weight` for INT8 ConvRot `qkv` and `(1 + scale_mlp)` into `ffn_norm1.weight` for INT8 ConvRot `w1`/`w3` (LoRA- and VBAR-safe), uses in-place `rms_rope_` / `rms_rope1_` on inference passes, and keeps `comfy_kitchen_int8` enabled on `layers[29]` target-only tail pruning.
- **`attention_mode` + `sol_tau` + `skip_layers`:** Runtime per-layer attention dispatcher (see table below).
- **`fbcache_threshold` (default `0.0` / off):** Opt-in Ming First-Block Residual Cache. Protects the first 2 and last 2 denoising steps (`sigma <= 0.18`) and caps consecutive skips to 1, allowing redundant middle steps (`layers[1..29]`) to reuse cached residuals (`0.09–0.14` for extra speed).

#### Attention Modes Explained

| Mode | Behavior | Best For |
| --- | --- | --- |
| `checkpoint` *(default)* | Preserves the checkpoint's baked `comfy_attention.config` (`ck_int8` on 27 layers, SDPA on `16,17,18`). | Maximum fidelity, exact upstream parity, or 1 MP T2I where dense `ck_int8` is already fastest. |
| `auto` | Dynamically picks dense `checkpoint` (`ck_int8`) below `5632` tokens (`3584` on non-INT8 checkpoints), switches non-`skip_layers` to `sol_attn` (`tau=sol_tau`, bumping to `>= 0.75` at `>= 10240` tokens) and `noise_refiner` to dense `ck_int8` on longer sequences, and reverts to dense `checkpoint` on final detail steps (`sigma <= 0.25`). | **Set-and-forget single setting** across 1 MP T2I, 2 MP T2I, and multi-reference Edit workflows. |
| `sol_balanced` | Runs `comfy_kitchen.sol_attn` (`sol_tau`, default `0.50`) on safe middle layers while protecting `skip_layers` (default `0,1,16,17,18,28,29`) on checkpoint attention (`ck_int8`/SDPA). | **Recommended sweet spot at `1024×1024+` and Edit workflows** — **2.3×–3.0× faster** attention than `ck_int8` while keeping layout and typography crisp. |
| `sol_fast` | Runs `sol_attn` (`tau = max(sol_tau, 1.0)`) on all 27 non-sensitive layers (skipping only `16,17,18`). | Fast high-resolution or multi-reference drafting. |
| `sol_all` | Forces `sol_attn` across all 30 layers. | Maximum attention throughput previews. |
| `ck_int8_all` | Forces `comfy_kitchen_int8` on all layers outside `skip_layers` (SDPA on `skip_layers`). | Accelerating unquantized BF16 checkpoints that lack baked `comfy_attention.config`. |
| `sdpa` | Forces full-precision PyTorch SDPA on all 30 layers. | Exact reference A/B comparisons. |

---

## Checkpoints & Setup

Download the official checkpoints from [Comfy-Org/Ming-Image](https://huggingface.co/Comfy-Org/Ming-Image) and place them in ComfyUI's model folders:

| ComfyUI Directory | Recommended `0.2` Checkpoint | `0.1` Checkpoint |
| --- | --- | --- |
| `models/diffusion_models/` | `ming_image_0.2_design_int8_convrot.safetensors` | `ming_image_0.1_design_int8_convrot.safetensors` |
| `models/text_encoders/` | `ming_image_0.2_ling_mini_2.0_w4a8.safetensors` | `ming_image_0.1_ling_mini_2.0_w4a8.safetensors` |
| `models/vae/` | `ming_image_vae_bf16.safetensors` | `ming_image_vae_bf16.safetensors` |

### Bundled Workflows
- [workflows/ming_0_2_design_fast.json](workflows/ming_0_2_design_fast.json) — `0.2` Design workflow wired with `Optimize Ming-Image DiT` and the optimized `Load Ming-Image Text Encoder` (`1024×1024`, `12 steps`, `CFG 1.0`, `euler / simple`).
- [workflows/ming_0_2_design_edit_fast.json](workflows/ming_0_2_design_edit_fast.json) — `0.2` Design Edit workflow with `Optimize Ming-Image DiT` (`sol_balanced`), auto aspect-ratio scaling (`1.0 MP`, step `16`), and **Text Encode Ming-Image Edit**.
- [workflows/ming_design_w4a8_int8.json](workflows/ming_design_w4a8_int8.json) — Classic `0.1` Design generation workflow.
- [workflows/ming_design_edit_w4a8_int8.json](workflows/ming_design_edit_w4a8_int8.json) — Classic `0.1` Design Edit workflow using **Text Encode Ming-Image Edit**.

---

## Standalone BF16 → W4A8 Text Encoder Quantizer & Kaggle 2× T4 Notebook

Official `ming_image_0.2_ling_mini_2.0_w4a8.safetensors` is available on [Comfy-Org/Ming-Image](https://huggingface.co/Comfy-Org/Ming-Image). If you want to quantize a custom fine-tune or future Ming-Image release directly from BF16 weights into the exact **1,783-tensor** ComfyUI W4A8 layout (verified 1-to-1 byte-identical in schema, keys, dtypes, and `comfy_quant` metadata against the official Comfy-Org release), this repo also provides:

- **CLI script:** [scripts/quantize_ming_te_w4a8.py](scripts/quantize_ming_te_w4a8.py)
  - Sliding-window 2-shard streaming + automatic Xet cache cleanup (low peak disk)
  - Multi-GPU parallel layer quantization (`cuda:0`, `cuda:1`, ...)
  - Automatic `SM < 8.0` eager CUDA `float32` fallback (runs cleanly on Kaggle 2× T4 GPUs)
  - Chunk-by-chunk streaming safetensors assembly with immediate per-chunk deletion (`<32 MiB` assembly RAM)
  - Built-in 1,783-tensor schema verifier & optional HuggingFace Hub upload
- **Standalone Kaggle Notebook:** [notebooks/kaggle_quantize_ming_0_2_te_w4a8.ipynb](notebooks/kaggle_quantize_ming_0_2_te_w4a8.ipynb) — upload to Kaggle with **Accelerator: GPU T4 x2**, add your `HF_TOKEN` Kaggle Secret, set `HF_REPO_ID` in Cell 2, and run all cells.

---

## Running Tests

The unit tests run completely offline using synthetic tensors (no model downloads required):

```bash
PYTHONPATH=/path/to/ComfyUI /path/to/ComfyUI/venv/bin/python -m unittest discover -s tests -v
```

## License

Architecture adaptations derived from ComfyUI PR #16482 and distributed under [GPL-3.0-or-later](LICENSE), consistent with ComfyUI.
