"""ComfyUI nodes for Ming-Image checkpoints, editing, and beyond-upstream speed patches."""

import comfy.sd
import comfy.supported_models_base
import comfy.utils
import folder_paths
import node_helpers
from comfy_api.latest import io

from .ming_text import MingImageTokenizer, te
from .speed_patch import patch_ming_dit


def load_ming_text_encoder(
    path,
    expert_mode="auto",
    compute_mode="fast_quantized",
    vbar_prefetch=True,
    disable_dynamic=False,
):
    state_dict, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    state_dict, _ = comfy.utils.convert_old_quants(state_dict, model_prefix="", metadata=metadata)
    signature = "thinker.layers.1.mlp.image_gate.proj.weight"
    if signature not in state_dict or "thinker.norm.weight" not in state_dict:
        raise ValueError("This is not a Ming-Image Ling Mini text encoder checkpoint")
    tokenizer_json = state_dict.pop("tokenizer_json", None)
    if tokenizer_json is None:
        raise ValueError("The Ming-Image checkpoint must contain tokenizer_json")
    quantization = comfy.utils.detect_layer_quantization(state_dict, "")
    target = comfy.supported_models_base.ClipTarget(
        MingImageTokenizer,
        te(
            dtype_llama=state_dict["thinker.norm.weight"].dtype,
            llama_quantization_metadata=quantization,
            expert_mode=expert_mode,
            compute_mode=compute_mode,
            vbar_prefetch=vbar_prefetch,
        ),
    )
    clip = comfy.sd.CLIP(
        target,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        parameters=comfy.utils.calculate_parameters(state_dict),
        tokenizer_data={"tokenizer_json": tokenizer_json},
        state_dict=[state_dict],
        disable_dynamic=disable_dynamic,
    )
    clip.patcher.cached_patcher_init = (
        reload_ming_text_patcher,
        (path, expert_mode, compute_mode, vbar_prefetch),
    )
    return clip


def reload_ming_text_patcher(
    path,
    expert_mode="auto",
    compute_mode="fast_quantized",
    vbar_prefetch=True,
    disable_dynamic=False,
):
    return load_ming_text_encoder(
        path,
        expert_mode=expert_mode,
        compute_mode=compute_mode,
        vbar_prefetch=vbar_prefetch,
        disable_dynamic=disable_dynamic,
    ).patcher


class MingNativeTextEncoderLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MingNativeTextEncoderLoader",
            display_name="Load Ming-Image Text Encoder",
            category="model/loaders/ming image",
            inputs=[
                io.Combo.Input("text_encoder", options=folder_paths.get_filename_list("text_encoders")),
                io.Combo.Input("expert_mode", options=["auto", "quantized", "low_memory", "full_bank"], default="auto"),
                io.Combo.Input("compute_mode", options=["fast_quantized", "full_precision_mm"], default="fast_quantized"),
                io.Boolean.Input("vbar_prefetch", default=True),
            ],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(cls, text_encoder, expert_mode="auto", compute_mode="fast_quantized", vbar_prefetch=True):
        path = folder_paths.get_full_path_or_raise("text_encoders", text_encoder)
        return io.NodeOutput(
            load_ming_text_encoder(
                path,
                expert_mode=expert_mode,
                compute_mode=compute_mode,
                vbar_prefetch=vbar_prefetch,
            )
        )


class MingNativeSpeedPatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MingNativeSpeedPatch",
            display_name="Optimize Ming-Image DiT",
            category="model/patches/ming image",
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input("vbar_prefetch", default=True),
                io.Boolean.Input("cache_static_cond", default=True),
                io.Boolean.Input("fuse_rms_mod_qkv", default=True),
                io.Combo.Input(
                    "attention_mode",
                    options=["checkpoint", "auto", "sol_balanced", "sol_fast", "sol_all", "ck_int8_all", "sdpa"],
                    default="checkpoint",
                ),
                io.Float.Input("sol_tau", default=0.5, min=0.1, max=4.0, step=0.05),
                io.String.Input("skip_layers", default="0,1,16,17,18,28,29"),
                io.Float.Input("fbcache_threshold", default=0.0, min=0.0, max=0.25, step=0.005),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        vbar_prefetch=True,
        cache_static_cond=True,
        fuse_rms_mod_qkv=True,
        attention_mode="checkpoint",
        sol_tau=0.5,
        skip_layers="0,1,16,17,18,28,29",
        fbcache_threshold=0.0,
    ):
        patched = patch_ming_dit(
            model,
            vbar_prefetch=vbar_prefetch,
            cache_static_cond=cache_static_cond,
            fuse_rms_mod_qkv=fuse_rms_mod_qkv,
            attention_mode=attention_mode,
            sol_tau=sol_tau,
            skip_layers=skip_layers,
            fbcache_threshold=fbcache_threshold,
        )
        return io.NodeOutput(patched)


class MingNativeTextEncodeEdit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MingNativeTextEncodeEdit",
            display_name="Text Encode Ming-Image Edit",
            category="model/conditioning/ming image",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input(
                    "vae",
                    optional=True,
                    tooltip="Without a VAE the images only condition the text encoder through the vision tower.",
                ),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Autogrow.Input(
                    "images",
                    template=io.Autogrow.TemplateNames(io.Image.Input("image"), names=[f"image_{i}" for i in range(1, 9)], min=0),
                    tooltip="Optional reference images, seen by the text encoder and appended to the latent sequence as clean frames. Later images are resized to the first one, and the sampled latent should match its size.",
                ),
            ],
            outputs=[io.Conditioning.Output()],
        )

    @classmethod
    def execute(cls, clip, prompt, images: io.Autogrow.Type | None = None, vae=None, **kwargs):
        merged = dict(images) if images else {}
        for key, value in kwargs.items():
            if key.startswith("image_") and value is not None:
                merged.setdefault(key, value)

        def _sort_key(name: str):
            tail = name.rsplit("_", 1)[-1]
            return (0, int(tail)) if tail.isdigit() else (1, name)

        references = [merged[name][:, :, :, :3] for name in sorted(merged, key=_sort_key) if merged[name] is not None]
        tokens = clip.tokenize(prompt, images=references)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        if vae is not None and references:
            height, width = references[0].shape[1:3]
            latents = [
                vae.encode(comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "bilinear", "disabled").movedim(1, -1))
                for image in references
            ]
            conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": latents}, append=True)
        return io.NodeOutput(conditioning)
