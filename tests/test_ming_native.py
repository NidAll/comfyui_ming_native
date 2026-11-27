import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

from comfy.cli_args import args

args.cpu = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import comfy.model_detection
import comfy.ops
import comfy.patcher_extension
import comfy.supported_models
from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor, TensorWiseINT8Layout
from safetensors.torch import save_file

from comfyui_ming_native import comfy_entrypoint
from comfyui_ming_native.integration import MingModelConfig, register_model
from comfyui_ming_native.ming_model import MingNextDiT
from comfyui_ming_native.ming_text import BailingMoeV2Config, BailingSparseMoe, _MingRawTokenizer, _build_routing_plan
from comfyui_ming_native.nodes import MingNativeSpeedPatch, MingNativeTextEncodeEdit, MingNativeTextEncoderLoader
from comfyui_ming_native.quant_experts import ming_operations
from comfyui_ming_native.speed_patch import MingDiTSpeedRunner, MingSpeedConfig, parse_skip_layers


class MingNativeTests(unittest.TestCase):
    def test_extension_and_node_registration(self):
        extension = asyncio.run(comfy_entrypoint())
        asyncio.run(extension.on_load())
        asyncio.run(extension.on_load())
        if hasattr(comfy.supported_models, "MingImage"):
            self.assertEqual(comfy.supported_models.models.count(MingModelConfig), 0)
        else:
            self.assertEqual(comfy.supported_models.models.count(MingModelConfig), 1)
        classes = asyncio.run(extension.get_node_list())
        self.assertEqual(classes, [MingNativeTextEncoderLoader, MingNativeSpeedPatch, MingNativeTextEncodeEdit])
        self.assertEqual(classes[0].define_schema().node_id, "MingNativeTextEncoderLoader")
        self.assertEqual(classes[1].define_schema().node_id, "MingNativeSpeedPatch")

    def test_design_checkpoint_detection(self):
        state = {
            "cap_embedder.1.weight": torch.empty(3840, 2560, device="meta"),
            "noise_refiner.0.attention.k_norm.weight": torch.empty(128, device="meta"),
        }
        for index in range(30):
            state[f"layers.{index}.ffn_norm1.weight"] = torch.empty(3840, device="meta")
        register_model()
        config = comfy.model_detection.model_config_from_unet(state, "")
        expected_types = (MingModelConfig,)
        if hasattr(comfy.supported_models, "MingImage"):
            expected_types = (MingModelConfig, comfy.supported_models.MingImage)
        self.assertIsInstance(config, expected_types)
        self.assertEqual(config.unet_config["masked_pad_multiple"], 32)
        self.assertEqual(config.sampling_settings["shift"], 3.16)

        # Direct MingModelConfig.matches check (for older ComfyUI fallback path)
        unet_cfg = {"image_model": "lumina2", "dim": 3840, "n_layers": 30, "cap_feat_dim": 2560}
        self.assertTrue(MingModelConfig.matches(unet_cfg, state, ""))
        state["cap_pad_token"] = torch.empty(1, 3840, device="meta")
        self.assertFalse(MingModelConfig.matches(unet_cfg, state, ""))
        state["__ming_image__"] = torch.empty(0, device="meta")
        self.assertTrue(MingModelConfig.matches(unet_cfg, state, ""))

    def test_multiframe_forward_with_reference_and_padding(self):
        torch.manual_seed(1)
        model = MingNextDiT(
            patch_size=2, in_channels=16, dim=384, n_layers=1, n_refiner_layers=1,
            n_heads=3, n_kv_heads=3, ffn_dim_multiplier=1.0, cap_feat_dim=64,
            axes_dims=[32, 48, 48], axes_lens=[128, 128, 128], qk_norm=True,
            z_image_modulation=True, time_scale=1000.0,
            operations=comfy.ops.manual_cast, device="cpu", dtype=torch.float32,
        )
        for parameter in model.parameters():
            parameter.data.uniform_(-0.01, 0.01)
        self.assertTrue(hasattr(model, "__ming_image__"))
        target = torch.randn(1, 16, 2, 9, 11)
        context = torch.randn(1, 4, 64)
        direct = torch.randn(1, 3, 384)
        reference = [torch.randn(1, 16, 8, 8)]
        output = model(target, torch.tensor([0.5]), context, 4, direct_context=direct, ref_frames=reference)
        self.assertEqual(tuple(output.shape), tuple(target.shape))
        self.assertTrue(torch.isfinite(output).all().item())

    def test_fused_w4a8_expert_bank_and_swiglu(self):
        torch.manual_seed(2)
        original = torch.randn(32, 256, dtype=torch.float16) * 0.05
        packed, params = AsymW4A8Int8Layout.quantize(original, codebook=False)
        checkpoint = {
            "weight": packed.view(2, 16, 128),
            "weight_s_rel": params.scale.view(2, 16, 16),
            "weight_s_channel": params.s_channel.view(2, 16),
            "comfy_quant": torch.tensor(list(json.dumps({"format": "asym_w4a8_int8"}).encode()), dtype=torch.uint8),
        }
        inputs = torch.randn(3, 256, dtype=torch.float16)
        gu_inputs = torch.randn(3, 512, dtype=torch.float16)
        deq_e1 = QuantizedTensor(packed, "AsymW4A8Int8Layout", params).dequantize()[16:]
        expected = torch.nn.functional.linear(inputs, deq_e1)
        expected_swiglu = torch.nn.functional.linear(comfy.ops._swiglu_eager(gu_inputs), deq_e1)
        for mode in ("auto", "quantized", "low_memory", "full_bank"):
            with self.subTest(mode=mode):
                experts = ming_operations({}, torch.float16, expert_mode=mode, compute_mode="fast_quantized").MoEExperts(
                    2, 256, 16, bias=False, device="cpu", dtype=torch.float16
                )
                experts.load_state_dict(checkpoint.copy(), strict=True)
                with experts.bank_resident(inputs, active_experts=[1]):
                    actual = experts.expert_linear(inputs, 1)
                    actual_swiglu = experts.expert_linear_swiglu(gu_inputs, 1)
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(actual_swiglu, expected_swiglu))

    def test_split_routing_parity(self):
        torch.manual_seed(3)
        cfg = BailingMoeV2Config(
            hidden_size=32, moe_intermediate_size=16, num_experts=8,
            num_experts_per_tok=2, n_group=2, topk_group=1,
        )
        ops = ming_operations({}, torch.float32, "low_memory")
        moe = BailingSparseMoe(cfg, device="cpu", dtype=torch.float32, ops=ops)
        sd = {
            "gate.proj.weight": torch.randn(8, 32) * 0.05,
            "gate.expert_bias": torch.randn(8) * 0.05,
            "image_gate.proj.weight": torch.randn(8, 32) * 0.05,
            "image_gate.expert_bias": torch.randn(8) * 0.05,
            "experts.gate_up_proj.weight": torch.randn(8, 32, 32) * 0.05,
            "experts.down_proj.weight": torch.randn(8, 32, 16) * 0.05,
            "shared_experts.gate_proj.weight": torch.randn(16, 32) * 0.05,
            "shared_experts.up_proj.weight": torch.randn(16, 32) * 0.05,
            "shared_experts.down_proj.weight": torch.randn(32, 16) * 0.05,
        }
        moe.load_state_dict(sd, strict=True)
        x = torch.randn(1, 10, 32)
        for blocks in ([(6, 1, 4)], [(1, 1, 2), (6, 1, 4)]):
            mask = torch.zeros(1, 10, dtype=torch.bool)
            for s, gh, gw in blocks:
                mask[:, s : s + gh * gw] = True
            plan = _build_routing_plan(1, 10, blocks, x.device)
            out_split = moe(x, mask, routing_plan=plan)
            # Reference naive dual-gate + torch.where
            flat = x.reshape(-1, 32)
            ti, tw = moe.gate(flat)
            ii, iw = moe.image_gate(flat)
            m = mask.reshape(-1, 1)
            ref = moe.experts(flat, torch.where(m, ii, ti), torch.where(m, iw, tw)).view(1, 10, 32) + moe.shared_experts(x)
            self.assertTrue(torch.allclose(out_split, ref, atol=1e-5, rtol=1e-5))

    def test_fast_raw_tokenizer_bytes(self):
        tok_doc = {
            "version": "1.0",
            "model": {"type": "WordLevel", "vocab": {"hello": 0, "world": 1}, "unk_token": "hello"},
            "pre_tokenizer": {"type": "Whitespace"},
        }
        tensor = torch.tensor(list(json.dumps(tok_doc).encode("utf-8")), dtype=torch.uint8)
        raw = _MingRawTokenizer(tensor)
        self.assertEqual(raw("hello world")["input_ids"], [0, 1])

    def test_native_int8_convrot_linear(self):
        weight = torch.randn(16, 256, dtype=torch.float16)
        packed, params = TensorWiseINT8Layout.quantize(weight, per_channel=True, convrot=True)
        checkpoint = {
            "weight": packed,
            "weight_scale": params.scale,
            "comfy_quant": torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()), dtype=torch.uint8),
        }
        layer = comfy.ops.mixed_precision_ops({}, torch.float16).Linear(256, 16, bias=False, device="cpu", dtype=torch.float16)
        layer.load_state_dict(checkpoint, strict=True)
        output = layer(torch.randn(3, 256, dtype=torch.float16))
        self.assertEqual(tuple(output.shape), (3, 16))
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertTrue(layer.weight.params.convrot)

    def test_speed_patch_static_cond_cache_and_fbcache(self):
        torch.manual_seed(4)
        model = MingNextDiT(
            patch_size=2, in_channels=16, dim=384, n_layers=4, n_refiner_layers=1,
            n_heads=3, n_kv_heads=3, ffn_dim_multiplier=1.0, cap_feat_dim=64,
            axes_dims=[32, 48, 48], axes_lens=[128, 128, 128], qk_norm=True,
            z_image_modulation=True, time_scale=1000.0,
            operations=comfy.ops.manual_cast, device="cpu", dtype=torch.float32,
        )
        for p in model.parameters():
            p.data.uniform_(-0.01, 0.01)

        x = torch.randn(1, 16, 1, 8, 8)
        cap = torch.randn(1, 4, 64)
        direct = torch.randn(1, 3, 384)
        ref_frame = [torch.randn(1, 16, 8, 8)]

        # 1. Exact parity with static conditioning cache enabled across steps
        runner = MingDiTSpeedRunner(MingSpeedConfig(vbar_prefetch=False, cache_static_cond=True, fuse_rms_mod_qkv=False))
        opts = {"wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"ming_speed": [runner]}}}

        baseline_1 = model(x, torch.tensor([0.9]), cap, 4, direct_context=direct, ref_frames=ref_frame)
        patched_1 = model(x, torch.tensor([0.9]), cap, 4, direct_context=direct, ref_frames=ref_frame, transformer_options=dict(opts))
        patched_2 = model(x, torch.tensor([0.5]), cap, 4, direct_context=direct, ref_frames=ref_frame, transformer_options=dict(opts))
        baseline_2 = model(x, torch.tensor([0.5]), cap, 4, direct_context=direct, ref_frames=ref_frame)

        self.assertTrue(torch.allclose(baseline_1, patched_1, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(baseline_2, patched_2, atol=1e-5, rtol=1e-5))
        self.assertEqual(runner.stats["cond_cache_misses"], 1)
        self.assertEqual(runner.stats["cond_cache_hits"], 1)

        # Changing prompt invalidates cache cleanly
        cap2 = torch.randn(1, 4, 64)
        patched_3 = model(x, torch.tensor([0.5]), cap2, 4, direct_context=direct, ref_frames=ref_frame, transformer_options=dict(opts))
        baseline_3 = model(x, torch.tensor([0.5]), cap2, 4, direct_context=direct, ref_frames=ref_frame)
        self.assertTrue(torch.allclose(baseline_3, patched_3, atol=1e-5, rtol=1e-5))
        self.assertEqual(runner.stats["cond_cache_misses"], 2)

        # 2. FBCache protects first 2 steps and last steps (sigma <= 0.18), skips eligible middle step
        fb_runner = MingDiTSpeedRunner(MingSpeedConfig(vbar_prefetch=False, cache_static_cond=True, fuse_rms_mod_qkv=False, fbcache_threshold=10.0))
        fb_opts = {"wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"ming_speed": [fb_runner]}}}
        for sigma in (0.95, 0.80, 0.65, 0.50, 0.15):
            out = model(x, torch.tensor([sigma]), cap, 4, direct_context=direct, transformer_options=dict(fb_opts))
            self.assertTrue(torch.isfinite(out).all().item())
        # Step 0 & 1 protected -> step 2 skips (hit 1) -> step 3 must compute (max_consecutive=1) -> step 4 protected (sigma<=0.18)
        self.assertEqual(fb_runner.stats["fbcache_hits"], 1)
        self.assertEqual(parse_skip_layers("0,1,16-18,28,29"), {0, 1, 16, 17, 18, 28, 29})

    def test_quantize_te_bf16_to_w4a8_synthetic(self):
        from comfyui_ming_native.scripts.quantize_ming_te_w4a8 import quantize_ming_te_bf16_to_w4a8

        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            (root / "mllm").mkdir(parents=True)
            (root / "connector").mkdir(parents=True)
            (root / "mlp").mkdir(parents=True)

            # Build mini 2-layer thinker (layer 0 dense, layer 1 MoE with 2 experts), 1-layer connector, mlp, tokenizer
            h, inter, moe_inter, num_experts = 256, 256, 256, 2
            shard1 = {
                "model.model.word_embeddings.weight": torch.randn(32, h, dtype=torch.bfloat16),
                "model.model.layers.0.attention.query_key_value.weight": torch.randn(h, h, dtype=torch.bfloat16),
                "model.model.layers.0.attention.dense.weight": torch.randn(h, h, dtype=torch.bfloat16),
                "model.model.layers.0.attention.q_norm.weight": torch.ones(64, dtype=torch.bfloat16),
                "model.model.layers.0.attention.k_norm.weight": torch.ones(64, dtype=torch.bfloat16),
                "model.model.layers.0.input_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
                "model.model.layers.0.post_attention_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
                "model.model.layers.0.mlp.gate_proj.weight": torch.randn(inter, h, dtype=torch.bfloat16),
                "model.model.layers.0.mlp.up_proj.weight": torch.randn(inter, h, dtype=torch.bfloat16),
                "model.model.layers.0.mlp.down_proj.weight": torch.randn(h, inter, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.experts.0.gate_proj.weight": torch.randn(moe_inter, h, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.experts.0.up_proj.weight": torch.randn(moe_inter, h, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.experts.0.down_proj.weight": torch.randn(h, moe_inter, dtype=torch.bfloat16),
                "vision.patch_embed.proj.weight": torch.randn(16, 3, 2, 2, 2, dtype=torch.bfloat16),
            }
            shard2 = {
                "model.model.layers.1.attention.query_key_value.weight": torch.randn(h, h, dtype=torch.bfloat16),
                "model.model.layers.1.attention.dense.weight": torch.randn(h, h, dtype=torch.bfloat16),
                "model.model.layers.1.attention.q_norm.weight": torch.ones(64, dtype=torch.bfloat16),
                "model.model.layers.1.attention.k_norm.weight": torch.ones(64, dtype=torch.bfloat16),
                "model.model.layers.1.input_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
                "model.model.layers.1.post_attention_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.gate.weight": torch.randn(num_experts, h, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.gate.expert_bias": torch.zeros(num_experts, dtype=torch.float32),
                "model.model.layers.1.mlp.image_gate.weight": torch.randn(num_experts, h, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.image_gate.expert_bias": torch.zeros(num_experts, dtype=torch.float32),
                "model.model.layers.1.mlp.audio_gate.weight": torch.randn(num_experts, h, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.audio_gate.expert_bias": torch.zeros(num_experts, dtype=torch.float32),
                "model.model.layers.1.mlp.shared_experts.gate_proj.weight": torch.randn(moe_inter, h, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.shared_experts.up_proj.weight": torch.randn(moe_inter, h, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.shared_experts.down_proj.weight": torch.randn(h, moe_inter, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.experts.1.gate_proj.weight": torch.randn(moe_inter, h, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.experts.1.up_proj.weight": torch.randn(moe_inter, h, dtype=torch.bfloat16),
                "model.model.layers.1.mlp.experts.1.down_proj.weight": torch.randn(h, moe_inter, dtype=torch.bfloat16),
                "model.model.norm.weight": torch.ones(h, dtype=torch.bfloat16),
                "model.lm_head.weight": torch.randn(32, h, dtype=torch.bfloat16),
                "linear_proj.0.weight": torch.randn(h, h, dtype=torch.bfloat16),
                "linear_proj.0.bias": torch.zeros(h, dtype=torch.bfloat16),
            }
            save_file(shard1, str(root / "mllm/model-00001-of-00002.safetensors"))
            save_file(shard2, str(root / "mllm/model-00002-of-00002.safetensors"))
            mllm_wmap = {k: "model-00001-of-00002.safetensors" for k in shard1}
            mllm_wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2})
            (root / "mllm/model.safetensors.index.json").write_text(json.dumps({"weight_map": mllm_wmap}))
            (root / "mllm/tokenizer.json").write_text(json.dumps({"version": "1.0"}))

            conn_s1 = {
                "model.embed_tokens.weight": torch.randn(32, h, dtype=torch.float32),
                "model.layers.0.input_layernorm.weight": torch.ones(h, dtype=torch.float32),
                "model.layers.0.post_attention_layernorm.weight": torch.ones(h, dtype=torch.float32),
                "model.layers.0.self_attn.q_proj.weight": torch.randn(h, h, dtype=torch.float32),
                "model.layers.0.self_attn.q_proj.bias": torch.zeros(h, dtype=torch.float32),
                "model.layers.0.self_attn.k_proj.weight": torch.randn(h, h, dtype=torch.float32),
                "model.layers.0.self_attn.k_proj.bias": torch.zeros(h, dtype=torch.float32),
                "model.layers.0.self_attn.v_proj.weight": torch.randn(h, h, dtype=torch.float32),
                "model.layers.0.self_attn.v_proj.bias": torch.zeros(h, dtype=torch.float32),
                "model.layers.0.self_attn.o_proj.weight": torch.randn(h, h, dtype=torch.float32),
                "model.layers.0.mlp.gate_proj.weight": torch.randn(h, h, dtype=torch.float32),
                "model.layers.0.mlp.up_proj.weight": torch.randn(h, h, dtype=torch.float32),
                "model.layers.0.mlp.down_proj.weight": torch.randn(h, h, dtype=torch.float32),
                "model.norm.weight": torch.ones(h, dtype=torch.float32),
            }
            save_file(conn_s1, str(root / "connector/model-00001-of-00001.safetensors"))
            (root / "connector/model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in conn_s1}})
            )

            mlp_t = {
                "query_tokens_dict.16x16": torch.randn(16, h, dtype=torch.float32),
                "proj_in.weight": torch.randn(h, h, dtype=torch.float32),
                "proj_in.bias": torch.zeros(h, dtype=torch.float32),
                "proj_out.weight": torch.randn(h, h, dtype=torch.float32),
                "proj_out.bias": torch.zeros(h, dtype=torch.float32),
            }
            save_file(mlp_t, str(root / "mlp/model.safetensors"))

            out_file = Path(tmp) / "out_w4a8.safetensors"
            summary = quantize_ming_te_bf16_to_w4a8(
                output_path=out_file,
                local_dir=root,
                work_dir=Path(tmp) / "work",
                devices=[torch.device("cpu")],
                verify=True,
                num_thinker_layers=2,
                num_experts=num_experts,
                num_connector_layers=1,
                strict_official_counts=False,
            )
            self.assertTrue(out_file.exists())
            self.assertIn("verified", summary)

    def test_kaggle_notebook_valid_json(self):
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_quantize_ming_0_2_te_w4a8.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)
        self.assertEqual(nb["metadata"]["kaggle"]["accelerator"], "nvidiaTeslaT4")

    def test_workflow_links(self):
        import comfy_api.latest._io as _io

        root = Path(__file__).resolve().parents[1] / "workflows"
        for name in (
            "ming_design_w4a8_int8.json",
            "ming_design_edit_w4a8_int8.json",
            "ming_0_2_design_fast.json",
            "ming_0_2_design_edit_fast.json",
        ):
            with self.subTest(name=name):
                workflow = json.loads((root / name).read_text())
                nodes = {node["id"]: node for node in workflow["nodes"]}
                self.assertEqual(nodes[7]["widgets_values"][2:4], [12, 1.0])
                self.assertEqual(nodes[6]["widgets_values"], [1024, 1024, 1, 1])
                for node in workflow["nodes"]:
                    if node["type"] == "MingNativeTextEncoderLoader":
                        self.assertEqual(len(node["widgets_values"]), 4)
                    elif node["type"] == "MingNativeSpeedPatch":
                        self.assertEqual(len(node["widgets_values"]), 7)
                    elif node["type"] == "MingNativeTextEncodeEdit":
                        # Verify V3 Autogrow slot names expand cleanly under ComfyUI's live parser
                        live_inputs = {inp["name"]: "LINK" for inp in node["inputs"]}
                        live_inputs["prompt"] = node["widgets_values"][0]
                        out = {"required": {}, "optional": {}, "dynamic_paths": {}, "dynamic_paths_default_value": {}}
                        _io.parse_class_inputs(out, live_inputs, MingNativeTextEncodeEdit.INPUT_TYPES())
                        self.assertIn("images.image_1", out["dynamic_paths"])
                for link_id, source, output, target, input_index, data_type in workflow["links"]:
                    self.assertIn(link_id, nodes[source]["outputs"][output]["links"])
                    self.assertEqual(nodes[target]["inputs"][input_index]["link"], link_id)
                    self.assertEqual(nodes[source]["outputs"][output]["type"], data_type)
                    self.assertEqual(nodes[target]["inputs"][input_index]["type"], data_type)

    def test_reference_conditioning(self):
        class Clip:
            def tokenize(self, prompt, images):
                self.images = images
                return prompt

            def encode_from_tokens_scheduled(self, tokens):
                return [[torch.zeros(1, 2, 4), {"direct_context": torch.ones(1, 2, 4)}]]

        class Vae:
            def __init__(self):
                self.seen_channels = []

            def encode(self, image):
                self.seen_channels.append(image.shape[-1])
                return torch.zeros(1, 16, 1, 4, 4)

        clip = Clip()
        vae = Vae()
        image = torch.zeros(1, 32, 32, 4)
        # 1. Standard V3 Autogrow dict input (and RGBA -> RGB strip for both CLIP and VAE)
        result = MingNativeTextEncodeEdit.execute(clip, "edit", {"image_1": image}, vae=vae).result[0]
        self.assertEqual(len(clip.images), 1)
        self.assertEqual(clip.images[0].shape[-1], 3)
        self.assertEqual(vae.seen_channels, [3])
        self.assertEqual(len(result[0][1]["reference_latents"]), 1)

        # 2. Legacy top-level image_1 / image_2 kwargs fallback (e.g. older workflows)
        vae2 = Vae()
        result_legacy = MingNativeTextEncodeEdit.execute(
            clip, "edit", {}, vae=vae2, image_2=image, image_1=image
        ).result[0]
        self.assertEqual(len(clip.images), 2)
        self.assertEqual(vae2.seen_channels, [3, 3])
        self.assertEqual(len(result_legacy[0][1]["reference_latents"]), 2)

        # 3. Zero reference images
        result_empty = MingNativeTextEncodeEdit.execute(clip, "t2i", {}, vae=vae2).result[0]
        self.assertEqual(len(clip.images), 0)
        self.assertNotIn("reference_latents", result_empty[0][1])

    def test_comfy_lora_loader_compatibility(self):
        import comfy.model_patcher
        import comfy.sd
        from comfyui_ming_native.integration import MingBaseModel
        from comfyui_ming_native.speed_patch import _SPEED_PATCH_KEY, patch_ming_dit

        torch.manual_seed(11)
        unet_cfg = {
            "image_model": "ming_image",
            "patch_size": 2,
            "in_channels": 16,
            "dim": 384,
            "n_layers": 2,
            "n_refiner_layers": 1,
            "n_heads": 3,
            "n_kv_heads": 3,
            "ffn_dim_multiplier": 1.0,
            "cap_feat_dim": 64,
            "axes_dims": [32, 48, 48],
            "axes_lens": [128, 128, 128],
            "qk_norm": True,
            "z_image_modulation": True,
            "time_scale": 1000.0,
            "masked_pad_multiple": 32,
        }
        model_cfg = MingModelConfig(unet_cfg)
        model_cfg.unet_config = dict(unet_cfg)
        model_cfg.set_inference_dtype(torch.float32, torch.float32)
        base_model = MingBaseModel(model_cfg, device=torch.device("cpu"))
        for p in base_model.parameters():
            p.data.uniform_(-0.02, 0.02)

        mp = comfy.model_patcher.ModelPatcher(base_model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        x = torch.randn(1, 16, 1, 8, 8)
        t = torch.tensor([0.5])
        cap = torch.randn(1, 4, 64)
        direct = torch.randn(1, 3, 384)
        ref_frame = [torch.randn(1, 16, 8, 8)]

        # Synthetic LoRA mixing Diffusers split to_q/to_out.0 + generic cap_embedder + fused qkv
        r = 4
        lora_sd = {
            "transformer.layers.0.attention.to_q.lora_A.weight": torch.randn(r, 384) * 0.2,
            "transformer.layers.0.attention.to_q.lora_B.weight": torch.randn(384, r) * 0.2,
            "transformer.layers.0.attention.to_out.0.lora_A.weight": torch.randn(r, 384) * 0.2,
            "transformer.layers.0.attention.to_out.0.lora_B.weight": torch.randn(384, r) * 0.2,
            "diffusion_model.cap_embedder.1.lora_down.weight": torch.randn(r, 64) * 0.2,
            "diffusion_model.cap_embedder.1.lora_up.weight": torch.randn(384, r) * 0.2,
            "diffusion_model.layers.1.attention.qkv.lora_down.weight": torch.randn(r, 384) * 0.2,
            "diffusion_model.layers.1.attention.qkv.lora_up.weight": torch.randn(384 * 3, r) * 0.2,
        }

        def run_patcher(patcher):
            patcher.patch_model(torch.device("cpu"))
            patcher.inject_model()
            patcher.pre_run()
            try:
                opts = {"wrappers": patcher.wrappers}
                return patcher.model.diffusion_model(
                    x, t, cap, 4, direct_context=direct, ref_frames=ref_frame, transformer_options=opts
                ).detach().clone()
            finally:
                patcher.eject_model()
                patcher.unpatch_model(torch.device("cpu"))

        # 1. Baseline without LoRA vs Optimize -> run -> Load LoRA AFTER Optimize
        opt_first = patch_ming_dit(mp, vbar_prefetch=False, cache_static_cond=True, fuse_rms_mod_qkv=False)
        out_no_lora = run_patcher(opt_first)

        lora_after_opt, _ = comfy.sd.load_lora_for_models(opt_first, None, lora_sd, 1.0, 0.0)
        # Verify ON_CLONE gave the LoRA clone an isolated speed runner
        runner_a = opt_first.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL][_SPEED_PATCH_KEY][0]
        runner_b = lora_after_opt.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL][_SPEED_PATCH_KEY][0]
        self.assertIsNot(runner_a, runner_b)
        out_opt_then_lora = run_patcher(lora_after_opt)

        # 2. Load LoRA BEFORE Optimize, and unpatched ComfyUI LoRA baseline
        lora_plain, _ = comfy.sd.load_lora_for_models(mp, None, lora_sd, 1.0, 0.0)
        out_lora_plain = run_patcher(lora_plain)
        opt_after_lora = patch_ming_dit(lora_plain, vbar_prefetch=False, cache_static_cond=True, fuse_rms_mod_qkv=False)
        out_lora_then_opt = run_patcher(opt_after_lora)

        # LoRA must actually change the output and both node orders must match ComfyUI's plain LoRA output
        self.assertFalse(torch.allclose(out_no_lora, out_lora_plain, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(out_opt_then_lora, out_lora_plain, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(out_lora_then_opt, out_lora_plain, atol=1e-5, rtol=1e-5))

        # 3. Bypass LoRA after Optimize must match normal LoRA on non-sliced keys (upstream BypassLoRA skips sliced q/k/v tuples)
        bypass_lora_sd = {k: v for k, v in lora_sd.items() if ".to_q." not in k}
        lora_plain_nonsliced, _ = comfy.sd.load_lora_for_models(mp, None, bypass_lora_sd, 1.0, 0.0)
        out_lora_plain_nonsliced = run_patcher(lora_plain_nonsliced)
        bypass_after_opt, _ = comfy.sd.load_bypass_lora_for_models(opt_first, None, bypass_lora_sd, 1.0, 0.0)
        out_bypass = run_patcher(bypass_after_opt)
        self.assertFalse(torch.allclose(out_no_lora, out_bypass, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(out_bypass, out_lora_plain_nonsliced, atol=1e-4, rtol=1e-4))

    def test_moe_experts_w4a8_lora_weight_function_fallback(self):
        torch.manual_seed(12)
        original = torch.randn(32, 256, dtype=torch.float16) * 0.05
        packed, params = AsymW4A8Int8Layout.quantize(original, codebook=False)
        checkpoint = {
            "weight": packed.view(2, 16, 128),
            "weight_s_rel": params.scale.view(2, 16, 16),
            "weight_s_channel": params.s_channel.view(2, 16),
            "comfy_quant": torch.tensor(list(json.dumps({"format": "asym_w4a8_int8"}).encode()), dtype=torch.uint8),
        }
        experts = ming_operations({}, torch.float16, expert_mode="auto", compute_mode="fast_quantized").MoEExperts(
            2, 256, 16, bias=False, device="cpu", dtype=torch.float16
        )
        experts.load_state_dict(checkpoint, strict=True)
        delta = torch.randn(32, 256, dtype=torch.float16) * 0.02
        experts.weight_function = [lambda w: w + delta.to(w.device, w.dtype)]

        inputs = torch.randn(3, 256, dtype=torch.float16)
        expected_w = QuantizedTensor(packed, "AsymW4A8Int8Layout", params).dequantize()[16:] + delta[16:]
        expected = torch.nn.functional.linear(inputs, expected_w)
        with experts.bank_resident(inputs, active_experts=[1]):
            actual = experts.expert_linear(inputs, 1)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-3, rtol=1e-3))

    def test_edit_mode_tail_pruning_and_fast_vision_parity(self):
        from comfy.text_encoders import qwen_vl
        from comfyui_ming_native.ming_text import _run_vision_fast

        torch.manual_seed(17)
        # 1. Multi-reference edit mode: lossless target-only last-layer + FinalLayer tail pruning
        model = MingNextDiT(
            patch_size=2, in_channels=16, dim=384, n_layers=4, n_refiner_layers=1,
            n_heads=3, n_kv_heads=3, ffn_dim_multiplier=1.0, cap_feat_dim=64,
            axes_dims=[32, 48, 48], axes_lens=[128, 128, 128], qk_norm=True,
            z_image_modulation=True, time_scale=1000.0,
            operations=comfy.ops.manual_cast, device="cpu", dtype=torch.float32,
        )
        for p in model.parameters():
            p.data.uniform_(-0.02, 0.02)

        x = torch.randn(1, 16, 1, 8, 8)
        cap = torch.randn(1, 5, 64)
        direct = torch.randn(1, 4, 384)
        refs = [torch.randn(1, 16, 8, 8), torch.randn(1, 16, 8, 8)]

        runner = MingDiTSpeedRunner(MingSpeedConfig(vbar_prefetch=False, cache_static_cond=True, fuse_rms_mod_qkv=False))
        opts = {"wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"ming_speed": [runner]}}}

        ref_out = model(x, torch.tensor([0.7]), cap, 5, direct_context=direct, ref_frames=refs)
        fast_out = model(x, torch.tensor([0.7]), cap, 5, direct_context=direct, ref_frames=refs, transformer_options=dict(opts))
        self.assertTrue(torch.allclose(ref_out, fast_out, atol=1e-5, rtol=1e-5))

        # Edit-mode FBCache uses target-slice delta and produces finite, target-shaped outputs on skip steps
        fb_runner = MingDiTSpeedRunner(
            MingSpeedConfig(vbar_prefetch=False, cache_static_cond=True, fuse_rms_mod_qkv=False, fbcache_threshold=10.0)
        )
        fb_opts = {"wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"ming_speed": [fb_runner]}}}
        for sigma in (0.95, 0.80, 0.65, 0.50, 0.15):
            out = model(x, torch.tensor([sigma]), cap, 5, direct_context=direct, ref_frames=refs, transformer_options=dict(fb_opts))
            self.assertEqual(tuple(out.shape), tuple(x.shape))
            self.assertTrue(torch.isfinite(out).all().item())
        self.assertEqual(fb_runner.stats["fbcache_hits"], 1)

        # 2. Fast batched-window Vision Tower parity vs upstream Qwen2VLVisionTransformer
        vision = qwen_vl.Qwen2VLVisionTransformer(
            hidden_size=64, output_hidden_size=128, intermediate_size=128,
            num_heads=4, num_layers=2, window_size=56,
            device="cpu", dtype=torch.float32, ops=comfy.ops.manual_cast,
        )
        vision.fullatt_block_indexes = [1]
        for p in vision.parameters():
            p.data.uniform_(-0.02, 0.02)

        # Uniform windows (grid 8x8 -> 4x4 merged -> 2x2 windows of 16 patches) and mixed edge windows (grid 10x6)
        for grid_h, grid_w in ((8, 8), (10, 6)):
            with self.subTest(grid=(grid_h, grid_w)):
                n_patches = grid_h * grid_w
                pixels = torch.randn(n_patches, 3 * 2 * 14 * 14, dtype=torch.float32)
                grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
                ref_v = vision(pixels, grid_thw)
                fast_v = _run_vision_fast(vision, pixels, grid_thw, vbar_prefetch=False)
                self.assertTrue(torch.allclose(ref_v, fast_v, atol=1e-5, rtol=1e-5))

    def test_connector_block_fused_mlp_and_gemv_flag_parity(self):
        from comfy.text_encoders.llama import TransformerBlock, precompute_freqs_cis
        from comfy.ldm.modules.attention import optimized_attention_for_device
        from comfyui_ming_native.ming_text import MingConnectorBlock, MingConnectorConfig

        torch.manual_seed(23)
        cfg = MingConnectorConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
        ref = TransformerBlock(cfg, index=0, device="cpu", dtype=torch.float32, ops=comfy.ops.manual_cast)
        fast = MingConnectorBlock(cfg, index=0, device="cpu", dtype=torch.float32, ops=comfy.ops.manual_cast)
        for p in ref.parameters():
            p.data.uniform_(-0.02, 0.02)
        fast.load_state_dict(ref.state_dict(), strict=True)

        x = torch.randn(1, 8, 64)
        pos = torch.arange(8).unsqueeze(0)
        freqs = precompute_freqs_cis(cfg.head_dim, pos, cfg.rope_theta, device=x.device)
        opt_attn = optimized_attention_for_device(x.device, mask=False, small_input=True)
        with torch.no_grad():
            out_ref, _ = ref(x.clone(), attention_mask=None, freqs_cis=freqs, optimized_attention=opt_attn)
            out_fast, _ = fast(x.clone(), attention_mask=None, freqs_cis=freqs, optimized_attention=opt_attn, residual_scale=None)
        self.assertTrue(torch.allclose(out_ref, out_fast, atol=1e-5, rtol=1e-5))

        # comfy_gemv_optimized enabled only on fast_quantized auto/quantized MoE banks
        self.assertTrue(ming_operations({}, torch.float16, "auto", "fast_quantized").MoEExperts.comfy_gemv_optimized)
        self.assertTrue(ming_operations({}, torch.float16, "quantized", "fast_quantized").MoEExperts.comfy_gemv_optimized)
        self.assertFalse(ming_operations({}, torch.float16, "low_memory", "fast_quantized").MoEExperts.comfy_gemv_optimized)
        self.assertFalse(ming_operations({}, torch.float16, "full_bank", "fast_quantized").MoEExperts.comfy_gemv_optimized)
        self.assertFalse(ming_operations({}, torch.float16, "auto", "full_precision_mm").MoEExperts.comfy_gemv_optimized)

    def test_static_cond_version_invalidation_and_unified_prefetch_queue(self):
        from unittest import mock
        from comfyui_ming_native import speed_patch as sp

        torch.manual_seed(29)
        model = MingNextDiT(
            patch_size=2, in_channels=16, dim=384, n_layers=2, n_refiner_layers=1,
            n_heads=3, n_kv_heads=3, ffn_dim_multiplier=1.0, cap_feat_dim=64,
            axes_dims=[32, 48, 48], axes_lens=[128, 128, 128], qk_norm=True,
            z_image_modulation=True, time_scale=1000.0,
            operations=comfy.ops.manual_cast, device="cpu", dtype=torch.float32,
        )
        for p in model.parameters():
            p.data.uniform_(-0.01, 0.01)

        x = torch.randn(1, 16, 1, 8, 8)
        cap = torch.randn(1, 4, 64)
        direct = torch.randn(1, 3, 384)
        runner = MingDiTSpeedRunner(MingSpeedConfig(vbar_prefetch=False, cache_static_cond=True, fuse_rms_mod_qkv=False))
        opts = {"wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"ming_speed": [runner]}}}

        # 1. Same tensor object hits fast tag path; in-place mutation bumps _version and invalidates cleanly
        out1 = model(x, torch.tensor([0.8]), cap, 4, direct_context=direct, transformer_options=dict(opts))
        out2 = model(x, torch.tensor([0.8]), cap, 4, direct_context=direct, transformer_options=dict(opts))
        self.assertTrue(torch.allclose(out1, out2, atol=1e-6, rtol=1e-6))
        self.assertEqual(runner.stats["cond_cache_hits"], 1)

        cap.add_(0.5)
        out_mut = model(x, torch.tensor([0.8]), cap, 4, direct_context=direct, transformer_options=dict(opts))
        ref_mut = model(x, torch.tensor([0.8]), cap, 4, direct_context=direct)
        self.assertEqual(runner.stats["cond_cache_misses"], 2)
        self.assertTrue(torch.allclose(out_mut, ref_mut, atol=1e-5, rtol=1e-5))

        # 1b. Works cleanly under torch.inference_mode() (ComfyUI sampler context where _version is unavailable)
        inf_runner = MingDiTSpeedRunner(MingSpeedConfig(vbar_prefetch=False, cache_static_cond=True, fuse_rms_mod_qkv=False))
        inf_opts = {"wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"ming_speed": [inf_runner]}}}
        with torch.inference_mode():
            x_inf = torch.randn(1, 16, 1, 8, 8)
            cap_inf = torch.randn(1, 4, 64)
            direct_inf = torch.randn(1, 3, 384)
            out_inf1 = model(x_inf, torch.tensor([0.8]), cap_inf, 4, direct_context=direct_inf, transformer_options=dict(inf_opts))
            out_inf2 = model(x_inf, torch.tensor([0.8]), cap_inf, 4, direct_context=direct_inf, transformer_options=dict(inf_opts))
        self.assertTrue(torch.allclose(out_inf1, out_inf2, atol=1e-6, rtol=1e-6))
        self.assertEqual(inf_runner.stats["cond_cache_misses"], 1)
        self.assertEqual(inf_runner.stats["cond_cache_hits"], 1)

        # 2. Unified VBAR prefetch queue spans noise_refiner -> layers -> final_layer on cache hits
        created_queues = []
        popped_modules = []

        class FakePrefetch:
            @staticmethod
            def make_prefetch_queue(units, device, opts):
                created_queues.append(list(units))
                return [None] + list(units) + [None]

            @staticmethod
            def prefetch_queue_pop(queue, device, module, dtype=None):
                if module is not None:
                    popped_modules.append(module)
                if len(queue) > 0:
                    queue.pop(0)

        vbar_runner = MingDiTSpeedRunner(MingSpeedConfig(vbar_prefetch=True, cache_static_cond=True, fuse_rms_mod_qkv=False))
        vbar_opts = {"wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"ming_speed": [vbar_runner]}}}
        with mock.patch.object(sp, "_model_prefetch", FakePrefetch):
            model(x, torch.tensor([0.8]), cap, 4, direct_context=direct, transformer_options=dict(vbar_opts))
            created_queues.clear()
            popped_modules.clear()
            model(x, torch.tensor([0.5]), cap, 4, direct_context=direct, transformer_options=dict(vbar_opts))

        expected_units = list(model.noise_refiner) + list(model.layers) + [model.final_layer]
        self.assertEqual(len(created_queues), 1)
        self.assertEqual(created_queues[0], expected_units)
        self.assertEqual(popped_modules, expected_units)

    def test_auto_attention_mode_selection_and_safeguards(self):
        from unittest import mock
        from comfy.ldm.modules.attention import ComfyAttention
        from comfyui_ming_native import speed_patch as sp

        # Schema exposes 'auto' while keeping 'checkpoint' as default and 7 widgets total
        schema = MingNativeSpeedPatch.define_schema()
        attn_inp = next(inp for inp in schema.inputs if inp.id == "attention_mode")
        self.assertIn("auto", attn_inp.options)
        self.assertEqual(attn_inp.default, "checkpoint")

        ck_int8_att = ComfyAttention()
        ck_int8_att.method = "comfy_kitchen_int8"
        bf16_sdpa_att = ComfyAttention()
        bf16_sdpa_att.method = None

        created = []

        def fake_override(method, device, tau=0.5):
            att = ComfyAttention()
            att.method = method
            att.tau = tau
            created.append((method, tau))
            return att

        cuda_dev = torch.device("cuda", 0)
        cpu_dev = torch.device("cpu")
        skip = {0, 1, 16, 17, 18, 28, 29}

        with mock.patch.object(sp, "_make_override_attention", side_effect=fake_override):
            cache = {}
            # 1. 1 MP T2I (<5632) on INT8 checkpoint stays on dense checkpoint INT8
            r_4k = sp._resolve_auto_attention(5, ck_int8_att, 3968, 0.8, None, skip, cuda_dev, 0.5, cache)
            self.assertIs(r_4k, ck_int8_att)

            # 2. 1 MP T2I (4096 >= 3584) on BF16 SDPA checkpoint upgrades non-skip layers to sol_attn
            r_bf16_4k = sp._resolve_auto_attention(5, bf16_sdpa_att, 4096, 0.8, None, skip, cuda_dev, 0.5, cache)
            self.assertEqual(r_bf16_4k.method, "comfy_kitchen_sol")
            self.assertEqual(r_bf16_4k.tau, 0.5)

            # 3. Edit 1-ref / 2 MP (7424 >= 5632) switches non-skip INT8 layers to sol_attn(tau=0.5)
            r_7k = sp._resolve_auto_attention(5, ck_int8_att, 7424, 0.8, None, skip, cuda_dev, 0.5, cache)
            self.assertEqual(r_7k.method, "comfy_kitchen_sol")
            self.assertEqual(r_7k.tau, 0.5)

            # 4. Protected skip_layers always stay dense checkpoint
            r_skip = sp._resolve_auto_attention(17, bf16_sdpa_att, 11520, 0.8, None, skip, cuda_dev, 0.5, cache)
            self.assertIs(r_skip, bf16_sdpa_att)

            # 5. High token count (>=10240) bumps tau to max(sol_tau, 0.75)
            r_11k = sp._resolve_auto_attention(5, ck_int8_att, 11520, 0.8, None, skip, cuda_dev, 0.5, cache)
            self.assertEqual(r_11k.method, "comfy_kitchen_sol")
            self.assertEqual(r_11k.tau, 0.75)

            # 6. Final detail steps (sigma <= 0.25) revert to dense checkpoint even at 11.5k tokens
            r_final = sp._resolve_auto_attention(5, ck_int8_att, 11520, 0.20, None, skip, cuda_dev, 0.5, cache)
            self.assertIs(r_final, ck_int8_att)

            # 7. noise_refiner stays native below 5632 and uses dense ck_int8 at >=5632
            r_nr_4k = sp._resolve_auto_attention(0, bf16_sdpa_att, 3968, -1.0, None, skip, cuda_dev, 0.5, cache, is_noise_refiner=True)
            self.assertIs(r_nr_4k, bf16_sdpa_att)
            r_nr_7k = sp._resolve_auto_attention(0, bf16_sdpa_att, 7424, -1.0, None, skip, cuda_dev, 0.5, cache, is_noise_refiner=True)
            self.assertEqual(r_nr_7k.method, "comfy_kitchen_int8")

            # 8. CPU or explicit mask safely falls back to checkpoint
            r_cpu = sp._resolve_auto_attention(5, ck_int8_att, 11520, 0.8, None, skip, cpu_dev, 0.5, cache)
            self.assertIs(r_cpu, ck_int8_att)
            r_mask = sp._resolve_auto_attention(5, ck_int8_att, 11520, 0.8, torch.ones(1, 1), skip, cuda_dev, 0.5, cache)
            self.assertIs(r_mask, ck_int8_att)


if __name__ == "__main__":
    unittest.main()
