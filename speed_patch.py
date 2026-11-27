"""Beyond-upstream speed patcher for Ming-Image NextDiT."""

from __future__ import annotations

import functools
import weakref
from dataclasses import dataclass, field
from typing import Any

import torch

import comfy.ldm.common_dit
import comfy.model_management
import comfy.ops
import comfy.patcher_extension
import comfy.utils
from comfy.ldm.lumina.model import apply_gate, clamp_fp16, modulate, pad_zimage, pos_ids_x
from comfy.ldm.modules.attention import (
    AttentionTensorContainer,
    ComfyAttention,
    attention_comfy_kitchen_int8,
    attention_comfy_kitchen_sol,
    optimized_attention_masked,
)
from comfy.quant_ops import QuantizedTensor

try:
    import comfy_kitchen as _ck
except ImportError:
    _ck = None

try:
    import comfy.model_prefetch as _model_prefetch
except ImportError:
    _model_prefetch = None


def _drain_prefetch_queue(prefetch_queue, device):
    if prefetch_queue is not None and len(prefetch_queue) >= 2:
        if len(prefetch_queue) > 2:
            del prefetch_queue[1:-1]
        _model_prefetch.prefetch_queue_pop(prefetch_queue, device, None)


def parse_skip_layers(spec: str) -> set[int]:
    result = set()
    if not spec:
        return result
    for part in spec.replace(";", ",").split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            result.update(range(min(lo, hi), max(lo, hi) + 1))
        else:
            result.add(int(token))
    return result


def _make_override_attention(method: str, device: torch.device, tau: float = 0.5):
    if _ck is None or device.type != "cuda":
        return None
    if method == "comfy_kitchen_sol":
        if hasattr(_ck, "sol_attn_is_available") and _ck.sol_attn_is_available(device):
            att = ComfyAttention()
            att.method = "comfy_kitchen_sol"
            att.function = functools.partial(attention_comfy_kitchen_sol, tau=tau)
            return att
        return None
    if method == "comfy_kitchen_int8":
        if hasattr(_ck, "int8_attention_is_available") and _ck.int8_attention_is_available(device):
            att = ComfyAttention()
            att.method = "comfy_kitchen_int8"
            att.function = attention_comfy_kitchen_int8
            return att
        return None
    return None


_AUTO_SOL_MIN_TOKENS = 5632       # sequence-length crossover where sol_attn beats dense ck_int8
_AUTO_SOL_SDPA_MIN_TOKENS = 3584  # crossover where sol_attn beats BF16 SDPA on non-int8 checkpoints
_AUTO_SOL_HIGH_TOKENS = 10240     # multi-ref edit / 2K+ regime: bump tau to max(sol_tau, 0.75)
_AUTO_DENSE_FINAL_SIGMA = 0.25    # protect final ~2-3 detail/typography steps with dense attention


def _resolve_auto_attention(
    layer_idx: int,
    layer_att,
    seq_len: int,
    sigma_val: float,
    mask: torch.Tensor | None,
    skip_layers: set[int],
    device: torch.device,
    sol_tau: float,
    cache: dict,
    *,
    is_noise_refiner: bool = False,
):
    """Select the fastest safe attention backend per step/layer for attention_mode='auto'."""
    if device.type != "cuda" or mask is not None:
        return layer_att

    if is_noise_refiner:
        if seq_len < _AUTO_SOL_MIN_TOKENS:
            return layer_att
        key = ("int8", device)
        if key not in cache:
            cache[key] = _make_override_attention("comfy_kitchen_int8", device)
        return cache[key] or layer_att

    if layer_idx in skip_layers:
        return layer_att

    if 0.0 <= sigma_val <= _AUTO_DENSE_FINAL_SIGMA:
        return layer_att

    has_ck_int8 = getattr(layer_att, "method", None) == "comfy_kitchen_int8"
    min_tokens = _AUTO_SOL_MIN_TOKENS if has_ck_int8 else _AUTO_SOL_SDPA_MIN_TOKENS
    if seq_len < min_tokens:
        return layer_att

    tau = max(sol_tau, 0.75) if seq_len >= _AUTO_SOL_HIGH_TOKENS else sol_tau
    key = ("sol", tau, device)
    if key not in cache:
        cache[key] = _make_override_attention("comfy_kitchen_sol", device, tau=tau)
    return cache[key] or layer_att


def _resolve_layer_attention(
    layer_idx: int,
    layer_att,
    attention_mode: str,
    skip_layers: set[int],
    device: torch.device,
    sol_tau: float,
    cache: dict,
    *,
    seq_len: int = 0,
    sigma_val: float = -1.0,
    mask: torch.Tensor | None = None,
):
    if attention_mode == "checkpoint":
        return layer_att
    if attention_mode == "auto":
        return _resolve_auto_attention(
            layer_idx,
            layer_att,
            seq_len,
            sigma_val,
            mask,
            skip_layers,
            device,
            sol_tau,
            cache,
        )
    if attention_mode == "sdpa":
        return None
    if attention_mode == "sol_balanced":
        if layer_idx in skip_layers:
            return layer_att
        key = ("sol", sol_tau, device)
        if key not in cache:
            cache[key] = _make_override_attention("comfy_kitchen_sol", device, tau=sol_tau)
        return cache[key] or layer_att
    if attention_mode == "sol_fast":
        if layer_idx in {16, 17, 18}:
            return layer_att
        tau = max(sol_tau, 1.0)
        key = ("sol", tau, device)
        if key not in cache:
            cache[key] = _make_override_attention("comfy_kitchen_sol", device, tau=tau)
        return cache[key] or layer_att
    if attention_mode == "sol_all":
        key = ("sol", sol_tau, device)
        if key not in cache:
            cache[key] = _make_override_attention("comfy_kitchen_sol", device, tau=sol_tau)
        return cache[key] or layer_att
    if attention_mode == "ck_int8_all":
        if layer_idx in skip_layers:
            return None
        key = ("int8", device)
        if key not in cache:
            cache[key] = _make_override_attention("comfy_kitchen_int8", device)
        return cache[key] or layer_att
    return layer_att


def _can_fuse_rms_mod_qkv(block, x: torch.Tensor, timestep_zero_index) -> bool:
    if timestep_zero_index is not None or not block.modulation:
        return False
    if x.shape[0] != 1 or x.device.type != "cuda" or comfy.model_management.in_training:
        return False
    if not hasattr(comfy.ops, "linear_input_act"):
        return False
    qkv = block.attention.qkv
    weight = getattr(qkv, "weight", None)
    if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout":
        return False
    if getattr(qkv, "_full_precision_mm", False) or getattr(qkv, "comfy_force_forward", False) or getattr(qkv, "comfy_force_cast_weights", False):
        return False
    if len(getattr(qkv, "weight_function", ())) > 0 or len(getattr(qkv, "bias_function", ())) > 0:
        return False
    norm1 = block.attention_norm1
    if (
        getattr(norm1, "comfy_force_forward", False)
        or getattr(norm1, "comfy_force_cast_weights", False)
        or len(getattr(norm1, "weight_function", ())) > 0
        or getattr(norm1, "weight_lowvram_function", None) is not None
    ):
        return False
    return True


def _can_fuse_rms_mod_ffn(block, x: torch.Tensor, timestep_zero_index) -> bool:
    if timestep_zero_index is not None or not block.modulation:
        return False
    if x.shape[0] != 1 or x.device.type != "cuda" or comfy.model_management.in_training:
        return False
    if not hasattr(comfy.ops, "linear_input_act"):
        return False
    ff = getattr(block, "feed_forward", None)
    if ff is None or getattr(ff, "comfy_force_forward", False):
        return False
    for proj in (getattr(ff, "w1", None), getattr(ff, "w3", None)):
        if proj is None:
            return False
        weight = getattr(proj, "weight", None)
        if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout":
            return False
        if (
            getattr(proj, "_full_precision_mm", False)
            or getattr(proj, "comfy_force_forward", False)
            or getattr(proj, "comfy_force_cast_weights", False)
            or len(getattr(proj, "weight_function", ())) > 0
            or len(getattr(proj, "bias_function", ())) > 0
        ):
            return False
    norm1 = getattr(block, "ffn_norm1", None)
    if norm1 is None or (
        getattr(norm1, "comfy_force_forward", False)
        or getattr(norm1, "comfy_force_cast_weights", False)
        or len(getattr(norm1, "weight_function", ())) > 0
        or getattr(norm1, "weight_lowvram_function", None) is not None
    ):
        return False
    return True


_SPEED_PATCH_KEY = "ming_native_speed_patch"


def _cond_modules_patch_signature(dit) -> tuple:
    """Fingerprint LoRA/weight-patch state on modules whose outputs are cached in _cond_cache."""
    sig = []
    for attr in ("cap_embedder", "context_refiner", "x_embedder"):
        root = getattr(dit, attr, None)
        if root is None:
            continue
        for module in root.modules():
            weight = getattr(module, "weight", None)
            bias = getattr(module, "bias", None)
            if weight is None and bias is None:
                continue
            sig.append(
                (
                    id(weight),
                    tuple(id(fn) for fn in getattr(module, "weight_function", ())),
                    id(getattr(module, "weight_lowvram_function", None)),
                    id(bias),
                    tuple(id(fn) for fn in getattr(module, "bias_function", ())),
                    getattr(module, "comfy_force_forward", False),
                    getattr(module, "comfy_force_cast_weights", False),
                )
            )
    return tuple(sig)


def _run_joint_block(
    block,
    x: torch.Tensor,
    x_mask: torch.Tensor | None,
    freqs_cis: torch.Tensor,
    adaln_input: torch.Tensor | None,
    timestep_zero_index=None,
    transformer_options: dict | None = None,
    fuse_rms_mod_qkv: bool = True,
    preferred_attention=None,
    override_attention: bool = False,
    query_slice: tuple[int, int] | None = None,
) -> torch.Tensor:
    if transformer_options is None:
        transformer_options = {}

    use_fused_qkv = fuse_rms_mod_qkv and _can_fuse_rms_mod_qkv(block, x, timestep_zero_index)
    use_fused_ffn = fuse_rms_mod_qkv and _can_fuse_rms_mod_ffn(block, x, timestep_zero_index)
    if not use_fused_qkv and not use_fused_ffn and not override_attention and query_slice is None:
        return block(
            x,
            x_mask,
            freqs_cis,
            adaln_input,
            timestep_zero_index=timestep_zero_index,
            transformer_options=transformer_options,
        )

    attn = block.attention
    pref_att = preferred_attention if override_attention else getattr(attn, "comfy_attention", None)
    if query_slice is not None and pref_att is not None and getattr(pref_att, "method", None) == "comfy_kitchen_sol":
        # Asymmetric Q < KV lengths (final-layer target-only pruning) are unsupported by sol_attn;
        # comfy_kitchen_int8 natively supports unequal non-causal Q/K sequence lengths.
        pref_att = None

    def _run_attention_from_qkv(qkv_out: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = qkv_out.shape
        xq, xk, xv = torch.split(
            qkv_out,
            [
                attn.n_local_heads * attn.head_dim,
                attn.n_local_kv_heads * attn.head_dim,
                attn.n_local_kv_heads * attn.head_dim,
            ],
            dim=-1,
        )
        if query_slice is not None:
            q0, q1 = query_slice
            xq = xq[:, q0:q1]
            q_len = q1 - q0
            freqs_q = freqs_cis[:, q0:q1]
        else:
            q_len = seqlen
            freqs_q = freqs_cis
        xq = xq.view(bsz, q_len, attn.n_local_heads, attn.head_dim)
        xk = xk.view(bsz, seqlen, attn.n_local_kv_heads, attn.head_dim)
        xv = xv.view(bsz, seqlen, attn.n_local_kv_heads, attn.head_dim)

        if attn.qk_norm and not comfy.model_management.in_training and _ck is not None:
            q_scale, _, q_offload = comfy.ops.cast_bias_weight(attn.q_norm, xq, offloadable=True)
            k_scale, _, k_offload = comfy.ops.cast_bias_weight(attn.k_norm, xk, offloadable=True)
            epsilon = attn.q_norm.eps if attn.q_norm.eps is not None else torch.finfo(torch.float32).eps
            use_inplace = (
                not torch.is_grad_enabled()
                and not xq.requires_grad
                and not xk.requires_grad
                and not freqs_q.requires_grad
                and not freqs_cis.requires_grad
            )
            q_s = q_scale.detach() if use_inplace and q_scale.requires_grad else q_scale
            k_s = k_scale.detach() if use_inplace and k_scale.requires_grad else k_scale
            try:
                if query_slice is None and attn.n_local_heads == attn.n_local_kv_heads:
                    if use_inplace and hasattr(_ck, "rms_rope_"):
                        xq, xk = _ck.rms_rope_(xq, xk, freqs_cis, q_s, k_s, epsilon)
                    else:
                        xq, xk = _ck.rms_rope(xq, xk, freqs_cis, q_scale, k_scale, epsilon)
                else:
                    if use_inplace and hasattr(_ck, "rms_rope1_"):
                        xq = _ck.rms_rope1_(xq, freqs_q, q_s, epsilon)
                        xk = _ck.rms_rope1_(xk, freqs_cis, k_s, epsilon)
                    else:
                        xq = _ck.rms_rope1(xq, freqs_q, q_scale, epsilon)
                        xk = _ck.rms_rope1(xk, freqs_cis, k_scale, epsilon)
            finally:
                comfy.ops.uncast_bias_weight(attn.q_norm, q_scale, None, q_offload)
                comfy.ops.uncast_bias_weight(attn.k_norm, k_scale, None, k_offload)
        else:
            from comfy.ldm.flux.math import apply_rope, apply_rope1

            xq = attn.q_norm(xq)
            xk = attn.k_norm(xk)
            if query_slice is None:
                xq, xk = apply_rope(xq, xk, freqs_cis)
            else:
                xq = apply_rope1(xq, freqs_q)
                xk = apply_rope1(xk, freqs_cis)

        n_rep = attn.n_local_heads // attn.n_local_kv_heads
        if n_rep > 1:
            xk = xk.unsqueeze(3).repeat(1, 1, 1, n_rep, 1).flatten(2, 3)
            xv = xv.unsqueeze(3).repeat(1, 1, 1, n_rep, 1).flatten(2, 3)
        xq = AttentionTensorContainer(xq.movedim(1, 2))
        xk = AttentionTensorContainer(xk.movedim(1, 2))
        xv = AttentionTensorContainer(xv.movedim(1, 2))
        output = optimized_attention_masked(
            xq,
            xk,
            xv,
            attn.n_local_heads,
            x_mask,
            skip_reshape=True,
            transformer_options=transformer_options,
            preferred_attention=pref_att,
        )
        return attn.out(output)

    x_out = x[:, query_slice[0]:query_slice[1]] if query_slice is not None else x

    if block.modulation:
        assert adaln_input is not None
        scale_msa, gate_msa, scale_mlp, gate_mlp = block.adaLN_modulation(adaln_input).chunk(4, dim=1)
        if use_fused_qkv:
            with comfy.ops.CastBiasWeightContext(block.attention_norm1, x, offloadable=True) as (norm_w, _):
                w_eff = (norm_w * (1.0 + scale_msa.squeeze(0))).to(x.dtype)
            eps = block.attention_norm1.eps if block.attention_norm1.eps is not None else 1e-5
            qkv_out = comfy.ops.linear_input_act(attn.qkv, x, "rms_norm", w_eff, eps)
            attn_out = _run_attention_from_qkv(qkv_out)
        else:
            h_attn = modulate(block.attention_norm1(x), scale_msa, timestep_zero_index=timestep_zero_index)
            attn_out = _run_attention_from_qkv(attn.qkv(h_attn))
        x_out = x_out + apply_gate(
            gate_msa.unsqueeze(1).tanh(),
            block.attention_norm2(clamp_fp16(attn_out)),
            timestep_zero_index=timestep_zero_index,
        )
        if use_fused_ffn:
            with comfy.ops.CastBiasWeightContext(block.ffn_norm1, x_out, offloadable=True) as (ffn_norm_w, _):
                w_eff_mlp = (ffn_norm_w * (1.0 + scale_mlp.squeeze(0))).to(x_out.dtype)
            ffn_eps = block.ffn_norm1.eps if block.ffn_norm1.eps is not None else 1e-5
            ff = block.feed_forward
            x1 = comfy.ops.linear_input_act(ff.w1, x_out, "rms_norm", w_eff_mlp, ffn_eps)
            x3 = comfy.ops.linear_input_act(ff.w3, x_out, "rms_norm", w_eff_mlp, ffn_eps)
            ff_out = ff.w2(ff._forward_silu_gating(x1, x3))
        else:
            ff_out = block.feed_forward(
                modulate(block.ffn_norm1(x_out), scale_mlp, timestep_zero_index=timestep_zero_index)
            )
        x_out = x_out + apply_gate(
            gate_mlp.unsqueeze(1).tanh(),
            block.ffn_norm2(clamp_fp16(ff_out)),
            timestep_zero_index=timestep_zero_index,
        )
        return x_out

    attn_out = _run_attention_from_qkv(attn.qkv(block.attention_norm1(x)))
    x_out = x_out + block.attention_norm2(clamp_fp16(attn_out))
    x_out = x_out + block.ffn_norm2(block.feed_forward(block.ffn_norm1(x_out)))
    return x_out


def _tensor_matches(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is b
    if a is b:
        return True
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    return bool(torch.equal(a, b))


def _list_matches(la: list[torch.Tensor], lb: list[torch.Tensor]) -> bool:
    if len(la) != len(lb):
        return False
    return all(_tensor_matches(a, b) for a, b in zip(la, lb))


def _make_tensor_tag(t: torch.Tensor | None):
    if t is None:
        return None
    ver = None if t.is_inference() else t._version
    return (weakref.ref(t), ver)


def _tensor_matches_fast(tag, saved: torch.Tensor | None, cur: torch.Tensor | None) -> bool:
    if cur is None or saved is None:
        return cur is saved
    if tag is not None:
        ref, ver = tag
        if ref() is cur and (ver is None or (not cur.is_inference() and cur._version == ver)):
            return True
    return _tensor_matches(saved, cur)


def _list_matches_fast(tags: list, saved: list[torch.Tensor], cur: list[torch.Tensor]) -> bool:
    if len(saved) != len(cur):
        return False
    return all(_tensor_matches_fast(tg, a, b) for tg, a, b in zip(tags, saved, cur))


@dataclass
class _StaticCondEntry:
    shape_key: tuple
    cap_tag: Any
    direct_tag: Any
    refs_tags: list[Any]
    cap_in: torch.Tensor
    direct_in: torch.Tensor | None
    refs_in: list[torch.Tensor]
    cap_feats_refined: torch.Tensor
    cap_freqs_cis: torch.Tensor
    fc_x: torch.Tensor
    ref_embeds: torch.Tensor | None
    img_len: int
    cap_len: int


@dataclass
class _FBCacheState:
    last_sigma: float = -1.0
    step_index: int = 0
    consecutive_skips: int = 0
    shape_key: tuple = ()
    prev_l0_delta: torch.Tensor | None = None
    tail_residual: torch.Tensor | None = None
    hits: int = 0

    def reset(self):
        self.last_sigma = -1.0
        self.step_index = 0
        self.consecutive_skips = 0
        self.shape_key = ()
        self.prev_l0_delta = None
        self.tail_residual = None


@dataclass
class MingSpeedConfig:
    vbar_prefetch: bool = True
    cache_static_cond: bool = True
    fuse_rms_mod_qkv: bool = True
    attention_mode: str = "checkpoint"
    sol_tau: float = 0.5
    skip_layers: set[int] = field(default_factory=lambda: {0, 1, 16, 17, 18, 28, 29})
    fbcache_threshold: float = 0.0
    max_consecutive_skips: int = 1


class MingDiTSpeedRunner:
    """Per-patched-model runner holding bounded static conditioning & FBCache state."""

    def __init__(self, config: MingSpeedConfig):
        self.config = config
        self._cond_cache: list[_StaticCondEntry] = []
        self._fb_state = _FBCacheState()
        self._attn_cache: dict = {}
        self._patch_state_key: tuple = ()
        self.stats = {"cond_cache_hits": 0, "cond_cache_misses": 0, "fbcache_hits": 0}

    def clear_caches(self):
        self._cond_cache.clear()
        self._fb_state.reset()
        self._attn_cache.clear()

    def sync_patch_state(self, model_patcher):
        """Invalidate caches whenever LoRA/weight patches or bypass injections change."""
        state = (
            getattr(model_patcher, "patches_uuid", None),
            tuple(sorted(getattr(model_patcher, "injections", {}).keys())),
            getattr(model_patcher, "is_injected", False),
        )
        if state != self._patch_state_key:
            self.clear_caches()
            self._patch_state_key = state

    def _lookup_static_cond(
        self,
        shape_key: tuple,
        cap_feats: torch.Tensor,
        direct_context: torch.Tensor | None,
        ref_frames: list[torch.Tensor],
    ) -> _StaticCondEntry | None:
        for i, entry in enumerate(self._cond_cache):
            if (
                entry.shape_key == shape_key
                and _tensor_matches_fast(entry.cap_tag, entry.cap_in, cap_feats)
                and _tensor_matches_fast(entry.direct_tag, entry.direct_in, direct_context)
                and _list_matches_fast(entry.refs_tags, entry.refs_in, ref_frames)
            ):
                if i != 0:
                    self._cond_cache.insert(0, self._cond_cache.pop(i))
                return entry
        return None

    def _store_static_cond(self, entry: _StaticCondEntry):
        self._cond_cache.insert(0, entry)
        if len(self._cond_cache) > 2:
            self._cond_cache.pop()

    def _patchify_and_embed_cached(
        self,
        dit,
        x: torch.Tensor,
        cap_feats: torch.Tensor,
        cap_mask: torch.Tensor | None,
        adaln_input: torch.Tensor,
        direct_context: torch.Tensor | None,
        ref_frames: list[torch.Tensor],
        transformer_options: dict,
        shared_prefetch_queue=None,
    ):
        bsz = x.shape[0]
        orig_x = x
        H, W = x.shape[-2], x.shape[-1]
        img_sizes = [(H, W)] * bsz
        pH = pW = dit.patch_size
        x_5d = x.unsqueeze(2) if x.ndim == 4 else x
        B, C, F, _, _ = x_5d.shape
        device = x.device
        rope_opts = transformer_options.get("rope_options", None)
        rope_key = tuple(sorted(rope_opts.items())) if isinstance(rope_opts, dict) else None
        ref_shapes = tuple(tuple(r.shape) for r in ref_frames)
        cond_patch_sig = _cond_modules_patch_signature(dit)
        shape_key = (
            B,
            C,
            F,
            H,
            W,
            x.dtype,
            device,
            rope_key,
            ref_shapes,
            dit.pad_tokens_multiple,
            getattr(dit, "masked_pad_multiple", None),
            self._patch_state_key,
            cond_patch_sig,
        )

        entry = self._lookup_static_cond(shape_key, cap_feats, direct_context, ref_frames)
        if entry is not None:
            self.stats["cond_cache_hits"] += 1
            cap_refined = entry.cap_feats_refined
            cap_freqs_cis = entry.cap_freqs_cis
            fc_x = entry.fc_x
            ref_embeds = entry.ref_embeds
            img_len = entry.img_len
        else:
            self.stats["cond_cache_misses"] += 1
            # 1. Embed and refine caption + direct_context once per prompt.
            cap_embeds, cap_fc_tuple, cap_feats_len = dit.embed_cap(
                cap_feats, offset=0, bsz=1, device=device, dtype=x.dtype, cap_extra=direct_context
            )
            cap_e = comfy.utils.repeat_to_batch_size(cap_embeds[0], bsz)
            cap_freqs_cis = cap_fc_tuple[0]
            cap_feats_len = cap_embeds[0].shape[1]
            masked_pad = getattr(dit, "masked_pad_multiple", None)
            if masked_pad is not None:
                cap_feats_len = -(-cap_feats_len // masked_pad) * masked_pad

            ctx_prefetch = None
            if self.config.vbar_prefetch and _model_prefetch is not None and len(dit.context_refiner) > 0:
                ctx_opts = dict(transformer_options)
                ctx_opts["prefetch_dynamic_vbars"] = True
                ctx_prefetch = _model_prefetch.make_prefetch_queue(list(dit.context_refiner), device, ctx_opts)
            try:
                for layer in dit.context_refiner:
                    if ctx_prefetch is not None:
                        _model_prefetch.prefetch_queue_pop(ctx_prefetch, device, layer, cap_e.dtype)
                    cap_e = layer(cap_e, None, cap_freqs_cis, transformer_options=transformer_options)
            finally:
                _drain_prefetch_queue(ctx_prefetch, device)
            cap_refined = cap_e

            # 2. Compute image + ref_frames RoPE once, and embed ref_frames once.
            x_pos_ids = torch.cat(
                [pos_ids_x(cap_feats_len + 1 + f, H // pH, W // pW, 1, device, transformer_options=transformer_options) for f in range(F)],
                dim=1,
            )
            ref_embed_parts = []
            for f, ref in enumerate(ref_frames):
                ref_p = comfy.ldm.common_dit.pad_to_patch_size(ref, (pH, pW))
                rH, rW = ref_p.shape[-2], ref_p.shape[-1]
                ref_tok = dit.x_embedder(
                    ref_p.view(ref_p.shape[0], C, rH // pH, pH, rW // pW, pW)
                    .permute(0, 2, 4, 3, 5, 1)
                    .flatten(3)
                    .flatten(1, 2)
                )
                ref_embed_parts.append(comfy.utils.repeat_to_batch_size(ref_tok, B))
                x_pos_ids = torch.cat(
                    (x_pos_ids, pos_ids_x(cap_feats_len + 1 + F + f, rH // pH, rW // pW, 1, device, transformer_options=transformer_options)),
                    dim=1,
                )
            ref_embeds = torch.cat(ref_embed_parts, dim=1) if ref_embed_parts else None

            target_tokens = F * (H // pH) * (W // pW)
            total_x_tokens = target_tokens + (ref_embeds.shape[1] if ref_embeds is not None else 0)
            if dit.pad_tokens_multiple is not None:
                pad_extra = (-total_x_tokens) % dit.pad_tokens_multiple
                if pad_extra > 0:
                    x_pos_ids = torch.nn.functional.pad(x_pos_ids, (0, 0, 0, pad_extra))
                img_len = total_x_tokens + pad_extra
            else:
                img_len = total_x_tokens
            fc_x = dit.rope_embedder(x_pos_ids).movedim(1, 2)

            self._store_static_cond(
                _StaticCondEntry(
                    shape_key=shape_key,
                    cap_tag=_make_tensor_tag(cap_feats),
                    direct_tag=_make_tensor_tag(direct_context),
                    refs_tags=[_make_tensor_tag(r) for r in ref_frames],
                    cap_in=cap_feats.detach().clone(),
                    direct_in=direct_context.detach().clone() if direct_context is not None else None,
                    refs_in=[r.detach().clone() for r in ref_frames],
                    cap_feats_refined=cap_refined,
                    cap_freqs_cis=cap_freqs_cis,
                    fc_x=fc_x,
                    ref_embeds=ref_embeds,
                    img_len=img_len,
                    cap_len=cap_refined.shape[1],
                )
            )

        # 3. Embed noisy target latents (changes every step).
        x_emb = dit.x_embedder(
            x_5d.view(B, C, F, H // pH, pH, W // pW, pW).permute(0, 2, 3, 5, 4, 6, 1).flatten(4).flatten(1, 3)
        )
        if ref_embeds is not None:
            x_emb = torch.cat((x_emb, ref_embeds), dim=1)
        if dit.pad_tokens_multiple is not None:
            x_emb, _ = pad_zimage(x_emb, dit.x_pad_token, dit.pad_tokens_multiple)

        patches = transformer_options.get("patches", {})
        x_input = x_emb
        own_nr_prefetch = False
        nr_prefetch = shared_prefetch_queue
        if nr_prefetch is None and self.config.vbar_prefetch and _model_prefetch is not None and len(dit.noise_refiner) > 0:
            nr_opts = dict(transformer_options)
            nr_opts["prefetch_dynamic_vbars"] = True
            nr_prefetch = _model_prefetch.make_prefetch_queue(list(dit.noise_refiner), device, nr_opts)
            own_nr_prefetch = True
        try:
            for i, layer in enumerate(dit.noise_refiner):
                if nr_prefetch is not None:
                    _model_prefetch.prefetch_queue_pop(nr_prefetch, device, layer, x_emb.dtype)
                nr_att = None
                nr_override = False
                if self.config.attention_mode == "auto":
                    layer_att = getattr(layer.attention, "comfy_attention", None)
                    nr_att = _resolve_auto_attention(
                        i,
                        layer_att,
                        x_emb.shape[1],
                        -1.0,
                        None,
                        self.config.skip_layers,
                        device,
                        self.config.sol_tau,
                        self._attn_cache,
                        is_noise_refiner=True,
                    )
                    nr_override = nr_att is not layer_att
                x_emb = _run_joint_block(
                    layer,
                    x_emb,
                    None,
                    fc_x,
                    adaln_input,
                    timestep_zero_index=None,
                    transformer_options=transformer_options,
                    fuse_rms_mod_qkv=self.config.fuse_rms_mod_qkv,
                    preferred_attention=nr_att,
                    override_attention=nr_override,
                )
                if "noise_refiner" in patches:
                    for p in patches["noise_refiner"]:
                        out = p(
                            {
                                "img": x_emb,
                                "img_input": x_input,
                                "txt": cap_refined,
                                "pe": fc_x,
                                "vec": adaln_input,
                                "x": orig_x,
                                "block_index": i,
                                "transformer_options": transformer_options,
                                "block_type": "noise_refiner",
                            }
                        )
                        if "img" in out:
                            x_emb = out["img"]
        finally:
            if own_nr_prefetch:
                _drain_prefetch_queue(nr_prefetch, device)

        padded_full_embed = torch.cat((cap_refined, x_emb), dim=1)
        l_effective_cap_len = [padded_full_embed.shape[1] - img_len] * bsz
        full_freqs_cis = torch.cat((cap_freqs_cis, fc_x), dim=1)
        return padded_full_embed, None, img_sizes, l_effective_cap_len, full_freqs_cis, None

    def __call__(
        self,
        executor,
        x,
        timesteps,
        context,
        num_tokens,
        attention_mask=None,
        ref_latents=[],
        ref_contexts=[],
        siglip_feats=[],
        direct_context=None,
        ref_frames=[],
        transformer_options={},
        **kwargs,
    ):
        dit = executor.class_obj
        # Fall back transparently for non-Ming / omni / pixel-space models.
        if len(ref_latents) > 0 or getattr(dit, "dec_net", None) is not None or not hasattr(dit, "layers"):
            return executor(
                x,
                timesteps,
                context,
                num_tokens,
                attention_mask=attention_mask,
                ref_latents=ref_latents,
                ref_contexts=ref_contexts,
                siglip_feats=siglip_feats,
                direct_context=direct_context,
                ref_frames=ref_frames,
                transformer_options=transformer_options,
                **kwargs,
            )

        t = 1.0 - timesteps
        cap_feats = context
        cap_mask = attention_mask
        frames = x.shape[2] if x.ndim == 5 else None
        h, w = x.shape[-2], x.shape[-1]
        x = comfy.ldm.common_dit.pad_to_patch_size(
            x, (1, dit.patch_size, dit.patch_size) if frames else (dit.patch_size, dit.patch_size)
        )
        t_emb = dit.t_embedder(t * dit.time_scale, dtype=x.dtype)
        adaln_input = t_emb

        if getattr(dit, "clip_text_pooled_proj", None) is not None:
            pooled = kwargs.get("clip_text_pooled", None)
            if pooled is not None:
                pooled = dit.clip_text_pooled_proj(pooled)
            else:
                pooled = torch.zeros((x.shape[0], dit.clip_text_dim), device=x.device, dtype=x.dtype)
            adaln_input = dit.time_text_embed(torch.cat((t_emb, pooled), dim=-1))

        patches = transformer_options.get("patches", {})
        x_is_tensor = isinstance(x, torch.Tensor)
        can_cache_cond = (
            self.config.cache_static_cond
            and not comfy.model_management.in_training
            and cap_feats is not None
            and "context_refiner" not in patches
        )

        # Build one continuous VBAR lookahead queue spanning noise_refiner -> layers -> final_layer
        # when static cond caching is active, avoiding a cold PCIe stall before layers[0] on every step.
        # Note: we intentionally omit aimdo malloc_graph recording here because custom attention
        # backends (e.g. sol_attn) and optional FBCache state allocate outside strict per-block scopes.
        prefetch_queue = None
        prefetch_device = x.device
        if can_cache_cond and self.config.vbar_prefetch and _model_prefetch is not None:
            prefetch_opts = dict(transformer_options)
            prefetch_opts["prefetch_dynamic_vbars"] = True
            units = list(dit.noise_refiner) + list(dit.layers) + [dit.final_layer]
            prefetch_queue = _model_prefetch.make_prefetch_queue(units, prefetch_device, prefetch_opts)

        try:
            if can_cache_cond:
                img, mask, img_size, cap_size, freqs_cis, timestep_zero_index = self._patchify_and_embed_cached(
                    dit,
                    x,
                    cap_feats,
                    cap_mask,
                    adaln_input,
                    direct_context,
                    ref_frames,
                    transformer_options,
                    shared_prefetch_queue=prefetch_queue,
                )
            else:
                img, mask, img_size, cap_size, freqs_cis, timestep_zero_index = dit.patchify_and_embed(
                    x,
                    cap_feats,
                    cap_mask,
                    adaln_input,
                    num_tokens,
                    ref_latents=ref_latents,
                    ref_contexts=ref_contexts,
                    siglip_feats=siglip_feats,
                    direct_context=direct_context,
                    ref_frames=ref_frames,
                    transformer_options=transformer_options,
                )
                if self.config.vbar_prefetch and _model_prefetch is not None:
                    prefetch_opts = dict(transformer_options)
                    prefetch_opts["prefetch_dynamic_vbars"] = True
                    prefetch_device = img.device
                    units = list(dit.layers) + [dit.final_layer]
                    prefetch_queue = _model_prefetch.make_prefetch_queue(units, prefetch_device, prefetch_opts)
            freqs_cis = freqs_cis.to(img.device)

            transformer_options["total_blocks"] = len(dit.layers)
            transformer_options["block_type"] = "double"
            img_input = img

            # Determine FBCache eligibility and whether auto attention needs sigma (avoiding GPU sync on short T2I).
            use_fbcache = (
                self.config.fbcache_threshold > 0.0
                and img.shape[0] == 1
                and "double_block" not in patches
                and len(dit.layers) >= 4
                and not comfy.model_management.in_training
            )
            seq_len = img.shape[1]
            auto_needs_sigma = False
            if self.config.attention_mode == "auto" and img.device.type == "cuda" and mask is None:
                if seq_len >= _AUTO_SOL_MIN_TOKENS:
                    auto_needs_sigma = True
                elif seq_len >= _AUTO_SOL_SDPA_MIN_TOKENS and len(dit.layers) > 0:
                    probe_att = getattr(dit.layers[0].attention, "comfy_attention", None)
                    auto_needs_sigma = getattr(probe_att, "method", None) != "comfy_kitchen_int8"
            sigma_val = float(timesteps.reshape(-1)[0].item()) if (use_fbcache or auto_needs_sigma) else -1.0
            fb_shape_key = (tuple(img.shape), img.dtype, img.device, cap_size[0], self._patch_state_key)
            if use_fbcache:
                if (
                    self._fb_state.shape_key != fb_shape_key
                    or (self._fb_state.last_sigma >= 0.0 and sigma_val >= self._fb_state.last_sigma - 1e-6)
                ):
                    self._fb_state.reset()
                    self._fb_state.shape_key = fb_shape_key
                self._fb_state.last_sigma = sigma_val

            # Lossless target-only tail pruning: unpatchify only reads target_tokens, discarding cap + ref_frames.
            tail_slice: tuple[int, int] | None = None
            if (
                timestep_zero_index is None
                and mask is None
                and "double_block" not in patches
                and len(dit.layers) >= 1
                and len(set(cap_size)) == 1
                and len(set(img_size)) == 1
            ):
                t_start = cap_size[0]
                h_img, w_img = img_size[0]
                p_h = p_w = dit.patch_size
                target_tokens = (frames or 1) * (h_img // p_h) * (w_img // p_w)
                t_end = t_start + target_tokens
                if 0 <= t_start < t_end <= img.shape[1] and (t_start > 0 or t_end < img.shape[1]):
                    tail_slice = (t_start, t_end)

            override_attn = self.config.attention_mode != "checkpoint"
            skipped_tail = False
            pruned_output = False
            l0_before = (img[:, tail_slice[0]:tail_slice[1]] if tail_slice is not None else img) if use_fbcache else None
            l0_after = None
            last_idx = len(dit.layers) - 1

            for i, layer in enumerate(dit.layers):
                transformer_options["block_index"] = i
                if prefetch_queue is not None:
                    _model_prefetch.prefetch_queue_pop(prefetch_queue, img.device, layer, img.dtype)
                layer_att = getattr(layer.attention, "comfy_attention", None)
                pref_att = _resolve_layer_attention(
                    i,
                    layer_att,
                    self.config.attention_mode,
                    self.config.skip_layers,
                    img.device,
                    self.config.sol_tau,
                    self._attn_cache,
                    seq_len=seq_len,
                    sigma_val=sigma_val,
                    mask=mask,
                )
                layer_override = (pref_att is not layer_att) if self.config.attention_mode == "auto" else override_attn
                layer_q_slice = tail_slice if i == last_idx else None
                img = _run_joint_block(
                    layer,
                    img,
                    mask,
                    freqs_cis,
                    adaln_input,
                    timestep_zero_index=timestep_zero_index,
                    transformer_options=transformer_options,
                    fuse_rms_mod_qkv=self.config.fuse_rms_mod_qkv,
                    preferred_attention=pref_att,
                    override_attention=layer_override,
                    query_slice=layer_q_slice,
                )
                if layer_q_slice is not None:
                    pruned_output = True
                if "double_block" in patches:
                    for p in patches["double_block"]:
                        out = p(
                            {
                                "img": img[:, cap_size[0]:],
                                "img_input": img_input[:, cap_size[0]:],
                                "txt": img[:, :cap_size[0]],
                                "pe": freqs_cis[:, cap_size[0]:],
                                "vec": adaln_input,
                                "x": x,
                                "block_index": i,
                                "transformer_options": transformer_options,
                            }
                        )
                        if "img" in out:
                            img[:, cap_size[0]:] = out["img"]
                        if "txt" in out:
                            img[:, :cap_size[0]] = out["txt"]

                # First-Block Residual Cache check right after layers[0] (target tokens only in edit mode).
                if use_fbcache and i == 0:
                    l0_after = img[:, tail_slice[0]:tail_slice[1]] if tail_slice is not None else img
                    l0_delta = l0_after - l0_before
                    protected_step = self._fb_state.step_index < 2 or sigma_val <= 0.18
                    if (
                        not protected_step
                        and self._fb_state.prev_l0_delta is not None
                        and self._fb_state.tail_residual is not None
                        and self._fb_state.consecutive_skips < self.config.max_consecutive_skips
                    ):
                        rel_diff = (
                            (l0_delta - self._fb_state.prev_l0_delta).abs().mean()
                            / (self._fb_state.prev_l0_delta.abs().mean() + 1e-6)
                        ).item()
                        if rel_diff < self.config.fbcache_threshold:
                            img = l0_after + self._fb_state.tail_residual
                            pruned_output = tail_slice is not None
                            self._fb_state.consecutive_skips += 1
                            self._fb_state.hits += 1
                            self.stats["fbcache_hits"] += 1
                            skipped_tail = True
                            # Trim unpinned skipped layer entries so final_layer unpins layer_1 cleanly.
                            if prefetch_queue is not None and len(prefetch_queue) > 3:
                                del prefetch_queue[1:-2]
                            break
                    self._fb_state.prev_l0_delta = l0_delta.detach()

            if use_fbcache:
                if not skipped_tail and l0_after is not None:
                    self._fb_state.tail_residual = (img - l0_after).detach()
                    self._fb_state.consecutive_skips = 0
                self._fb_state.step_index += 1

            if prefetch_queue is not None:
                _model_prefetch.prefetch_queue_pop(prefetch_queue, img.device, dit.final_layer, img.dtype)
            if not pruned_output and tail_slice is not None:
                img = img[:, tail_slice[0]:tail_slice[1]]
                pruned_output = True
            img = dit.final_layer(img, adaln_input, timestep_zero_index=timestep_zero_index)
        finally:
            _drain_prefetch_queue(prefetch_queue, prefetch_device)

        unpatch_cap = [0] * len(cap_size) if pruned_output else cap_size
        img = dit.unpatchify(img, img_size, unpatch_cap, return_tensor=x_is_tensor, frames=frames)[..., :h, :w]
        return -img


def _attach_speed_runner(model_patcher, config: MingSpeedConfig) -> MingDiTSpeedRunner:
    """Attach an isolated MingDiTSpeedRunner and clone/pre-run/cleanup lifecycle hooks."""
    model_patcher.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _SPEED_PATCH_KEY)
    for cb_type in (
        comfy.patcher_extension.CallbacksMP.ON_CLONE,
        comfy.patcher_extension.CallbacksMP.ON_PRE_RUN,
        comfy.patcher_extension.CallbacksMP.ON_CLEANUP,
    ):
        model_patcher.remove_callbacks_with_key(cb_type, _SPEED_PATCH_KEY)

    runner = MingDiTSpeedRunner(config)
    model_patcher.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _SPEED_PATCH_KEY, runner)

    def _on_clone(_orig, cloned):
        _attach_speed_runner(cloned, config)

    def _on_pre_run(mp):
        runner.sync_patch_state(mp)

    def _on_cleanup(_mp):
        runner.clear_caches()

    model_patcher.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_CLONE, _SPEED_PATCH_KEY, _on_clone)
    model_patcher.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_PRE_RUN, _SPEED_PATCH_KEY, _on_pre_run)
    model_patcher.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, _SPEED_PATCH_KEY, _on_cleanup)
    return runner


def patch_ming_dit(
    model,
    vbar_prefetch: bool = True,
    cache_static_cond: bool = True,
    fuse_rms_mod_qkv: bool = True,
    attention_mode: str = "checkpoint",
    sol_tau: float = 0.5,
    skip_layers: str = "0,1,16,17,18,28,29",
    fbcache_threshold: float = 0.0,
):
    """Clone a ComfyUI ModelPatcher and attach non-destructive Ming-Image speed optimizations."""
    cloned = model.clone()
    config = MingSpeedConfig(
        vbar_prefetch=vbar_prefetch,
        cache_static_cond=cache_static_cond,
        fuse_rms_mod_qkv=fuse_rms_mod_qkv,
        attention_mode=attention_mode,
        sol_tau=sol_tau,
        skip_layers=parse_skip_layers(skip_layers),
        fbcache_threshold=fbcache_threshold,
    )
    _attach_speed_runner(cloned, config)
    return cloned
