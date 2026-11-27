"""Ling Mini text encoder with beyond-upstream quantized MoE and VBAR prefetch optimizations."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

import comfy.ops
from comfy import sd1_clip
from comfy.ldm.modules.attention import optimized_attention_for_device
from comfy.text_encoders.llama import MLP, RMSNorm, TransformerBlock, apply_rope, precompute_freqs_cis
from comfy.text_encoders import qwen_vl

try:
    from comfy.text_encoders.qwen35 import apply_partial_rope as _apply_partial_rope
except ImportError:
    _apply_partial_rope = None

try:
    import comfy.model_prefetch as _model_prefetch
except ImportError:
    _model_prefetch = None

from .quant_experts import ming_operations

IMAGE_PATCH_TOKEN = 157157
IMAGE_BLOCK = "<image><imagePatch></image>"


def moe_experts_forward(x, topk_idx, topk_weight, num_experts, gate_up_proj, down_proj, activation):
    num_tokens, top_k = topk_idx.shape
    flat_idx = topk_idx.reshape(-1)
    order = torch.argsort(flat_idx)
    counts = torch.bincount(flat_idx, minlength=num_experts).tolist()
    sorted_x = x[order // top_k]
    weights = topk_weight.reshape(-1)[order].unsqueeze(1)
    sorted_out = torch.empty_like(sorted_x)

    active = []
    start = 0
    for expert_idx, count in enumerate(counts):
        if count > 0:
            active.append((expert_idx, start, start + count))
            start += count
    active_ids = [item[0] for item in active]

    use_fused_swiglu = activation is comfy.ops._swiglu_eager and hasattr(down_proj, "expert_linear_swiglu")
    with gate_up_proj.bank_resident(x, active_experts=active_ids) as gate_up_bank, down_proj.bank_resident(x, active_experts=active_ids) as down_bank:
        if use_fused_swiglu:
            for expert_idx, s0, s1 in active:
                gu = gate_up_bank.expert_linear(sorted_x[s0:s1], expert_idx)
                sorted_out[s0:s1] = down_bank.expert_linear_swiglu(gu, expert_idx)
        else:
            for expert_idx, s0, s1 in active:
                gated = activation(gate_up_bank.expert_linear(sorted_x[s0:s1], expert_idx))
                sorted_out[s0:s1] = down_bank.expert_linear(gated, expert_idx)

    # Hoist FP32 routing weight scaling + cast out of the 256-expert loop (1 launch/layer vs ~250).
    sorted_out = (sorted_out.float() * weights).to(sorted_out.dtype)
    out = torch.empty_like(sorted_out)
    out[order] = sorted_out
    return out.view(num_tokens, top_k, -1).sum(dim=1)


def _run_mlp_fused(mlp, x, norm=None, residual=None, residual_scale=None):
    """Run llama.MLP with fused RMSNorm -> CombinedLinear(gate,up) -> SwiGLU -> down_proj (+ optional residual epilogue)."""
    if (
        hasattr(comfy.ops, "linear_input_act")
        and getattr(mlp, "merged_input_act", None) is not None
        and not getattr(mlp, "comfy_force_forward", False)
    ):
        gate_up = mlp.gate_up_proj if mlp.merged_mlp else mlp.combined_gate_up
        can_fuse_norm = (
            norm is not None
            and not getattr(norm, "comfy_force_forward", False)
            and not getattr(norm, "comfy_force_cast_weights", False)
            and len(getattr(norm, "weight_function", ())) == 0
            and getattr(norm, "weight_lowvram_function", None) is None
        )
        if can_fuse_norm:
            combined = comfy.ops.linear_input_act(gate_up, x, "rms_norm", norm.scale(), norm.eps)
        else:
            inp = norm(x) if norm is not None else x
            combined = comfy.ops.linear_input_act(gate_up, inp, None)
        if combined is not NotImplemented:
            if residual is not None and residual_scale is not None and x.device.type == "cuda":
                return comfy.ops.linear_input_act(
                    mlp.down_proj, combined, mlp.merged_input_act, residual=residual, residual_scale=residual_scale
                )
            out = comfy.ops.linear_input_act(mlp.down_proj, combined, mlp.merged_input_act)
            return residual + out if residual is not None else out

    out = mlp(x, norm=norm)
    return residual + out if residual is not None else out


@dataclass
class BailingMoeV2Config:
    vocab_size: int = 157184
    hidden_size: int = 2048
    intermediate_size: int = 5120
    moe_intermediate_size: int = 512
    num_hidden_layers: int = 20
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    rope_dim: int = 64
    rope_theta: float = 600000.0
    rms_norm_eps: float = 1e-6
    num_experts: int = 256
    num_experts_per_tok: int = 8
    n_group: int = 8
    topk_group: int = 4
    routed_scaling_factor: float = 2.5
    mlp_activation: str = "silu"


@dataclass
class MingConnectorConfig:
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    qkv_bias: bool = True
    rms_norm_add: bool = False
    mlp_activation: str = "silu"
    q_norm = None
    k_norm = None


class BailingAttention(nn.Module):
    def __init__(self, config, device=None, dtype=None, ops=None):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rope_dim = config.rope_dim
        self.query_key_value = ops.Linear(config.hidden_size, (self.num_heads + 2 * self.num_kv_heads) * self.head_dim, bias=False, device=device, dtype=dtype)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.dense = ops.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, x, attention_mask, freqs_cis, optimized_attention, input_norm=None, residual=None, residual_scale=None):
        batch, seq_len, _ = x.shape
        can_fuse_norm = (
            input_norm is not None
            and hasattr(comfy.ops, "linear_input_act")
            and x.device.type == "cuda"
            and not getattr(input_norm, "comfy_force_forward", False)
            and not getattr(input_norm, "comfy_force_cast_weights", False)
            and len(getattr(input_norm, "weight_function", ())) == 0
            and getattr(input_norm, "weight_lowvram_function", None) is None
        )
        if can_fuse_norm:
            norm_w = comfy.ops.cast_to_input(input_norm.weight, x, copy=False)
            qkv = comfy.ops.linear_input_act(self.query_key_value, x, "rms_norm", norm_w, input_norm.eps)
        else:
            if input_norm is not None:
                x = input_norm(x)
            qkv = self.query_key_value(x)
        qkv = qkv.view(batch, seq_len, -1, self.head_dim).transpose(1, 2)
        xq, xk, xv = qkv.split((self.num_heads, self.num_kv_heads, self.num_kv_heads), dim=1)
        xq = self.q_norm(xq)
        xk = self.k_norm(xk)
        if _apply_partial_rope is not None:
            xq, xk = _apply_partial_rope(xq, xk, freqs_cis, self.rope_dim)
        else:
            q_rot, k_rot = apply_rope(xq[..., :self.rope_dim].contiguous(), xk[..., :self.rope_dim].contiguous(), freqs_cis)
            xq = torch.cat((q_rot, xq[..., self.rope_dim:]), dim=-1)
            xk = torch.cat((k_rot, xk[..., self.rope_dim:]), dim=-1)
        out = optimized_attention(xq, xk, xv, self.num_heads, mask=attention_mask, skip_reshape=True, enable_gqa=True)
        if residual is not None and residual_scale is not None and hasattr(comfy.ops, "linear_input_act") and out.device.type == "cuda":
            return comfy.ops.linear_input_act(self.dense, out, None, residual=residual, residual_scale=residual_scale)
        attn_out = self.dense(out)
        return residual + attn_out if residual is not None else attn_out


class BailingGate(nn.Module):
    def __init__(self, config, device=None, dtype=None, ops=None):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.routed_scaling_factor = config.routed_scaling_factor
        self.proj = ops.Linear(config.hidden_size, config.num_experts, bias=False, device=device, dtype=dtype)
        self.expert_bias = nn.Parameter(torch.empty(config.num_experts, device=device, dtype=torch.float32))

    def forward(self, x):
        scores = torch.sigmoid(self.proj(x.float()))
        routing = scores + comfy.ops.cast_to_input(self.expert_bias, scores, copy=False)
        num_tokens = routing.shape[0]
        grouped = routing.view(num_tokens, self.n_group, -1)
        group_idx = torch.topk(grouped.topk(2, dim=-1)[0].sum(dim=-1), k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros(num_tokens, self.n_group, dtype=torch.bool, device=x.device).scatter_(1, group_idx, True)
        topk_idx = torch.topk(grouped.masked_fill(~group_mask.unsqueeze(-1), float("-inf")).view(num_tokens, -1), k=self.top_k, dim=-1, sorted=False)[1]
        topk_weight = torch.gather(scores, dim=1, index=topk_idx)
        return topk_idx, topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scaling_factor


class BailingExperts(nn.Module):
    def __init__(self, config, device=None, dtype=None, ops=None):
        super().__init__()
        self.num_experts = config.num_experts
        self.gate_up_proj = ops.MoEExperts(num_experts=config.num_experts, in_features=config.hidden_size, out_features=2 * config.moe_intermediate_size, bias=False, device=device, dtype=dtype)
        self.down_proj = ops.MoEExperts(num_experts=config.num_experts, in_features=config.moe_intermediate_size, out_features=config.hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, x, topk_idx, topk_weight):
        return moe_experts_forward(x, topk_idx, topk_weight, self.num_experts, self.gate_up_proj, self.down_proj, comfy.ops._swiglu_eager)


class BailingSparseMoe(nn.Module):
    def __init__(self, config, device=None, dtype=None, ops=None):
        super().__init__()
        self.gate = BailingGate(config, device=device, dtype=dtype, ops=ops)
        self.image_gate = BailingGate(config, device=device, dtype=dtype, ops=ops)
        self.experts = BailingExperts(config, device=device, dtype=dtype, ops=ops)
        self.shared_experts = MLP(config, device=device, dtype=dtype, ops=ops, intermediate_size=config.moe_intermediate_size)

    def forward(self, x, image_mask, routing_plan=None, residual_scale=None):
        batch, seq_len, hidden = x.shape
        flat = x.reshape(-1, hidden)

        if routing_plan is not None:
            mode, data = routing_plan
            if mode == "trailing_split":
                split = data
                if split == 0:
                    topk_idx, topk_weight = self.image_gate(flat)
                elif split == flat.shape[0]:
                    topk_idx, topk_weight = self.gate(flat)
                else:
                    text_idx, text_weight = self.gate(flat[:split])
                    image_idx, image_weight = self.image_gate(flat[split:])
                    topk_idx = torch.cat((text_idx, image_idx), dim=0)
                    topk_weight = torch.cat((text_weight, image_weight), dim=0)
            else:
                text_pos, image_pos = data
                topk_idx = torch.empty((flat.shape[0], self.gate.top_k), dtype=torch.long, device=flat.device)
                topk_weight = torch.empty((flat.shape[0], self.gate.top_k), dtype=torch.float32, device=flat.device)
                if text_pos.numel() > 0:
                    t_idx, t_w = self.gate(flat.index_select(0, text_pos))
                    topk_idx.index_copy_(0, text_pos, t_idx)
                    topk_weight.index_copy_(0, text_pos, t_w)
                if image_pos.numel() > 0:
                    i_idx, i_w = self.image_gate(flat.index_select(0, image_pos))
                    topk_idx.index_copy_(0, image_pos, i_idx)
                    topk_weight.index_copy_(0, image_pos, i_w)
        else:
            mask_1d = image_mask.reshape(-1)
            text_pos = (~mask_1d).nonzero(as_tuple=True)[0]
            image_pos = mask_1d.nonzero(as_tuple=True)[0]
            if image_pos.numel() == 0:
                topk_idx, topk_weight = self.gate(flat)
            elif text_pos.numel() == 0:
                topk_idx, topk_weight = self.image_gate(flat)
            else:
                topk_idx = torch.empty((flat.shape[0], self.gate.top_k), dtype=torch.long, device=flat.device)
                topk_weight = torch.empty((flat.shape[0], self.gate.top_k), dtype=torch.float32, device=flat.device)
                t_idx, t_w = self.gate(flat.index_select(0, text_pos))
                i_idx, i_w = self.image_gate(flat.index_select(0, image_pos))
                topk_idx.index_copy_(0, text_pos, t_idx)
                topk_weight.index_copy_(0, text_pos, t_w)
                topk_idx.index_copy_(0, image_pos, i_idx)
                topk_weight.index_copy_(0, image_pos, i_w)

        out = self.experts(flat, topk_idx, topk_weight).view(batch, seq_len, hidden)
        return _run_mlp_fused(self.shared_experts, x, norm=None, residual=out, residual_scale=residual_scale)


class BailingDecoderLayer(nn.Module):
    def __init__(self, config, index, device=None, dtype=None, ops=None):
        super().__init__()
        self.attention = BailingAttention(config, device=device, dtype=dtype, ops=ops)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.dense = index == 0
        if self.dense:
            self.mlp = MLP(config, device=device, dtype=dtype, ops=ops)
        else:
            self.mlp = BailingSparseMoe(config, device=device, dtype=dtype, ops=ops)

    def forward(self, x, attention_mask, freqs_cis, optimized_attention, image_mask, routing_plan=None, residual_scale=None):
        x = self.attention(
            x,
            attention_mask,
            freqs_cis,
            optimized_attention,
            input_norm=self.input_layernorm,
            residual=x,
            residual_scale=residual_scale,
        )
        if self.dense:
            return _run_mlp_fused(
                self.mlp, x, norm=self.post_attention_layernorm, residual=x, residual_scale=residual_scale
            )
        h = self.post_attention_layernorm(x)
        return x + self.mlp(h, image_mask, routing_plan=routing_plan, residual_scale=residual_scale)


def _build_routing_plan(batch, seq_len, blocks, device):
    """Build zero-sync routing indices on CPU from the known image/query block spans."""
    if batch == 1 and len(blocks) == 1:
        start, gh, gw = blocks[0]
        if start + gh * gw == seq_len:
            return ("trailing_split", start)
    is_image = [False] * seq_len
    for start, gh, gw in blocks:
        end = min(seq_len, start + gh * gw)
        for pos in range(start, end):
            is_image[pos] = True
    text_list = []
    image_list = []
    for b in range(batch):
        base = b * seq_len
        for pos, flag in enumerate(is_image):
            if flag:
                image_list.append(base + pos)
            else:
                text_list.append(base + pos)
    return (
        "indexed",
        (
            torch.tensor(text_list, dtype=torch.long, device=device),
            torch.tensor(image_list, dtype=torch.long, device=device),
        ),
    )


def _drain_prefetch_queue(prefetch_queue, device):
    if prefetch_queue is not None and len(prefetch_queue) >= 2:
        if len(prefetch_queue) > 2:
            del prefetch_queue[1:-1]
        _model_prefetch.prefetch_queue_pop(prefetch_queue, device, None)


class BailingMoeV2(nn.Module):
    def __init__(self, config, device=None, dtype=None, ops=None, vbar_prefetch=True):
        super().__init__()
        self.config = config
        self.vbar_prefetch = vbar_prefetch
        self.embed_tokens = ops.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList([BailingDecoderLayer(config, i, device=device, dtype=dtype, ops=ops) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)

    def freqs_cis(self, seq_len, blocks, device):
        # video_rope: an image block takes one text position, its tokens form an (h, w) grid centered there
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        for start, gh, gw in blocks:
            t[start + gh * gw:] -= gh * gw - 1
        h = t.clone()
        w = t.clone()
        shift = 0
        for start, gh, gw in blocks:
            end = start + gh * gw
            t[start:end] = start - shift
            h[start:end] = start - shift + (torch.arange(gh, device=device) - (gh - 1) // 2).repeat_interleave(gw)
            w[start:end] = start - shift + (torch.arange(gw, device=device) - (gw - 1) // 2).repeat(gh)
            shift += gh * gw - 1
        inv_freq = 1.0 / (self.config.rope_theta ** (torch.arange(0, self.config.rope_dim, 2, device=device, dtype=torch.float32) / self.config.rope_dim))
        freqs = t[:, None] * inv_freq
        freqs[:, 0:24:2] = h[:, None] * inv_freq[0:24:2]
        freqs[:, 1:24:2] = w[:, None] * inv_freq[1:24:2]
        freqs = freqs.unsqueeze(0)
        return torch.cat((freqs, freqs), dim=-1).cos(), freqs.sin(), -freqs.sin()

    def forward(self, x, attention_mask, blocks, capture_layers):
        batch, seq_len = x.shape[:2]
        freqs_cis = self.freqs_cis(seq_len, blocks, x.device)
        neg = torch.finfo(x.dtype).min / 4
        mask = torch.full((seq_len, seq_len), neg, dtype=x.dtype, device=x.device).triu_(1)
        mask = mask + (attention_mask == 0).to(x.dtype)[:, None, None, :] * neg
        optimized_attention = optimized_attention_for_device(x.device, mask=True, small_input=True)
        image_mask = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        for start, gh, gw in blocks:
            image_mask[:, start:start + gh * gw] = True
        routing_plan = _build_routing_plan(batch, seq_len, blocks, x.device)

        prefetch_queue = None
        if self.vbar_prefetch and _model_prefetch is not None:
            prefetch_queue = _model_prefetch.make_prefetch_queue(
                list(self.layers), x.device, {"prefetch_dynamic_vbars": True}
            )

        residual_scale = torch.ones(x.shape[-1], device=x.device, dtype=x.dtype) if x.device.type == "cuda" else None
        captured = []
        try:
            for i, layer in enumerate(self.layers):
                if i in capture_layers:
                    captured.append(x)
                if prefetch_queue is not None:
                    _model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, layer, x.dtype)
                x = layer(
                    x,
                    mask,
                    freqs_cis,
                    optimized_attention,
                    image_mask,
                    routing_plan=routing_plan,
                    residual_scale=residual_scale,
                )
        finally:
            _drain_prefetch_queue(prefetch_queue, x.device)
        x = self.norm(x)
        captured.append(x)
        return x, captured


class MingConnectorBlock(TransformerBlock):
    """TransformerBlock with fused post_attention_layernorm -> CombinedLinear MLP -> SwiGLU -> residual."""

    def forward(
        self,
        x,
        attention_mask=None,
        freqs_cis=None,
        optimized_attention=None,
        past_key_value=None,
        residual_scale=None,
    ):
        residual = x
        h = self.input_layernorm(x)
        attn_out, present_key_value = self.self_attn(
            hidden_states=h,
            attention_mask=attention_mask,
            freqs_cis=freqs_cis,
            optimized_attention=optimized_attention,
            past_key_value=past_key_value,
        )
        x = residual + attn_out
        x = _run_mlp_fused(
            self.mlp,
            x,
            norm=self.post_attention_layernorm,
            residual=x,
            residual_scale=residual_scale,
        )
        return x, present_key_value


class MingConnector(nn.Module):
    def __init__(self, config, device=None, dtype=None, ops=None, vbar_prefetch=True):
        super().__init__()
        self.config = config
        self.vbar_prefetch = vbar_prefetch
        self.layers = nn.ModuleList([MingConnectorBlock(config, index=i, device=device, dtype=dtype, ops=ops) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)

    def forward(self, x):
        position_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        freqs_cis = precompute_freqs_cis(self.config.head_dim, position_ids, self.config.rope_theta, device=x.device)
        optimized_attention = optimized_attention_for_device(x.device, mask=False, small_input=True)
        residual_scale = torch.ones(x.shape[-1], device=x.device, dtype=x.dtype) if x.device.type == "cuda" else None

        prefetch_queue = None
        if self.vbar_prefetch and _model_prefetch is not None:
            prefetch_queue = _model_prefetch.make_prefetch_queue(
                list(self.layers), x.device, {"prefetch_dynamic_vbars": True}
            )

        try:
            for layer in self.layers:
                if prefetch_queue is not None:
                    _model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, layer, x.dtype)
                x, _ = layer(
                    x,
                    attention_mask=None,
                    freqs_cis=freqs_cis,
                    optimized_attention=optimized_attention,
                    residual_scale=residual_scale,
                )
        finally:
            _drain_prefetch_queue(prefetch_queue, x.device)
        return self.norm(x)


def _run_vision_block_fast(block, hidden_states, position_embeddings, cu_seqlens, optimized_attention):
    """Run Qwen2-VL VisionBlock in native activation dtype with batched equal-length window attention."""
    if getattr(block, "comfy_force_forward", False) or getattr(block.attn, "comfy_force_forward", False):
        return block(hidden_states, position_embeddings, cu_seqlens, optimized_attention=optimized_attention)

    residual = hidden_states
    h = block.norm1(hidden_states)

    attn = block.attn
    seq_length, _ = h.shape
    qkv = attn.qkv(h.unsqueeze(0))
    qkv = qkv.reshape(1, seq_length, 3, attn.num_heads, attn.head_dim)
    q, k, v = qkv.reshape(seq_length, 3, attn.num_heads, attn.head_dim).permute(1, 0, 2, 3).unbind(0)

    if position_embeddings is not None:
        cos, sin = position_embeddings
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
        q = (q * cos) + (qwen_vl.rotate_half(q) * sin)
        k = (k * cos) + (qwen_vl.rotate_half(k) * sin)

    # [1, heads, seq_len, head_dim]
    q = q.transpose(0, 1).unsqueeze(0)
    k = k.transpose(0, 1).unsqueeze(0)
    v = v.transpose(0, 1).unsqueeze(0)

    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    num_win = len(lengths)
    if num_win == 1:
        attn_out = optimized_attention(q, k, v, attn.num_heads, skip_reshape=True)
    elif len(set(lengths)) == 1:
        # All windows share identical length -> single batched attention call instead of 36 Python calls.
        win_len = lengths[0]
        qb = q.reshape(attn.num_heads, num_win, win_len, attn.head_dim).transpose(0, 1).contiguous()
        kb = k.reshape(attn.num_heads, num_win, win_len, attn.head_dim).transpose(0, 1).contiguous()
        vb = v.reshape(attn.num_heads, num_win, win_len, attn.head_dim).transpose(0, 1).contiguous()
        attn_out = optimized_attention(qb, kb, vb, attn.num_heads, skip_reshape=True).reshape(1, seq_length, -1)
    else:
        # Group windows by length (typically 2-4 unique sizes on non-112-aligned edges) to minimize launches.
        offsets = cu_seqlens[:-1].tolist()
        groups = {}
        for idx, (start, length) in enumerate(zip(offsets, lengths)):
            groups.setdefault(length, []).append((idx, start))
        out_chunks = [None] * num_win
        for length, items in groups.items():
            if len(items) == 1:
                idx, start = items[0]
                end = start + length
                out_chunks[idx] = optimized_attention(
                    q[:, :, start:end], k[:, :, start:end], v[:, :, start:end], attn.num_heads, skip_reshape=True
                )
            else:
                qb = torch.cat([q[:, :, s : s + length] for _, s in items], dim=0)
                kb = torch.cat([k[:, :, s : s + length] for _, s in items], dim=0)
                vb = torch.cat([v[:, :, s : s + length] for _, s in items], dim=0)
                ob = optimized_attention(qb, kb, vb, attn.num_heads, skip_reshape=True)
                for b_i, (idx, _) in enumerate(items):
                    out_chunks[idx] = ob[b_i : b_i + 1]
        attn_out = torch.cat(out_chunks, dim=1)

    attn_out = attn.proj(attn_out.reshape(seq_length, -1))
    hidden_states = residual + attn_out
    hidden_states = hidden_states + block.mlp(block.norm2(hidden_states))
    return hidden_states


def _run_vision_fast(vision, pixel_values, image_grid_thw, vbar_prefetch=True):
    """BF16/FP16-safe, batched-window, VBAR-prefetched forward for Qwen2VLVisionTransformer."""
    optimized_attention = optimized_attention_for_device(pixel_values.device, mask=False, small_input=True)
    hidden_states = vision.patch_embed(pixel_values)

    window_index, cu_window_seqlens = vision.get_window_index(image_grid_thw)
    window_index = window_index.to(device=hidden_states.device)
    # Keep cu_* on CPU: only consumed for Python window length/offset slicing (avoids per-block GPU syncs).
    cu_window_seqlens = torch.unique_consecutive(torch.tensor(cu_window_seqlens, dtype=torch.int32))
    position_embeddings = vision.get_position_embeddings(image_grid_thw, hidden_states.device)

    seq_len, _ = hidden_states.size()
    spatial_merge_unit = vision.spatial_merge_size * vision.spatial_merge_size

    hidden_states = hidden_states.reshape(seq_len // spatial_merge_unit, spatial_merge_unit, -1)[window_index, :, :].reshape(seq_len, -1)
    position_embeddings = position_embeddings.reshape(seq_len // spatial_merge_unit, spatial_merge_unit, -1)[window_index, :, :].reshape(seq_len, -1)
    position_embeddings = torch.cat((position_embeddings, position_embeddings), dim=-1)
    position_embeddings = (
        position_embeddings.cos().to(hidden_states.dtype),
        position_embeddings.sin().to(hidden_states.dtype),
    )

    grid_cpu = image_grid_thw.detach().cpu()
    cu_seqlens = torch.repeat_interleave(grid_cpu[:, 1] * grid_cpu[:, 2], grid_cpu[:, 0]).cumsum(
        dim=0, dtype=torch.int32
    )
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

    prefetch_queue = None
    if vbar_prefetch and _model_prefetch is not None:
        prefetch_queue = _model_prefetch.make_prefetch_queue(
            list(vision.blocks) + [vision.merger], hidden_states.device, {"prefetch_dynamic_vbars": True}
        )

    try:
        for i, block in enumerate(vision.blocks):
            if prefetch_queue is not None:
                _model_prefetch.prefetch_queue_pop(prefetch_queue, hidden_states.device, block, hidden_states.dtype)
            cu_seqlens_now = cu_seqlens if i in vision.fullatt_block_indexes else cu_window_seqlens
            hidden_states = _run_vision_block_fast(block, hidden_states, position_embeddings, cu_seqlens_now, optimized_attention)

        if prefetch_queue is not None:
            _model_prefetch.prefetch_queue_pop(prefetch_queue, hidden_states.device, vision.merger, hidden_states.dtype)
        hidden_states = vision.merger(hidden_states)
    finally:
        _drain_prefetch_queue(prefetch_queue, hidden_states.device)

    reverse_indices = torch.argsort(window_index)
    return hidden_states[reverse_indices, :]


class MingImageEncoder(nn.Module):
    capture_layers = (5, 12)

    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        cfg = dict(config_dict)
        vbar_prefetch = cfg.pop("vbar_prefetch", True)
        compute_mode = cfg.pop("compute_mode", "fast_quantized")
        self.vbar_prefetch = vbar_prefetch
        self.compute_mode = compute_mode
        config = BailingMoeV2Config(**cfg)
        connector_config = MingConnectorConfig()
        self.num_layers = config.num_hidden_layers
        self.thinker = BailingMoeV2(config, device=device, dtype=dtype, ops=operations, vbar_prefetch=vbar_prefetch)
        self.vision = qwen_vl.Qwen2VLVisionTransformer(hidden_size=1280, output_hidden_size=8192, intermediate_size=3456, num_heads=16, num_layers=32, device=device, dtype=dtype, ops=operations)
        self.linear_proj = nn.Sequential(
            operations.Linear(8192, config.hidden_size, device=device, dtype=dtype),
            nn.GELU(),
            operations.Linear(config.hidden_size, config.hidden_size, device=device, dtype=dtype),
        )
        self.connector = MingConnector(connector_config, device=device, dtype=dtype, ops=operations, vbar_prefetch=vbar_prefetch)
        self.query_tokens = nn.Parameter(torch.empty(256, config.hidden_size, device=device, dtype=dtype))
        self.proj_in = operations.Linear(config.hidden_size, connector_config.hidden_size, device=device, dtype=dtype)
        self.proj_out = operations.Linear(connector_config.hidden_size, 2560, device=device, dtype=dtype)
        direct_dim = config.hidden_size * (len(self.capture_layers) + 1)
        self.proj_directvlm = nn.Sequential(
            operations.RMSNorm(direct_dim, eps=1e-5, elementwise_affine=True, device=device, dtype=dtype),
            operations.Linear(direct_dim, 3840, device=device, dtype=dtype),
        )

    def get_input_embeddings(self):
        return self.thinker.embed_tokens

    def preprocess_embed(self, embed, device):
        if embed["type"] == "query":
            return self.query_tokens, None
        if embed["type"] == "image":
            pixels, grid = qwen_vl.process_qwen2vl_images(embed["data"], min_pixels=451584, max_pixels=451584)
            if self.compute_mode == "full_precision_mm":
                feats = self.vision(pixels.to(device, dtype=torch.float32), grid)
            else:
                vision_dtype = torch.float32
                if torch.device(device).type == "cuda":
                    w_dtype = getattr(self.vision.patch_embed.proj.weight, "dtype", torch.float32)
                    if w_dtype in (torch.bfloat16, torch.float16):
                        vision_dtype = w_dtype
                feats = _run_vision_fast(
                    self.vision,
                    pixels.to(device=device, dtype=vision_dtype),
                    grid,
                    vbar_prefetch=self.vbar_prefetch,
                )
            return F.normalize(self.linear_proj(feats), dim=-1), grid
        return None, None

    def forward(self, embeds, attention_mask, embeds_info):
        blocks = [(e["index"], int(e["extra"][0][1]) // 2, int(e["extra"][0][2]) // 2) if e["type"] == "image" else (e["index"], 1, e["size"]) for e in embeds_info]
        start, _, size = blocks[-1]
        hidden, captured = self.thinker(embeds, attention_mask, blocks, self.capture_layers)
        cap_feats = self.proj_out(self.connector(self.proj_in(hidden[:, start:start + size])))
        direct = torch.cat([c[:, :start - 1] for c in captured], dim=-1)
        return cap_feats, self.proj_directvlm(direct)


class _MingRawTokenizer:
    def __init__(self, tokenizer_json_bytes=None, **kwargs):
        if isinstance(tokenizer_json_bytes, torch.Tensor):
            tokenizer_json_bytes = tokenizer_json_bytes.detach().cpu().numpy().tobytes()
        if not isinstance(tokenizer_json_bytes, bytes):
            raise ValueError("The Ming-Image text encoder file must contain the tokenizer_json tensor.")
        self.tokenizer = Tokenizer.from_str(tokenizer_json_bytes.decode("utf-8"))

    @classmethod
    def from_pretrained(cls, tokenizer_data, **kwargs):
        return cls(tokenizer_json_bytes=tokenizer_data, **kwargs)

    def __call__(self, text):
        return {"input_ids": self.tokenizer.encode(text, add_special_tokens=False).ids}

    def get_vocab(self):
        return self.tokenizer.get_vocab()

    def decode(self, ids, **kwargs):
        return self.tokenizer.decode(ids, skip_special_tokens=kwargs.get("skip_special_tokens", False))


class MingTokenizer(sd1_clip.SDTokenizer):
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        self.tokenizer_json_data = tokenizer_data.get("tokenizer_json", None)
        super().__init__(self.tokenizer_json_data, pad_with_end=False, embedding_directory=embedding_directory, embedding_size=2048, embedding_key='ming_image', tokenizer_class=_MingRawTokenizer, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=99999999, min_length=1, pad_token=156892, disable_weights=True, tokenizer_data=tokenizer_data)

    def state_dict(self):
        return {"tokenizer_json": self.tokenizer_json_data}


class MingImageTokenizer(sd1_clip.SD1Tokenizer):
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        super().__init__(embedding_directory=embedding_directory, tokenizer_data=tokenizer_data, name="ming_image", tokenizer=MingTokenizer)
        self.llama_template = "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|><role>HUMAN</role>{}<|role_end|><role>ASSISTANT</role>" + IMAGE_BLOCK

    def tokenize_with_weights(self, text, return_word_ids=False, llama_template=None, images=[], **kwargs):
        if llama_template is None:
            llama_template = self.llama_template
            if len(images) > 0:  # reference images lead the user turn, separated by blank lines like the vendor processor
                llama_template = llama_template.replace("{}", "\n\n".join([IMAGE_BLOCK] * len(images)) + "\n{}")
        tokens = super().tokenize_with_weights(llama_template.format(text), return_word_ids=return_word_ids, **kwargs)
        images = iter(images)
        for r in tokens["ming_image"]:
            for i in range(len(r)):
                if r[i][0] == IMAGE_PATCH_TOKEN:
                    image = next(images, None)
                    r[i] = ({"type": "query"} if image is None else {"type": "image", "data": image},) + r[i][1:]
        return tokens


class MingImageClipModel(sd1_clip.SDClipModel):
    def __init__(self, device="cpu", dtype=None, model_options={}, vbar_prefetch=True, compute_mode="fast_quantized"):
        super().__init__(
            device=device,
            layer="last",
            layer_idx=None,
            textmodel_json_config={"vbar_prefetch": vbar_prefetch, "compute_mode": compute_mode},
            dtype=dtype,
            special_tokens={"pad": 156892},
            layer_norm_hidden_state=False,
            model_class=MingImageEncoder,
            enable_attention_masks=True,
            return_attention_masks=False,
            model_options=model_options,
        )

    def forward(self, tokens):
        if self.execution_device is None:
            device = self.transformer.get_input_embeddings().weight.device
        else:
            device = self.execution_device
        embeds, attention_mask, num_tokens, embeds_info = self.process_tokens(tokens, device)
        cap_feats, direct_context = self.transformer(embeds, attention_mask, embeds_info)
        return cap_feats.float(), None, {"direct_context": direct_context.float()}


class MingImageTEModel(sd1_clip.SD1ClipModel):
    _expert_mode = "auto"
    _compute_mode = "fast_quantized"

    def __init__(self, device="cpu", dtype=None, model_options={}):
        super().__init__(device=device, dtype=dtype, name="ming_image", clip_model=MingImageClipModel, model_options=model_options)

    def memory_estimation_function(self, tokens, device=None):
        config = BailingMoeV2Config()
        num_tokens = sum(600 if isinstance(t[0], dict) else 1 for batch in tokens.get("ming_image", []) for t in batch)
        if self._compute_mode == "fast_quantized" and self._expert_mode != "full_bank":
            # Packed W4A8/INT8 expert banks run directly on CUDA without full BF16/FP32 bank materialization.
            banks = 3 * config.hidden_size * config.moe_intermediate_size * config.num_experts // 2
            return banks + num_tokens * config.hidden_size * 64
        # Full-bank dequantization path (matches upstream estimate for bf16/fp32 staging).
        banks = 3 * config.hidden_size * config.moe_intermediate_size * config.num_experts * 2
        return banks + num_tokens * config.hidden_size * 64


def te(dtype_llama=None, llama_quantization_metadata=None, expert_mode="auto", compute_mode="fast_quantized", vbar_prefetch=True):
    class _ClipModel(MingImageClipModel):
        def __init__(self, device="cpu", dtype=None, model_options={}):
            super().__init__(
                device=device,
                dtype=dtype,
                model_options=model_options,
                vbar_prefetch=vbar_prefetch,
                compute_mode=compute_mode,
            )

    class MingImageTEModel_(MingImageTEModel):
        _expert_mode = expert_mode
        _compute_mode = compute_mode

        def __init__(self, device="cpu", dtype=None, model_options={}):
            if dtype_llama is not None:
                dtype = dtype_llama
            model_options = model_options.copy()
            if "custom_operations" not in model_options:
                model_options["custom_operations"] = ming_operations(
                    llama_quantization_metadata, dtype, expert_mode=expert_mode, compute_mode=compute_mode
                )
            sd1_clip.SD1ClipModel.__init__(
                self, device=device, dtype=dtype, name="ming_image", clip_model=_ClipModel, model_options=model_options
            )

    return MingImageTEModel_
