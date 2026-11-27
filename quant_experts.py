"""Quantized Ming MoE banks with native CUDA W4A8/INT8 fast paths."""

import contextlib
import dataclasses
import json

import torch

import comfy.ops
from comfy.quant_ops import QuantizedTensor

try:
    import comfy_kitchen as _ck
    from comfy_kitchen.tensor.w4a8_int8 import w4a8_int8_linear as _w4a8_int8_linear
except ImportError:
    _ck = None
    _w4a8_int8_linear = None

_GROUPED_INT8_FORMATS = {"asym_w4a8_int8", "w3a8_int8", "w5a8_int8", "w6a8_int8"}


def _layout_supports_fast_cuda(layout_cls: str, device: torch.device) -> bool:
    if _ck is None or device.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(device)
    if layout_cls == "AsymW4A8Int8Layout":
        return _w4a8_int8_linear is not None and cap >= (8, 0)
    if layout_cls == "TensorWiseINT8Layout":
        return cap >= (7, 5)
    return False


def _slice_row_packed_tensor(weight: QuantizedTensor, out_features: int, expert_indices: list[int], device: torch.device) -> QuantizedTensor:
    """Gather only active experts from a CPU-resident flat [E * out, in] QuantizedTensor."""
    params = weight._params
    qdata = weight._qdata
    row_blocks = [torch.arange(idx * out_features, (idx + 1) * out_features, dtype=torch.long) for idx in expert_indices]
    row_idx = torch.cat(row_blocks, dim=0)
    non_blocking = device.type == "cuda"

    sub_qdata = qdata.index_select(0, row_idx).to(device=device, non_blocking=non_blocking).contiguous()
    per_row = {}
    for field in dataclasses.fields(params):
        value = getattr(params, field.name)
        if not torch.is_tensor(value):
            continue
        if value.ndim >= 1 and value.shape[0] == qdata.shape[0]:
            per_row[field.name] = value.index_select(0, row_idx).to(device=device, non_blocking=non_blocking).contiguous()
        elif field.name == "correction" and value.ndim == 2 and value.shape[1] == qdata.shape[0]:
            per_row[field.name] = value.index_select(1, row_idx).to(device=device, non_blocking=non_blocking).contiguous()
        else:
            per_row[field.name] = value.to(device=device, non_blocking=non_blocking)

    new_shape = (len(expert_indices) * out_features, params.orig_shape[1])
    new_params = dataclasses.replace(params, orig_shape=new_shape, **per_row)
    return QuantizedTensor(sub_qdata, weight._layout_cls, new_params)


def ming_operations(quantization, dtype, expert_mode="auto", compute_mode="fast_quantized"):
    full_precision_mm = compute_mode == "full_precision_mm"
    base = comfy.ops.mixed_precision_ops(quantization or {}, dtype, full_precision_mm=full_precision_mm)

    class MingMoEExperts(base.MoEExperts):
        # Opt resident VBAR W4A8 banks into in-place 16-row slab MMA packing for fast small-M MoE dispatch.
        comfy_gemv_optimized = (not full_precision_mm) and (expert_mode in ("auto", "quantized"))

        def _load_from_state_dict(self, state_dict, prefix, *args):
            config = state_dict.get(f"{prefix}comfy_quant")
            format_name = json.loads(config.detach().cpu().numpy().tobytes())["format"] if config is not None else None
            scale = state_dict.get(f"{prefix}weight_scale")
            if format_name in _GROUPED_INT8_FORMATS or (format_name == "int8_tensorwise" and scale is not None and scale.ndim == 3):
                for name in ("weight", "weight_scale", "weight_s_rel", "weight_s_channel"):
                    tensor = state_dict.get(f"{prefix}{name}")
                    if tensor is not None and tensor.ndim > 1 and tensor.shape[0] == self.num_experts:
                        state_dict[f"{prefix}{name}"] = tensor.reshape(self.num_experts * tensor.shape[1], *tensor.shape[2:])
                self._orig_shape = (self.num_experts * self.out_features, self.in_features)
            return super()._load_from_state_dict(state_dict, prefix, *args)

        def _bank_rows(self, weight, first, last):
            params = weight._params
            rows = slice(first * self.out_features, last * self.out_features)
            per_row = {}
            for field in dataclasses.fields(params):
                value = getattr(params, field.name)
                if not torch.is_tensor(value):
                    continue
                if value.ndim >= 1 and value.shape[0] == weight._qdata.shape[0]:
                    per_row[field.name] = value[rows]
                elif field.name == "correction" and value.ndim == 2 and value.shape[1] == weight._qdata.shape[0]:
                    per_row[field.name] = value[:, rows]
            shape = ((last - first) * self.out_features, self.in_features)
            return QuantizedTensor(weight._qdata[rows], weight._layout_cls, dataclasses.replace(params, orig_shape=shape, **per_row))

        def _expert_qt_from(self, weight, index):
            if weight._qdata.ndim == 1 and getattr(weight._params, "mma_packed", False):
                params = weight._params
                num_slots = params.s_channel.numel() // self.out_features
                expert_bytes = weight._qdata.numel() // num_slots
                r0 = index * self.out_features
                r1 = r0 + self.out_features
                shape = (self.out_features, self.in_features)
                new_params = dataclasses.replace(params, orig_shape=shape, s_channel=params.s_channel[r0:r1])
                return QuantizedTensor(
                    weight._qdata[index * expert_bytes : (index + 1) * expert_bytes],
                    weight._layout_cls,
                    new_params,
                )
            if weight._qdata.ndim == 2:
                return self._bank_rows(weight, index, index + 1)
            params = weight._params
            per_expert = {
                field.name: value[index]
                for field in dataclasses.fields(params)
                if field.name in {"scale", "s_channel", "block_scale"}
                and torch.is_tensor(value := getattr(params, field.name))
                and value.ndim >= 1
                and value.shape[0] == self.num_experts
            }
            shape = (self.out_features, self.in_features)
            return QuantizedTensor(weight._qdata[index], weight._layout_cls, dataclasses.replace(params, orig_shape=shape, **per_expert))

        def _cast_bank(self, inputs):
            if isinstance(self.weight, QuantizedTensor):
                return comfy.ops.CastBiasWeightContext(self, input=None, dtype=self.weight.dtype, device=inputs.device, bias_dtype=inputs.dtype, offloadable=True)
            return comfy.ops.CastBiasWeightContext(self, inputs, offloadable=True)

        def _dequantize_bank(self, weight, dtype):
            if weight._qdata.ndim == 3:
                return weight.dequantize().to(dtype)
            flat = QuantizedTensor(weight._qdata, weight._layout_cls, dataclasses.replace(weight._params, orig_dtype=dtype))
            output = torch.empty((self.num_experts, self.out_features, self.in_features), dtype=dtype, device=weight.device)
            step = max(1, (256 << 20) // (self.out_features * self.in_features * output.element_size()))
            for first in range(0, self.num_experts, step):
                last = min(first + step, self.num_experts)
                output[first:last] = self._bank_rows(flat, first, last).dequantize().view(last - first, self.out_features, self.in_features)
            return output

        def _build_fast_bank(self, weight, bias, inputs, index_map=None):
            if full_precision_mm or not isinstance(weight, QuantizedTensor):
                return None
            if getattr(self, "comfy_force_forward", False) or getattr(self, "comfy_force_cast_weights", False):
                return None
            if len(getattr(self, "weight_function", ())) > 0 or len(getattr(self, "bias_function", ())) > 0:
                return None
            if inputs.ndim != 2:
                return None
            if not _layout_supports_fast_cuda(weight._layout_cls, inputs.device):
                return None
            params = weight._params
            if getattr(params, "transposed", False) or getattr(params, "tiled", False):
                return None
            if weight._layout_cls == "AsymW4A8Int8Layout":
                mma_packed = bool(getattr(params, "mma_packed", False))
                if mma_packed:
                    num_slots = len(index_map) if index_map is not None else self.num_experts
                    if weight._qdata.ndim != 1 or num_slots <= 0 or weight._qdata.numel() % num_slots != 0:
                        return None
                    if params.s_channel.numel() != num_slots * self.out_features:
                        return None
                    expert_bytes = weight._qdata.numel() // num_slots
                    return {
                        "layout": "w4a8",
                        "mma_packed": True,
                        "expert_bytes": expert_bytes,
                        "decode_lut": getattr(params, "decode_lut", None),
                        "qdata": weight._qdata,
                        "s_rel": params.scale,
                        "s_channel": params.s_channel,
                        "codebook": params.codebook,
                        "correction": None,
                        "group_size": params.group_size,
                        "convrot_groupsize": params.convrot_groupsize,
                        "bias": bias,
                        "index_map": index_map,
                    }
                if weight._qdata.ndim != 2:
                    return None
                return {
                    "layout": "w4a8",
                    "mma_packed": False,
                    "expert_bytes": 0,
                    "decode_lut": None,
                    "qdata": weight._qdata,
                    "s_rel": params.scale,
                    "s_channel": params.s_channel,
                    "codebook": params.codebook,
                    "correction": params.correction,
                    "group_size": params.group_size,
                    "convrot_groupsize": params.convrot_groupsize,
                    "bias": bias,
                    "index_map": index_map,
                }
            if weight._layout_cls == "TensorWiseINT8Layout":
                if weight._qdata.ndim != 2:
                    return None
                return {
                    "layout": "int8",
                    "qdata": weight._qdata,
                    "scale": params.scale,
                    "convrot": bool(getattr(params, "convrot", False)),
                    "convrot_groupsize": int(getattr(params, "convrot_groupsize", 256)),
                    "bias": bias,
                    "index_map": index_map,
                }
            return None

        def _can_selective_cpu_transfer(self, inputs, active_experts):
            if not active_experts or inputs.device.type != "cuda":
                return False
            if hasattr(self, "_v") or not isinstance(self.weight, QuantizedTensor):
                return False
            if self.weight.device.type != "cpu" or self.weight._qdata.ndim != 2:
                return False
            if (
                len(getattr(self, "weight_function", ())) > 0
                or len(getattr(self, "bias_function", ())) > 0
                or getattr(self, "weight_lowvram_function", None) is not None
                or getattr(self, "bias_lowvram_function", None) is not None
                or getattr(self, "comfy_force_forward", False)
                or getattr(self, "comfy_force_cast_weights", False)
            ):
                return False
            return len(active_experts) < int(0.75 * self.num_experts)

        @contextlib.contextmanager
        def bank_resident(self, inputs, active_experts=None):
            # Selective active-expert CPU->GPU gather when offloaded in plain host RAM (non-VBAR).
            if expert_mode != "full_bank" and self._can_selective_cpu_transfer(inputs, active_experts):
                sub_weight = _slice_row_packed_tensor(self.weight, self.out_features, active_experts, inputs.device)
                sub_bias = self.bias.to(device=inputs.device, dtype=inputs.dtype, non_blocking=True) if self.bias is not None else None
                index_map = {expert_idx: slot for slot, expert_idx in enumerate(active_experts)}
                fast_bank = None
                if expert_mode in ("auto", "quantized"):
                    fast_bank = self._build_fast_bank(sub_weight, sub_bias, inputs, index_map=index_map)
                self._resident_bank = (sub_weight, sub_bias, fast_bank, index_map)
                try:
                    yield self
                finally:
                    self._resident_bank = None
                return

            with self._cast_bank(inputs) as (weight, bias):
                fast_bank = None
                if expert_mode in ("auto", "quantized"):
                    fast_bank = self._build_fast_bank(weight, bias, inputs, index_map=None)

                if fast_bank is None:
                    full_bank = expert_mode == "full_bank"
                    if expert_mode == "auto" and isinstance(weight, QuantizedTensor) and inputs.device.type == "cuda":
                        free_bytes, total_bytes = torch.cuda.mem_get_info(inputs.device)
                        bank_bytes = self.num_experts * self.out_features * self.in_features * inputs.element_size()
                        full_bank = total_bytes >= 24 * (1 << 30) and free_bytes >= 3 * bank_bytes + (512 << 20)
                    if full_bank and isinstance(weight, QuantizedTensor):
                        weight = self._dequantize_bank(weight, inputs.dtype)

                self._resident_bank = (weight, bias, fast_bank, None)
                try:
                    yield self
                finally:
                    self._resident_bank = None

        def _fast_linear(self, fast_bank, inputs, index, input_act=None):
            index_map = fast_bank["index_map"]
            slot = index_map[index] if index_map is not None else index
            r0 = slot * self.out_features
            r1 = r0 + self.out_features
            bias = fast_bank["bias"]
            expert_bias = comfy.ops.cast_to_input(bias[index], inputs, copy=False) if bias is not None else None
            if fast_bank["layout"] == "w4a8":
                if fast_bank["mma_packed"]:
                    b0 = slot * fast_bank["expert_bytes"]
                    b1 = b0 + fast_bank["expert_bytes"]
                    return _w4a8_int8_linear(
                        inputs,
                        fast_bank["qdata"][b0:b1],
                        fast_bank["s_rel"],
                        fast_bank["s_channel"][r0:r1],
                        codebook=fast_bank["codebook"],
                        correction=None,
                        bias=expert_bias,
                        group_size=fast_bank["group_size"],
                        convrot_groupsize=fast_bank["convrot_groupsize"],
                        out_dtype=inputs.dtype,
                        mma_packed=True,
                        input_act=input_act,
                        decode_lut=fast_bank["decode_lut"],
                    )
                correction = fast_bank["correction"]
                sub_corr = correction[:, r0:r1] if correction is not None else None
                return _w4a8_int8_linear(
                    inputs,
                    fast_bank["qdata"][r0:r1],
                    fast_bank["s_rel"][r0:r1],
                    fast_bank["s_channel"][r0:r1],
                    codebook=fast_bank["codebook"],
                    correction=sub_corr,
                    bias=expert_bias,
                    group_size=fast_bank["group_size"],
                    convrot_groupsize=fast_bank["convrot_groupsize"],
                    out_dtype=inputs.dtype,
                    input_act=input_act,
                )
            scale = fast_bank["scale"]
            sub_scale = scale[r0:r1] if scale.ndim >= 1 else scale
            return _ck.int8_linear(
                inputs,
                fast_bank["qdata"][r0:r1],
                sub_scale,
                expert_bias,
                inputs.dtype,
                convrot=fast_bank["convrot"],
                convrot_groupsize=fast_bank["convrot_groupsize"],
                input_act=input_act,
            )

        def expert_linear(self, inputs, index):
            resident = self._resident_bank
            if resident is not None:
                weight, bias, fast_bank, index_map = resident
                if fast_bank is not None:
                    return self._fast_linear(fast_bank, inputs, index, input_act=None)
                slot = index_map[index] if index_map is not None else index
                return self._expert_linear_impl(inputs, weight, bias, slot, bias_index=index)
            with self._cast_bank(inputs) as (weight, bias):
                return self._expert_linear_impl(inputs, weight, bias, index, bias_index=index)

        def expert_linear_swiglu(self, inputs, index):
            """Compute linear(swiglu(inputs), expert[index]), fusing SwiGLU into CUDA quant kernels when active."""
            resident = self._resident_bank
            if resident is not None:
                weight, bias, fast_bank, index_map = resident
                if fast_bank is not None:
                    return self._fast_linear(fast_bank, inputs, index, input_act="swiglu")
                slot = index_map[index] if index_map is not None else index
                return self._expert_linear_impl(comfy.ops._swiglu_eager(inputs), weight, bias, slot, bias_index=index)
            return self.expert_linear(comfy.ops._swiglu_eager(inputs), index)

        def _expert_linear_impl(self, inputs, weight, bias, index, bias_index=None):
            if bias_index is None:
                bias_index = index
            if isinstance(weight, QuantizedTensor):
                expert = self._expert_qt_from(weight, index)
            elif weight.ndim == 2:
                r0 = index * self.out_features
                expert = weight[r0 : r0 + self.out_features]
            else:
                expert = weight[index]
            expert_bias = comfy.ops.cast_to_input(bias[bias_index], inputs, copy=False) if bias is not None else None
            if isinstance(expert, QuantizedTensor):
                expert = comfy.ops.cast_to_input(expert.dequantize(), inputs, copy=False)
            return torch.nn.functional.linear(inputs, expert, expert_bias)

    class MingOps(base):
        MoEExperts = MingMoEExperts

    return MingOps
