#!/usr/bin/env python3
"""Quantize official inclusionAI/Ming-Image-0.2-Design BF16 text encoder to ComfyUI W4A8 layout.

Produces a single safetensors file matching the exact 1,783-tensor layout of
Comfy-Org/Ming-Image/text_encoders/ming_image_0.1_ling_mini_2.0_w4a8.safetensors:
  - 38 MoE expert banks (layers 1..19 gate_up_proj & down_proj) -> AsymW4A8Int8Layout
    (group_size=16, convrot=True, convrot_groupsize=256, codebook=True, scale_dtype=float8_e4m3fn)
  - 297 dense linear projections (connector 28 layers, thinker attn/dense/shared_experts, lm_head)
    -> TensorWiseINT8Layout (per_channel=True, convrot=True, convrot_groupsize=256)
  - Remaining 663 BF16 weights/norms/biases + 38 F32 expert_bias + 1 U8 tokenizer_json.

Designed for Kaggle 2x T4 (SM 7.5, 2x 16 GB VRAM, 30 GB RAM, 57 GB disk):
  - Sliding-window shard streaming (<= 2 input shards on disk at once, ~23 GB peak disk)
  - Multi-GPU parallel layer quantization across all available CUDA devices (cuda:0, cuda:1, ...)
  - Automatic SM < 8.0 (Turing T4) eager CUDA quantization backend using float32 compute
  - Streaming safetensors assembly (< 32 MiB assembly RAM)
  - Built-in 1,783-tensor layout verifier & optional HuggingFace Hub upload.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import shutil
import struct
import threading
import time
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import comfy_kitchen as ck
from comfy_kitchen.tensor import AsymW4A8Int8Layout, TensorWiseINT8Layout


DEFAULT_SOURCE_REPO = "inclusionAI/Ming-Image-0.2-Design"
DEFAULT_OUTPUT_NAME = "ming_image_0.2_ling_mini_2.0_w4a8.safetensors"

INT8_COMFY_QUANT_DICT = {
    "format": "int8_tensorwise",
    "convrot": True,
    "convrot_groupsize": 256,
}

W4A8_COMFY_QUANT_TEMPLATE = {
    "format": "asym_w4a8_int8",
    "group_size": 16,
    "convrot": True,
    "convrot_groupsize": 256,
}

EXPECTED_OFFICIAL_COUNTS = {
    "total_tensors": 1783,
    "dtypes": {"F32": 411, "BF16": 663, "F8_E4M3": 38, "I8": 335, "U8": 336},
}


def encode_json_u8(payload: dict[str, Any]) -> torch.Tensor:
    raw = json.dumps(payload).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8)


def _needs_eager_backend(device: torch.device) -> bool:
    if device.type != "cuda":
        return True
    # Turing T4 (SM 7.5) and CUDA < 13 environments use comfy_kitchen's PyTorch eager CUDA backend.
    cap = torch.cuda.get_device_capability(device)
    if cap < (8, 0):
        return True
    try:
        return not ck.registry.is_available("cuda")
    except Exception:
        return True


def _quantize_int8_convrot(weight: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
    w = weight.to(device=device, dtype=torch.float32)
    ctx = ck.use_backend("eager") if _needs_eager_backend(device) else _nullcontext()
    with ctx:
        qdata, params = TensorWiseINT8Layout.quantize(
            w,
            per_channel=True,
            convrot=True,
            convrot_groupsize=256,
        )
    out = {
        "weight": qdata.to(device="cpu", dtype=torch.int8).contiguous(),
        "weight_scale": params.scale.to(device="cpu", dtype=torch.float32).contiguous(),
        "comfy_quant": encode_json_u8(INT8_COMFY_QUANT_DICT),
    }
    del w, qdata, params
    return out


def _quantize_w4a8_bank(bank_3d: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
    """Quantize a [E, out, in] expert bank into Comfy-Org's exact 5-tensor W4A8 layout."""
    num_experts, out_features, in_features = bank_3d.shape
    flat = bank_3d.reshape(num_experts * out_features, in_features).to(device=device, dtype=torch.float32)
    ctx = ck.use_backend("eager") if _needs_eager_backend(device) else _nullcontext()
    with ctx:
        qdata, params = AsymW4A8Int8Layout.quantize(
            flat,
            group_size=16,
            convrot_groupsize=256,
            symmetric=True,
            scale_dtype=torch.float8_e4m3fn,
            codebook=True,
        )
    cq = dict(W4A8_COMFY_QUANT_TEMPLATE)
    cq["num_experts"] = num_experts
    out = {
        "weight": qdata.to(device="cpu", dtype=torch.int8).reshape(num_experts, out_features, -1).contiguous(),
        "weight_s_rel": params.scale.to(device="cpu", dtype=torch.float8_e4m3fn).reshape(num_experts, out_features, -1).contiguous(),
        "weight_s_channel": params.s_channel.to(device="cpu", dtype=torch.float32).reshape(num_experts, out_features).contiguous(),
        "weight_codebook": params.codebook.to(device="cpu", dtype=torch.float32).contiguous(),
        "comfy_quant": encode_json_u8(cq),
    }
    del flat, qdata, params
    return out


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


class ShardStore:
    """Provides on-demand shard access with automatic cleanup for remote HF downloads."""

    def __init__(
        self,
        source_repo: str,
        local_dir: Path | None,
        cache_dir: Path,
        hf_token: str | None = None,
        keep_shards: bool = False,
    ):
        self.source_repo = source_repo
        self.local_dir = local_dir
        self.cache_dir = cache_dir
        self.hf_token = hf_token
        self.keep_shards = keep_shards or (local_dir is not None)
        self._lock = threading.Lock()
        self._local_paths: dict[str, Path] = {}
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch(self, rel_path: str) -> Path:
        if self.local_dir is not None:
            path = self.local_dir / rel_path
            if not path.exists():
                raise FileNotFoundError(f"Missing required file in local_dir: {path}")
            return path
        with self._lock:
            existing = self._local_paths.get(rel_path)
            if existing is not None and existing.exists():
                return existing
        from huggingface_hub import hf_hub_download

        downloaded = Path(
            hf_hub_download(
                repo_id=self.source_repo,
                filename=rel_path,
                local_dir=str(self.cache_dir),
                token=self.hf_token,
            )
        )
        with self._lock:
            self._local_paths[rel_path] = downloaded
        return downloaded

    def release(self, rel_path: str) -> None:
        if self.keep_shards:
            return
        with self._lock:
            path = self._local_paths.pop(rel_path, None)
        if path is not None and path.exists():
            try:
                path.unlink()
            except OSError:
                pass
        # Purge huggingface_hub / Xet download caches so released shards free disk immediately.
        shutil.rmtree(self.cache_dir / ".cache", ignore_errors=True)
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            shutil.rmtree(Path(hf_home) / "xet", ignore_errors=True)
            shutil.rmtree(Path(hf_home) / "hub", ignore_errors=True)


def _load_keys_from_shards(shard_map: dict[str, str], keys: list[str], subdir: str, store: ShardStore) -> dict[str, torch.Tensor]:
    by_shard: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        by_shard[shard_map[key]].append(key)
    tensors: dict[str, torch.Tensor] = {}
    for shard_name, shard_keys in by_shard.items():
        shard_path = store.fetch(f"{subdir}/{shard_name}")
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for key in shard_keys:
                tensors[key] = sf.get_tensor(key)
    return tensors


def _is_thinker_int8_linear(dst_key: str) -> bool:
    if not dst_key.endswith(".weight"):
        return False
    mod = dst_key[: -len(".weight")]
    if mod == "thinker.lm_head":
        return True
    parts = mod.split(".")
    if len(parts) < 5 or parts[0] != "thinker" or parts[1] != "layers":
        return False
    tail = ".".join(parts[3:])
    return tail in {
        "attention.query_key_value",
        "attention.dense",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "mlp.shared_experts.gate_proj",
        "mlp.shared_experts.up_proj",
        "mlp.shared_experts.down_proj",
    }


def _is_connector_int8_linear(dst_key: str) -> bool:
    if not dst_key.endswith(".weight"):
        return False
    mod = dst_key[: -len(".weight")]
    parts = mod.split(".")
    if len(parts) != 5 or parts[0] != "connector" or parts[1] != "layers":
        return False
    tail = f"{parts[3]}.{parts[4]}"
    return tail in {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    }


def _map_mllm_non_expert_key(src_key: str) -> str | None:
    if ".mlp.audio_gate." in src_key or ".mlp.experts." in src_key:
        return None
    if src_key == "model.model.word_embeddings.weight":
        return "thinker.embed_tokens.weight"
    if src_key == "model.model.norm.weight":
        return "thinker.norm.weight"
    if src_key == "model.lm_head.weight":
        return "thinker.lm_head.weight"
    if src_key.startswith("model.model.layers."):
        dst = "thinker." + src_key[len("model.model.") :]
        if dst.endswith(".mlp.gate.weight"):
            dst = dst[: -len(".weight")] + ".proj.weight"
        elif dst.endswith(".mlp.image_gate.weight"):
            dst = dst[: -len(".weight")] + ".proj.weight"
        return dst
    if src_key.startswith("vision.") or src_key.startswith("linear_proj."):
        return src_key
    return None


def _process_thinker_layer(
    layer_idx: int,
    layer_keys: list[str],
    mllm_map: dict[str, str],
    store: ShardStore,
    device: torch.device,
    chunk_path: Path,
    num_experts: int,
) -> Path:
    t0 = time.perf_counter()
    raw = _load_keys_from_shards(mllm_map, layer_keys, "mllm", store)
    out: dict[str, torch.Tensor] = {}

    prefix_src = f"model.model.layers.{layer_idx}.mlp.experts."
    has_experts = any(k.startswith(prefix_src) for k in raw)

    # 1. Quantize / copy non-expert layer weights.
    for src_key in list(raw.keys()):
        if src_key.startswith(prefix_src):
            continue
        tensor = raw.pop(src_key)
        dst_key = _map_mllm_non_expert_key(src_key)
        if dst_key is None:
            continue
        if _is_thinker_int8_linear(dst_key):
            mod = dst_key[: -len(".weight")]
            for suf, val in _quantize_int8_convrot(tensor, device).items():
                out[f"{mod}.{suf}"] = val
        elif dst_key.endswith(".expert_bias"):
            out[dst_key] = tensor.to(dtype=torch.float32).contiguous()
        else:
            out[dst_key] = tensor.to(dtype=torch.bfloat16).contiguous()

    # 2. Fuse & quantize MoE expert banks (layers 1..19).
    if has_experts:
        gate_up_list = []
        down_list = []
        for e in range(num_experts):
            g = raw.pop(f"{prefix_src}{e}.gate_proj.weight")
            u = raw.pop(f"{prefix_src}{e}.up_proj.weight")
            # Matches comfy.ops._swiglu_eager: gate, up = x.chunk(2, dim=-1)
            gate_up_list.append(torch.cat((g, u), dim=0))
            down_list.append(raw.pop(f"{prefix_src}{e}.down_proj.weight"))

        gate_up_bank = torch.stack(gate_up_list, dim=0)
        del gate_up_list
        mod_gu = f"thinker.layers.{layer_idx}.mlp.experts.gate_up_proj"
        for suf, val in _quantize_w4a8_bank(gate_up_bank, device).items():
            out[f"{mod_gu}.{suf}"] = val
        del gate_up_bank

        down_bank = torch.stack(down_list, dim=0)
        del down_list
        mod_dn = f"thinker.layers.{layer_idx}.mlp.experts.down_proj"
        for suf, val in _quantize_w4a8_bank(down_bank, device).items():
            out[f"{mod_dn}.{suf}"] = val
        del down_bank

    save_file(out, str(chunk_path))
    del out, raw
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    print(f"[thinker.layer.{layer_idx:02d}] done on {device} in {time.perf_counter() - t0:.1f}s -> {chunk_path.name}", flush=True)
    return chunk_path


def _process_mllm_misc(
    misc_keys: list[str],
    mllm_map: dict[str, str],
    store: ShardStore,
    device: torch.device,
    chunk_path: Path,
) -> Path:
    t0 = time.perf_counter()
    raw = _load_keys_from_shards(mllm_map, misc_keys, "mllm", store)
    out: dict[str, torch.Tensor] = {}
    for src_key in list(raw.keys()):
        tensor = raw.pop(src_key)
        dst_key = _map_mllm_non_expert_key(src_key)
        if dst_key is None:
            continue
        if _is_thinker_int8_linear(dst_key):
            mod = dst_key[: -len(".weight")]
            for suf, val in _quantize_int8_convrot(tensor, device).items():
                out[f"{mod}.{suf}"] = val
        else:
            out[dst_key] = tensor.to(dtype=torch.bfloat16).contiguous()
    save_file(out, str(chunk_path))
    del out, raw
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    print(f"[mllm.misc] ({len(misc_keys)} src keys) done on {device} in {time.perf_counter() - t0:.1f}s", flush=True)
    return chunk_path


def _process_connector_layer(
    layer_idx: int,
    layer_keys: list[str],
    conn_map: dict[str, str],
    store: ShardStore,
    device: torch.device,
    chunk_path: Path,
) -> Path:
    raw = _load_keys_from_shards(conn_map, layer_keys, "connector", store)
    out: dict[str, torch.Tensor] = {}
    for src_key in list(raw.keys()):
        tensor = raw.pop(src_key)
        if not src_key.startswith("model."):
            continue
        dst_key = "connector." + src_key[len("model.") :]
        if _is_connector_int8_linear(dst_key):
            mod = dst_key[: -len(".weight")]
            for suf, val in _quantize_int8_convrot(tensor, device).items():
                out[f"{mod}.{suf}"] = val
        else:
            out[dst_key] = tensor.to(dtype=torch.bfloat16).contiguous()
    save_file(out, str(chunk_path))
    del out, raw
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return chunk_path


def _process_mlp_and_tokenizer(
    conn_misc_keys: list[str],
    conn_map: dict[str, str],
    store: ShardStore,
    chunk_path: Path,
) -> Path:
    out: dict[str, torch.Tensor] = {}

    # connector.norm.weight (drop model.embed_tokens.weight)
    raw_conn = _load_keys_from_shards(conn_map, conn_misc_keys, "connector", store)
    for src_key, tensor in raw_conn.items():
        if src_key == "model.norm.weight":
            out["connector.norm.weight"] = tensor.to(dtype=torch.bfloat16).contiguous()

    # mlp/model.safetensors
    mlp_path = store.fetch("mlp/model.safetensors")
    with safe_open(str(mlp_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            dst = "query_tokens" if k == "query_tokens_dict.16x16" else k
            out[dst] = sf.get_tensor(k).to(dtype=torch.bfloat16).contiguous()
    store.release("mlp/model.safetensors")

    # mllm/tokenizer.json -> uint8 byte tensor
    tok_path = store.fetch("mllm/tokenizer.json")
    tok_bytes = tok_path.read_bytes()
    out["tokenizer_json"] = torch.frombuffer(bytearray(tok_bytes), dtype=torch.uint8).clone()
    store.release("mllm/tokenizer.json")

    save_file(out, str(chunk_path))
    del out, raw_conn
    print(f"[mlp+tokenizer] done -> {chunk_path.name}", flush=True)
    return chunk_path


def assemble_streaming_safetensors(
    chunk_paths: list[Path],
    output_path: Path,
    metadata: dict[str, str] | None = None,
    delete_chunks: bool = True,
    copy_buf_bytes: int = 16 * 1024 * 1024,
) -> None:
    """Merge multiple chunk .safetensors into one single .safetensors with <32 MiB RAM.

    Writes chunk-by-chunk and deletes each chunk immediately after its bytes are copied
    when delete_chunks=True, keeping peak disk overhead to ~1 chunk (~0.5 GB) instead of 2x output size.
    """
    chunk_entries: list[tuple[Path, list[tuple[str, str, list[int], int, int]]]] = []
    seen_keys: set[str] = set()

    for cpath in chunk_paths:
        with open(cpath, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        per_chunk: list[tuple[str, str, list[int], int, int]] = []
        for key in sorted(hdr.keys()):
            if key == "__metadata__":
                continue
            if key in seen_keys:
                raise ValueError(f"Duplicate tensor key across chunks: {key}")
            seen_keys.add(key)
            info = hdr[key]
            s, e = info["data_offsets"]
            per_chunk.append((key, info["dtype"], info["shape"], base + s, e - s))
        chunk_entries.append((cpath, per_chunk))

    new_header: dict[str, Any] = {}
    if metadata:
        new_header["__metadata__"] = metadata
    cursor = 0
    for _, per_chunk in chunk_entries:
        for key, dtype, shape, _, nbytes in per_chunk:
            new_header[key] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [cursor, cursor + nbytes],
            }
            cursor += nbytes

    header_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(output_path.suffix + ".tmp")

    with open(tmp_out, "wb") as out_f:
        out_f.write(struct.pack("<Q", len(header_bytes)))
        out_f.write(header_bytes)
        for cpath, per_chunk in chunk_entries:
            with open(cpath, "rb") as src_f:
                for _, _, _, abs_offset, nbytes in per_chunk:
                    src_f.seek(abs_offset)
                    remaining = nbytes
                    while remaining > 0:
                        buf = src_f.read(min(copy_buf_bytes, remaining))
                        if not buf:
                            raise IOError(f"Unexpected EOF while reading {cpath}")
                        out_f.write(buf)
                        remaining -= len(buf)
            if delete_chunks:
                try:
                    cpath.unlink()
                except OSError:
                    pass

    tmp_out.replace(output_path)


def verify_w4a8_checkpoint(
    path: Path,
    num_thinker_layers: int = 20,
    num_experts: int = 256,
    num_connector_layers: int = 28,
    strict_official_counts: bool = True,
) -> dict[str, Any]:
    """Validate keys, dtypes, shapes, comfy_quant JSON payloads, and tokenizer_json."""
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    meta = hdr.pop("__metadata__", {})
    dtypes = Counter(v["dtype"] for v in hdr.values())

    if strict_official_counts:
        if len(hdr) != EXPECTED_OFFICIAL_COUNTS["total_tensors"]:
            raise AssertionError(
                f"Expected {EXPECTED_OFFICIAL_COUNTS['total_tensors']} tensors, got {len(hdr)}"
            )
        if dict(dtypes) != EXPECTED_OFFICIAL_COUNTS["dtypes"]:
            raise AssertionError(
                f"Dtype count mismatch: expected {EXPECTED_OFFICIAL_COUNTS['dtypes']}, got {dict(dtypes)}"
            )

    for forbidden in ("audio_gate", "connector.embed_tokens"):
        bad = [k for k in hdr if forbidden in k]
        if bad:
            raise AssertionError(f"Unexpected forbidden keys found: {bad[:5]}")

    with safe_open(str(path), framework="pt", device="cpu") as sf:
        # Validate tokenizer_json parses cleanly.
        tok_raw = sf.get_tensor("tokenizer_json").numpy().tobytes()
        json.loads(tok_raw.decode("utf-8"))

        # Validate MoE expert banks.
        for layer_idx in range(1, num_thinker_layers):
            for proj in ("gate_up_proj", "down_proj"):
                base = f"thinker.layers.{layer_idx}.mlp.experts.{proj}"
                cq = json.loads(sf.get_tensor(f"{base}.comfy_quant").numpy().tobytes().decode("utf-8"))
                expected_cq = dict(W4A8_COMFY_QUANT_TEMPLATE)
                expected_cq["num_experts"] = num_experts
                if cq != expected_cq:
                    raise AssertionError(f"{base}.comfy_quant mismatch: {cq} != {expected_cq}")
                w = hdr[f"{base}.weight"]
                s_rel = hdr[f"{base}.weight_s_rel"]
                s_ch = hdr[f"{base}.weight_s_channel"]
                cb = hdr[f"{base}.weight_codebook"]
                assert w["dtype"] == "I8" and w["shape"][0] == num_experts
                assert s_rel["dtype"] == "F8_E4M3" and s_rel["shape"][0] == num_experts
                assert s_ch["dtype"] == "F32" and s_ch["shape"][0] == num_experts
                assert cb["dtype"] == "F32" and cb["shape"] == [16]
                cb_t = sf.get_tensor(f"{base}.weight_codebook")
                assert torch.isfinite(cb_t).all(), f"Non-finite codebook in {base}"

        # Validate connector INT8 ConvRot layers.
        for layer_idx in range(num_connector_layers):
            for sub in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ):
                base = f"connector.layers.{layer_idx}.{sub}"
                cq = json.loads(sf.get_tensor(f"{base}.comfy_quant").numpy().tobytes().decode("utf-8"))
                if cq != INT8_COMFY_QUANT_DICT:
                    raise AssertionError(f"{base}.comfy_quant mismatch: {cq}")
                assert hdr[f"{base}.weight"]["dtype"] == "I8"
                assert hdr[f"{base}.weight_scale"]["dtype"] == "F32"

    return {"num_tensors": len(hdr), "dtypes": dict(dtypes), "metadata": meta}


def resolve_devices(spec: str) -> list[torch.device]:
    if spec == "cpu":
        return [torch.device("cpu")]
    if spec == "auto":
        n = torch.cuda.device_count()
        if n > 0:
            return [torch.device(f"cuda:{i}") for i in range(n)]
        return [torch.device("cpu")]
    return [torch.device(part.strip()) for part in spec.split(",") if part.strip()]


def quantize_ming_te_bf16_to_w4a8(
    output_path: Path,
    source_repo: str = DEFAULT_SOURCE_REPO,
    local_dir: Path | None = None,
    work_dir: Path = Path("/tmp/ming_te_w4a8_work"),
    devices: list[torch.device] | None = None,
    hf_token: str | None = None,
    keep_shards: bool = False,
    verify: bool = True,
    num_thinker_layers: int = 20,
    num_experts: int = 256,
    num_connector_layers: int = 28,
    strict_official_counts: bool = True,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    if devices is None:
        devices = resolve_devices("auto")
    print(f"Quantizing {local_dir or source_repo} -> {output_path}", flush=True)
    print(f"Active devices ({len(devices)}): {[str(d) for d in devices]}", flush=True)

    chunks_dir = work_dir / "chunks"
    shards_dir = work_dir / "shards"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    store = ShardStore(source_repo, local_dir, shards_dir, hf_token=hf_token, keep_shards=keep_shards)

    # Read index JSONs (tiny files).
    mllm_index = json.loads(store.fetch("mllm/model.safetensors.index.json").read_text())
    conn_index = json.loads(store.fetch("connector/model.safetensors.index.json").read_text())
    mllm_map: dict[str, str] = mllm_index["weight_map"]
    conn_map: dict[str, str] = conn_index["weight_map"]

    # Group mllm keys into logical units (layer 0..N-1 + misc units by shard) and track shard refcounts.
    mllm_layer_keys: dict[int, list[str]] = defaultdict(list)
    mllm_misc_by_shard: dict[str, list[str]] = defaultdict(list)
    for k, sh in mllm_map.items():
        if k.startswith("model.model.layers."):
            layer_idx = int(k.split(".")[3])
            mllm_layer_keys[layer_idx].append(k)
        else:
            mllm_misc_by_shard[sh].append(k)

    # Order units by their highest shard name so sliding-window shard release happens ASAP.
    mllm_units: list[tuple[str, Any, set[str]]] = []
    for sh, keys in sorted(mllm_misc_by_shard.items()):
        mllm_units.append(("misc", (sh, keys), {sh}))
    for idx in range(num_thinker_layers):
        keys = mllm_layer_keys[idx]
        shards = {mllm_map[k] for k in keys}
        mllm_units.append(("layer", (idx, keys), shards))
    mllm_units.sort(key=lambda u: (max(u[2]), 0 if u[0] == "misc" else 1, u[1][0] if u[0] == "layer" else -1))

    shard_remaining: Counter[str] = Counter()
    for _, _, shs in mllm_units:
        for sh in shs:
            shard_remaining[sh] += 1

    chunk_paths: list[Path] = []
    # Execute sliding-window waves: dispatch up to len(devices) ready units whose shards are downloaded,
    # releasing shards as soon as their refcount reaches zero (at most 2 shards on disk at once!).
    unit_cursor = 0
    while unit_cursor < len(mllm_units):
        # Gather a batch of up to len(devices) units while keeping active shards <= 2 whenever possible.
        batch = []
        batch_shards: set[str] = set()
        while unit_cursor < len(mllm_units) and len(batch) < len(devices):
            u = mllm_units[unit_cursor]
            proposed_shards = batch_shards | u[2]
            if batch and len(proposed_shards) > 2:
                break
            batch.append(u)
            batch_shards = proposed_shards
            unit_cursor += 1

        # Pre-download required shards for this batch.
        for sh in sorted(batch_shards):
            store.fetch(f"mllm/{sh}")

        def _run_mllm_unit(unit_and_dev):
            (kind, payload, _), dev = unit_and_dev
            if kind == "misc":
                sh_name, keys = payload
                cpath = chunks_dir / f"mllm_misc_{sh_name.replace('/', '_')}.safetensors"
                return _process_mllm_misc(keys, mllm_map, store, dev, cpath)
            idx, keys = payload
            cpath = chunks_dir / f"thinker_layer_{idx:02d}.safetensors"
            return _process_thinker_layer(idx, keys, mllm_map, store, dev, cpath, num_experts)

        if len(batch) == 1:
            chunk_paths.append(_run_mllm_unit((batch[0], devices[0])))
        else:
            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                futs = [pool.submit(_run_mllm_unit, (u, devices[i % len(devices)])) for i, u in enumerate(batch)]
                for fut in futs:
                    chunk_paths.append(fut.result())

        # Release finished mllm shards immediately to minimize disk footprint.
        for _, _, shs in batch:
            for sh in shs:
                shard_remaining[sh] -= 1
                if shard_remaining[sh] == 0:
                    store.release(f"mllm/{sh}")

    # Process connector (only 2 shards total, ~6.17 GB) in parallel across devices.
    conn_layer_keys: dict[int, list[str]] = defaultdict(list)
    conn_misc_keys: list[str] = []
    for k in conn_map:
        if k.startswith("model.layers."):
            conn_layer_keys[int(k.split(".")[2])].append(k)
        else:
            conn_misc_keys.append(k)

    conn_shards = sorted(set(conn_map.values()))
    for sh in conn_shards:
        store.fetch(f"connector/{sh}")

    t_conn = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futs = []
        for idx in range(num_connector_layers):
            dev = devices[idx % len(devices)]
            cpath = chunks_dir / f"connector_layer_{idx:02d}.safetensors"
            futs.append(pool.submit(_process_connector_layer, idx, conn_layer_keys[idx], conn_map, store, dev, cpath))
        for fut in futs:
            chunk_paths.append(fut.result())
    print(f"[connector] {num_connector_layers} layers quantized in {time.perf_counter() - t_conn:.1f}s", flush=True)

    # Process connector.norm + mlp + tokenizer_json.
    chunk_paths.append(_process_mlp_and_tokenizer(conn_misc_keys, conn_map, store, chunks_dir / "mlp_and_tok.safetensors"))

    for sh in conn_shards:
        store.release(f"connector/{sh}")

    # Stream-assemble all chunks into the final single safetensors file.
    print(f"Assembling {len(chunk_paths)} chunks into {output_path} ...", flush=True)
    t_asm = time.perf_counter()
    assemble_streaming_safetensors(chunk_paths, output_path, metadata={}, delete_chunks=True)
    print(f"Assembled {output_path} ({output_path.stat().st_size / 1e9:.2f} GB) in {time.perf_counter() - t_asm:.1f}s", flush=True)

    # Clean up temp chunk dir if empty.
    shutil.rmtree(chunks_dir, ignore_errors=True)
    if local_dir is None and not keep_shards:
        shutil.rmtree(shards_dir, ignore_errors=True)

    summary: dict[str, Any] = {
        "output": str(output_path),
        "size_gb": round(output_path.stat().st_size / 1e9, 3),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    if verify:
        vinfo = verify_w4a8_checkpoint(
            output_path,
            num_thinker_layers=num_thinker_layers,
            num_experts=num_experts,
            num_connector_layers=num_connector_layers,
            strict_official_counts=strict_official_counts,
        )
        summary["verified"] = vinfo
        print(f"Verification PASSED: {vinfo}", flush=True)
    return summary


def upload_to_hf(output_path: Path, repo_id: str, hf_token: str | None = None, private: bool = False) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    path_in_repo = f"text_encoders/{output_path.name}"
    print(f"Uploading {output_path} -> hf://{repo_id}/{path_in_repo} ...", flush=True)
    api.upload_file(
        path_or_fileobj=str(output_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="model",
    )
    url = f"https://huggingface.co/{repo_id}/blob/main/{path_in_repo}"
    print(f"Upload complete: {url}", flush=True)
    return url


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quantize official Ming-Image-0.2-Design BF16 text encoder to ComfyUI W4A8.")
    parser.add_argument("--repo-id", default=DEFAULT_SOURCE_REPO, help="HuggingFace source repo with official BF16 shards.")
    parser.add_argument("--local-dir", type=Path, default=None, help="Optional local Ming-Image-0.2-Design directory (no downloads).")
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT_NAME), help="Output .safetensors path.")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/ming_te_w4a8_work"), help="Temp workspace for chunks/shards.")
    parser.add_argument("--devices", default="auto", help="Comma-separated devices (e.g. cuda:0,cuda:1), 'auto', or 'cpu'.")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"), help="HuggingFace token (or set HF_TOKEN).")
    parser.add_argument("--keep-shards", action="store_true", help="Do not delete downloaded shards after quantization.")
    parser.add_argument("--no-verify", action="store_true", help="Skip 1,783-tensor post-assembly verification.")
    parser.add_argument("--upload-repo", default=None, help="Optional HuggingFace repo ID to upload the output to.")
    parser.add_argument("--private", action="store_true", help="Create the HuggingFace upload repo as private.")
    args = parser.parse_args(argv)

    quantize_ming_te_bf16_to_w4a8(
        output_path=args.output,
        source_repo=args.repo_id,
        local_dir=args.local_dir,
        work_dir=args.work_dir,
        devices=resolve_devices(args.devices),
        hf_token=args.hf_token,
        keep_shards=args.keep_shards,
        verify=not args.no_verify,
    )
    if args.upload_repo:
        upload_to_hf(args.output, args.upload_repo, hf_token=args.hf_token, private=args.private)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
