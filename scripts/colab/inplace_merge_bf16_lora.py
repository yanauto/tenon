#!/usr/bin/env python3
"""In-place shard-by-shard PEFT LoRA merger for multi-shard BF16/F16/F32 Hugging Face models.

Why this exists alongside `scripts/release/export_gguf.py`:
- On a 236 GiB Colab VM, naive `PeftModel.merge_and_unload()` duplicates 106 GiB of Qwen4-35B-A3B
  BF16 weights on disk (106 base + 106 merged + 106 GGUF = 318 GiB -> ENOSPC) and risks RAM spikes.
- Our Tenon LoRAs only modify 10 linear projections per layer (0 MoE experts, 0 PLE n-gram shards,
  0 vision tensors). Streaming untouched tensors raw byte-for-byte preserves mixed dtypes (e.g.
  int64 PLE hash constants) bit-for-bit with <256 MiB RAM and only 1 shard (~4 GiB) extra disk.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from tenon.core.io_utils import atomic_write_json, sha256_file
from tenon.core.time_utils import now_cst_iso
from tenon.training.merging import _bf16_bytes_to_f32, _f32_to_bf16_bytes, load_safetensors_numpy

_STREAM_CHUNK_BYTES = 8 * 1024 * 1024


def _resolve_base_tensor_name(lora_prefix: str, weight_map: dict[str, str]) -> str | None:
    """Map a PEFT prefix (`base_model.model.<module>`) to its exact key in the base index."""
    cleaned = lora_prefix
    for lead in ("base_model.model.", "base_model."):
        if cleaned.startswith(lead):
            cleaned = cleaned[len(lead) :]
            break

    candidates = [f"{cleaned}.weight"]
    if cleaned.startswith("model.layers."):
        # VL checkpoints (Qwen3_5/Qwen4MoeForConditionalGeneration) nest text layers under
        # `model.language_model.layers.*`, while CausalLM-trained LoRAs emit `model.layers.*`.
        candidates.append(f"model.language_model.{cleaned[len('model.') :]}.weight")
    elif cleaned.startswith("model.language_model.layers."):
        candidates.append(f"model.{cleaned[len('model.language_model.') :]}.weight")
    elif cleaned.startswith("layers."):
        candidates.append(f"model.{cleaned}.weight")
        candidates.append(f"model.language_model.{cleaned}.weight")

    for cand in candidates:
        if cand in weight_map:
            return cand
    return None


def _collect_lora_pairs(
    adapter_dir: Path,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], float, dict[str, Any]]:
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"Adapter directory must contain adapter_config.json and adapter_model.safetensors: "
            f"{adapter_dir}"
        )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    scale = alpha / math.sqrt(r) if use_rslora else alpha / float(r)

    tensors, _ = load_safetensors_numpy(weights_path)
    grouped: dict[str, dict[str, np.ndarray]] = {}
    for key, arr in tensors.items():
        if key.endswith(".lora_A.weight"):
            grouped.setdefault(key[: -len(".lora_A.weight")], {})["A"] = arr
        elif key.endswith(".lora_B.weight"):
            grouped.setdefault(key[: -len(".lora_B.weight")], {})["B"] = arr
        else:
            raise ValueError(f"Unsupported non-LoRA tensor in adapter: {key!r}")

    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for prefix, parts in sorted(grouped.items()):
        if "A" not in parts or "B" not in parts:
            raise ValueError(f"Incomplete LoRA pair for {prefix!r}: got {sorted(parts)}")
        pairs[prefix] = (parts["A"], parts["B"])
    return pairs, scale, cfg


def _load_weight_map(base_model_dir: Path) -> dict[str, str]:
    index_path = base_model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in idx["weight_map"].items()}

    single = base_model_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(
            f"No model.safetensors.index.json or model.safetensors found in {base_model_dir}"
        )
    with single.open("rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
    return {k: "model.safetensors" for k in hdr if k != "__metadata__"}


def _decode_weight_f32(raw: bytes, dtype: str, shape: tuple[int, ...], name: str) -> np.ndarray:
    if dtype == "BF16":
        return _bf16_bytes_to_f32(raw, shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    raise ValueError(
        f"Refusing to merge LoRA into unsupported base dtype '{dtype}' for tensor '{name}'. "
        "Merge must target native BF16/F16/F32 checkpoints, never FP8."
    )


def _encode_weight_from_f32(arr: np.ndarray, dtype: str) -> bytes:
    if dtype == "BF16":
        return _f32_to_bf16_bytes(arr)
    if dtype == "F16":
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    if dtype == "F32":
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    raise ValueError(f"Unsupported output dtype: {dtype!r}")


def inplace_merge_bf16_lora(
    base_model_dir: str | Path,
    adapter_dir: str | Path,
    *,
    dry_run: bool = False,
    manifest_out: str | Path | None = None,
) -> dict[str, Any]:
    """Apply a PEFT LoRA adapter in-place to affected safetensors shards with zero untouched I/O."""
    base_dir = Path(base_model_dir)
    adp_dir = Path(adapter_dir)
    weight_map = _load_weight_map(base_dir)
    pairs, scale, adp_cfg = _collect_lora_pairs(adp_dir)

    shard_patches: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    unmatched: list[str] = []
    for prefix, ab in pairs.items():
        base_key = _resolve_base_tensor_name(prefix, weight_map)
        if base_key is None:
            unmatched.append(prefix)
            continue
        shard_name = weight_map[base_key]
        shard_patches.setdefault(shard_name, {})[base_key] = ab

    if unmatched:
        raise KeyError(
            f"{len(unmatched)}/{len(pairs)} LoRA layer(s) could not match any base weight in "
            f"{base_dir.name}: {unmatched[:5]}"
        )

    all_shards = sorted(set(weight_map.values()))
    touched_shards = sorted(shard_patches.keys())
    skipped_shards = [s for s in all_shards if s not in shard_patches]

    report: dict[str, Any] = {
        "schema_version": "tenon.inplace_merge.v1",
        "created_at_cst": now_cst_iso(),
        "dry_run": dry_run,
        "base_model_dir": base_dir.name,
        "adapter_dir": adp_dir.name,
        "adapter_sha256": sha256_file(adp_dir / "adapter_model.safetensors"),
        "lora_r": int(adp_cfg["r"]),
        "lora_alpha": float(adp_cfg["lora_alpha"]),
        "use_rslora": bool(adp_cfg.get("use_rslora", False)),
        "scale": scale,
        "matched_lora_layers": len(pairs),
        "total_shards": len(all_shards),
        "touched_shards_count": len(touched_shards),
        "skipped_shards_count": len(skipped_shards),
        "patched_tensors": 0,
        "max_abs_delta": 0.0,
        "shard_stats": [],
    }

    if dry_run:
        return report

    max_abs_delta = 0.0
    patched_total = 0

    for shard_name in touched_shards:
        shard_path = base_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Expected safetensors shard missing: {shard_path}")
        patches = shard_patches[shard_name]

        with shard_path.open("rb") as src:
            hlen_bytes = src.read(8)
            if len(hlen_bytes) != 8:
                raise ValueError(f"Truncated safetensors header: {shard_path}")
            hlen = struct.unpack("<Q", hlen_bytes)[0]
            raw_hdr = src.read(hlen)
            hdr = json.loads(raw_hdr.decode("utf-8"))
            data_start = 8 + hlen

            # Order entries by original byte offset so sequential file reads stay streaming-fast.
            entries: list[tuple[int, int, str, dict[str, Any]]] = []
            for key, info in hdr.items():
                if key == "__metadata__":
                    continue
                start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                entries.append((start, end, key, info))
            entries.sort(key=lambda item: item[0])

            new_hdr: dict[str, Any] = {}
            if "__metadata__" in hdr:
                new_hdr["__metadata__"] = hdr["__metadata__"]
            out_offset = 0
            for start, end, key, info in entries:
                nbytes = end - start
                new_hdr[key] = {
                    "dtype": info["dtype"],
                    "shape": info["shape"],
                    "data_offsets": [out_offset, out_offset + nbytes],
                }
                out_offset += nbytes

            new_hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
            pad = (8 - (len(new_hdr_bytes) % 8)) % 8
            new_hdr_bytes += b" " * pad

            tmp_path = shard_path.with_suffix(shard_path.suffix + ".merge_tmp")
            shard_max_delta = 0.0
            shard_patched = 0
            try:
                with tmp_path.open("wb") as dst:
                    dst.write(struct.pack("<Q", len(new_hdr_bytes)))
                    dst.write(new_hdr_bytes)

                    for start, end, key, info in entries:
                        nbytes = end - start
                        src.seek(data_start + start)
                        if key not in patches:
                            remaining = nbytes
                            while remaining > 0:
                                buf = src.read(min(_STREAM_CHUNK_BYTES, remaining))
                                if not buf:
                                    raise OSError(f"Unexpected EOF copying {key} in {shard_name}")
                                dst.write(buf)
                                remaining -= len(buf)
                            continue

                        raw = src.read(nbytes)
                        if len(raw) != nbytes:
                            raise OSError(f"Short read for {key} in {shard_name}")
                        dtype = str(info["dtype"]).upper()
                        shape = tuple(int(d) for d in info["shape"])
                        base_w = _decode_weight_f32(raw, dtype, shape, key)
                        a_mat, b_mat = patches[key]
                        delta = (b_mat.astype(np.float32) @ a_mat.astype(np.float32)) * np.float32(
                            scale
                        )
                        if delta.shape != base_w.shape:
                            raise ValueError(
                                f"Shape mismatch merging '{key}': base={base_w.shape}, "
                                f"delta={delta.shape}"
                            )
                        merged_w = base_w + delta
                        if not np.isfinite(merged_w).all():
                            raise ValueError(f"Non-finite values produced merging '{key}'")
                        encoded = _encode_weight_from_f32(merged_w, dtype)
                        if len(encoded) != nbytes:
                            raise ValueError(
                                f"Byte size mismatch for '{key}': {len(encoded)} != {nbytes}"
                            )
                        dst.write(encoded)
                        dmax = float(np.max(np.abs(delta)))
                        shard_max_delta = max(shard_max_delta, dmax)
                        max_abs_delta = max(max_abs_delta, dmax)
                        shard_patched += 1
                        patched_total += 1
                    dst.flush()
                tmp_path.replace(shard_path)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink()
                raise

        report["shard_stats"].append(
            {
                "shard": shard_name,
                "patched_tensors": shard_patched,
                "max_abs_delta": round(shard_max_delta, 6),
            }
        )
        print(
            f"[inplace_merge] {shard_name}: patched {shard_patched} tensors "
            f"(max|delta|={shard_max_delta:.6f})",
            flush=True,
        )

    report["patched_tensors"] = patched_total
    report["max_abs_delta"] = round(max_abs_delta, 6)
    if patched_total != len(pairs):
        raise RuntimeError(
            f"Expected to patch {len(pairs)} tensors, actually patched {patched_total}."
        )
    if manifest_out is not None:
        atomic_write_json(Path(manifest_out), report)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model-dir", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--manifest-out", default=None)
    args = ap.parse_args()

    rep = inplace_merge_bf16_lora(
        args.base_model_dir,
        args.adapter_dir,
        dry_run=args.dry_run,
        manifest_out=args.manifest_out,
    )
    print(json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
