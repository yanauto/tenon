"""Zero-interference LoRA adapter merging (`linear`, `ties`, `dare_ties`, `knots` SVD-aligned).

Operates strictly on PEFT `adapter_model.safetensors` files in pure Python + NumPy (zero local
`torch` dependency; zero base weight modification) and exports complete auditable LoRA bundles
(`adapter_model.safetensors`, `adapter_config.json`, `merge_manifest.json`, `SHA256SUMS.txt`).

References:
- Task Arithmetic (`linear`): Ilharco et al., ICLR 2023.
- TIES-Merging (`ties`): Yadav et al., NeurIPS 2023.
- DARE-TIES (`dare_ties`): Yu et al., ICML 2024.
- KnOTS (`knots`): Stoica et al., "Model Merging with SVD to Tie the Knots", ICLR 2025
  (`arXiv:2410.19735`).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from tenon.core.io_utils import atomic_write_json, atomic_write_text, sha256_file
from tenon.core.time_utils import now_cst_iso
from tenon.training.adapter_export import audit_adapter_vllm_parity

MergeMethod = Literal["linear", "ties", "dare_ties", "knots"]
OutputDtype = Literal["BF16", "F16", "F32"]


class MergeManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tenon.merge.v1"] = "tenon.merge.v1"
    created_at_cst: str = Field(default_factory=now_cst_iso)
    method: MergeMethod
    weights: list[float]
    density: float
    seed: int
    target_rank: int
    target_alpha: float
    output_dtype: OutputDtype
    source_adapters: list[dict[str, Any]]
    merged_adapter_sha256: str
    merged_layer_count: int
    vllm_parity_passed: bool | None = None


def _bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    # Round-to-nearest-even conversion from IEEE-754 float32 to bfloat16.
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    u16 = (rounded >> np.uint32(16)).astype("<u2")
    return u16.tobytes()


def load_safetensors_numpy(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Read a safetensors file directly into float32 NumPy arrays without requiring torch."""
    file_path = Path(path)
    with file_path.open("rb") as fh:
        header_len_bytes = fh.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {file_path}")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header = json.loads(fh.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        raw_blob = fh.read()

    metadata = dict(header.get("__metadata__", {}))
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = str(info["dtype"]).upper()
        shape = tuple(int(dim) for dim in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        chunk = raw_blob[start:end]
        expected_elems = math.prod(shape) if shape else 1
        if dtype == "BF16":
            if len(chunk) != expected_elems * 2:
                raise ValueError(f"Byte length mismatch for BF16 tensor '{name}' in {file_path}")
            tensors[name] = _bf16_bytes_to_f32(chunk, shape)
        elif dtype == "F16":
            tensors[name] = np.frombuffer(chunk, dtype="<f2").reshape(shape).astype(np.float32)
        elif dtype == "F32":
            tensors[name] = np.frombuffer(chunk, dtype="<f4").reshape(shape).copy()
        elif dtype == "F64":
            tensors[name] = np.frombuffer(chunk, dtype="<f8").reshape(shape).astype(np.float32)
        else:
            raise ValueError(
                f"Unsupported safetensors dtype '{dtype}' for LoRA tensor '{name}' "
                f"(file_offset={data_offset + start})."
            )
    return tensors, metadata


def save_safetensors_numpy(
    path: str | Path,
    tensors: dict[str, np.ndarray],
    *,
    dtype: OutputDtype = "BF16",
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write float32 NumPy tensors to a valid Hugging Face safetensors binary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        if dtype == "BF16":
            raw = _f32_to_bf16_bytes(arr)
        elif dtype == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif dtype == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        else:
            raise ValueError(f"Unsupported output dtype: {dtype!r}")
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    tmp_path = target.with_suffix(target.suffix + ".tmp")
    with tmp_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)
        fh.flush()
    tmp_path.replace(target)
    return target


def _parse_lora_key(key: str) -> tuple[str, Literal["A", "B"]] | None:
    for suffix, side in (
        (".lora_A.weight", "A"),
        (".lora_B.weight", "B"),
        (".lora_A.default.weight", "A"),
        (".lora_B.default.weight", "B"),
    ):
        if key.endswith(suffix):
            return key[: -len(suffix)], side
    return None


def _group_lora_pairs(tensors: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    by_prefix: dict[str, dict[str, np.ndarray]] = {}
    for key, arr in tensors.items():
        parsed = _parse_lora_key(key)
        if parsed is None:
            raise ValueError(f"Unexpected non-LoRA tensor key in adapter safetensors: {key!r}")
        prefix, side = parsed
        by_prefix.setdefault(prefix, {})[side] = arr
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for prefix, sides in sorted(by_prefix.items()):
        if "A" not in sides or "B" not in sides:
            raise ValueError(f"Incomplete LoRA pair for prefix {prefix!r}: found {sorted(sides)}")
        a_mat, b_mat = sides["A"], sides["B"]
        if a_mat.ndim != 2 or b_mat.ndim != 2 or b_mat.shape[1] != a_mat.shape[0]:
            raise ValueError(
                f"Incompatible LoRA shapes at {prefix!r}: B={b_mat.shape}, A={a_mat.shape}"
            )
        pairs[prefix] = (a_mat, b_mat)
    if not pairs:
        raise ValueError("Adapter contains zero LoRA tensor pairs.")
    return pairs


def _adapter_scaling(cfg: dict[str, Any], rank: int) -> float:
    alpha = float(cfg.get("lora_alpha", rank))
    if cfg.get("use_rslora"):
        return alpha / math.sqrt(float(rank))
    return alpha / float(rank)


def _factorize_delta_svd(
    delta: np.ndarray,
    *,
    target_rank: int,
    out_scaling: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Factorize a dense delta matrix into (lora_A, lora_B) so out_scaling * B @ A ≈ delta."""
    d_out, d_in = delta.shape
    eff_r = min(target_rank, d_out, d_in)
    u, s, vt = np.linalg.svd(delta.astype(np.float64), full_matrices=False)
    u_r = u[:, :eff_r]
    s_r = np.maximum(s[:eff_r], 0.0)
    vt_r = vt[:eff_r, :]
    sqrt_s = np.sqrt(s_r)

    b_core = (u_r * sqrt_s[None, :]) / out_scaling
    a_core = sqrt_s[:, None] * vt_r

    if eff_r < target_rank:
        b_pad = np.zeros((d_out, target_rank), dtype=np.float32)
        a_pad = np.zeros((target_rank, d_in), dtype=np.float32)
        b_pad[:, :eff_r] = b_core.astype(np.float32)
        a_pad[:eff_r, :] = a_core.astype(np.float32)
        return a_pad, b_pad
    return a_core.astype(np.float32), b_core.astype(np.float32)


def _ties_combine_matrices(
    matrices: list[np.ndarray],
    weights: list[float],
    *,
    density: float,
    apply_dare: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply TIES (Trim, Elect Sign, Disjoint Merge) or DARE-TIES over aligned matrices."""
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")

    processed: list[np.ndarray] = []
    for mat in matrices:
        arr = mat.astype(np.float64, copy=True)
        if apply_dare:
            assert rng is not None
            if density < 1.0:
                keep_mask = rng.random(arr.shape) < density
                arr = np.where(keep_mask, arr / density, 0.0)
        elif density < 1.0:
            flat_abs = np.abs(arr).ravel()
            if flat_abs.size > 0:
                thresh = float(np.quantile(flat_abs, 1.0 - density))
                arr = np.where(np.abs(arr) >= thresh, arr, 0.0)
        processed.append(arr)

    weighted_sum = np.zeros_like(processed[0], dtype=np.float64)
    for w, arr in zip(weights, processed, strict=True):
        weighted_sum += w * arr
    elected_sign = np.sign(weighted_sum)

    num = np.zeros_like(weighted_sum, dtype=np.float64)
    den = np.zeros_like(weighted_sum, dtype=np.float64)
    for w, arr in zip(weights, processed, strict=True):
        weighted = w * arr
        agree = (weighted != 0.0) & (np.sign(weighted) == elected_sign)
        num += np.where(agree, weighted, 0.0)
        den += np.where(agree, abs(w), 0.0)

    # Scale by total weight mass so weights=[0.5, 0.5] preserves expected magnitude cleanly.
    total_w = sum(abs(w) for w in weights)
    disjoint_mean = np.divide(num, den, out=np.zeros_like(num), where=den > 0.0)
    return disjoint_mean * total_w


def _merge_layer_linear_fast(
    pairs: list[tuple[np.ndarray, np.ndarray, float]],
    weights: list[float],
    *,
    target_rank: int,
    out_scaling: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Task Arithmetic merge in O(d * R^2) via stacked thin QR + small-core SVD."""
    b_cols = [
        (w * scale) * b.astype(np.float64)
        for (a, b, scale), w in zip(pairs, weights, strict=True)
    ]
    a_rows = [a.astype(np.float64) for (a, _b, _scale) in pairs]
    b_cat = np.concatenate(b_cols, axis=1)  # (d_out, R)
    a_cat = np.concatenate(a_rows, axis=0)  # (R, d_in)

    q_b, r_b = np.linalg.qr(b_cat, mode="reduced")
    q_a, r_a = np.linalg.qr(a_cat.T, mode="reduced")
    core = r_b @ r_a.T  # (R, R)
    u_c, s_c, vt_c = np.linalg.svd(core, full_matrices=False)

    d_out, d_in = b_cat.shape[0], a_cat.shape[1]
    eff_r = min(target_rank, len(s_c), d_out, d_in)
    sqrt_s = np.sqrt(np.maximum(s_c[:eff_r], 0.0))
    b_core = ((q_b @ u_c[:, :eff_r]) * sqrt_s[None, :]) / out_scaling
    a_core = sqrt_s[:, None] * (vt_c[:eff_r, :] @ q_a.T)

    if eff_r < target_rank:
        b_pad = np.zeros((d_out, target_rank), dtype=np.float32)
        a_pad = np.zeros((target_rank, d_in), dtype=np.float32)
        b_pad[:, :eff_r] = b_core.astype(np.float32)
        a_pad[:eff_r, :] = a_core.astype(np.float32)
        return a_pad, b_pad
    return a_core.astype(np.float32), b_core.astype(np.float32)


def _merge_layer_knots(
    pairs: list[tuple[np.ndarray, np.ndarray, float]],
    weights: list[float],
    *,
    density: float,
    target_rank: int,
    out_scaling: float,
) -> tuple[np.ndarray, np.ndarray]:
    """KnOTS (ICLR 2025, arXiv:2410.19735) exact SVD-aligned LoRA merge in O(d * R^2)."""
    # Form exact shared left-singular basis U of M = [DeltaW_1 || ... || DeltaW_K] via thin QR.
    scaled_bs = [scale * b.astype(np.float64) for (_a, b, scale) in pairs]
    ranks = [b.shape[1] for b in scaled_bs]
    b_cat = np.concatenate(scaled_bs, axis=1)  # (d_out, R)
    q_b, r_b = np.linalg.qr(b_cat, mode="reduced")  # q_b: (d_out, r_eff), r_b: (r_eff, R)

    # Project each DeltaW_k into Q_B's orthonormal subspace: P_k = R_B_slice_k @ A_k (r_eff, d_in).
    r_blocks: list[np.ndarray] = []
    q_a_blocks: list[np.ndarray] = []
    col = 0
    for (a, _b, _scale), r_k in zip(pairs, ranks, strict=True):
        r_slice = r_b[:, col : col + r_k]
        col += r_k
        q_ak, r_ak = np.linalg.qr(a.astype(np.float64).T, mode="reduced")
        r_blocks.append(r_slice @ r_ak.T)
        q_a_blocks.append(q_ak)

    core_horiz = np.concatenate(r_blocks, axis=1)  # (r_eff, sum r_k)
    u_core, _s_core, _vt_core = np.linalg.svd(core_horiz, full_matrices=False)
    u_shared = q_b @ u_core  # Exact shared left-singular basis U of [DeltaW_1 || ... || DeltaW_K]

    # Express every task delta in the aligned shared coordinate basis: Z_k = U^T @ DeltaW_k.
    aligned_coords: list[np.ndarray] = []
    for r_blk, q_ak in zip(r_blocks, q_a_blocks, strict=True):
        z_k = (u_core.T @ r_blk) @ q_ak.T  # (r_eff, d_in)
        aligned_coords.append(z_k)

    z_merged = _ties_combine_matrices(
        aligned_coords,
        weights,
        density=density,
        apply_dare=False,
    )

    # Re-factorize U_shared @ z_merged into rank target_rank via SVD of small (r_eff, d_in) matrix.
    u_z, s_z, vt_z = np.linalg.svd(z_merged, full_matrices=False)
    d_out, d_in = b_cat.shape[0], pairs[0][0].shape[1]
    eff_r = min(target_rank, len(s_z), d_out, d_in)
    sqrt_s = np.sqrt(np.maximum(s_z[:eff_r], 0.0))
    b_core = ((u_shared @ u_z[:, :eff_r]) * sqrt_s[None, :]) / out_scaling
    a_core = sqrt_s[:, None] * vt_z[:eff_r, :]

    if eff_r < target_rank:
        b_pad = np.zeros((d_out, target_rank), dtype=np.float32)
        a_pad = np.zeros((target_rank, d_in), dtype=np.float32)
        b_pad[:, :eff_r] = b_core.astype(np.float32)
        a_pad[:eff_r, :] = a_core.astype(np.float32)
        return a_pad, b_pad
    return a_core.astype(np.float32), b_core.astype(np.float32)


def merge_layer_lora_pairs(
    pairs: list[tuple[np.ndarray, np.ndarray, float]],
    weights: list[float],
    *,
    method: MergeMethod,
    density: float = 0.7,
    target_rank: int,
    out_scaling: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge K per-layer (lora_A, lora_B, scaling) tuples into a single (lora_A, lora_B)."""
    if method == "linear":
        return _merge_layer_linear_fast(
            pairs, weights, target_rank=target_rank, out_scaling=out_scaling
        )
    if method == "knots":
        return _merge_layer_knots(
            pairs,
            weights,
            density=density,
            target_rank=target_rank,
            out_scaling=out_scaling,
        )

    deltas = [
        (scale * (b.astype(np.float64) @ a.astype(np.float64)))
        for (a, b, scale) in pairs
    ]
    merged_delta = _ties_combine_matrices(
        deltas,
        weights,
        density=density,
        apply_dare=(method == "dare_ties"),
        rng=rng,
    )
    return _factorize_delta_svd(merged_delta, target_rank=target_rank, out_scaling=out_scaling)


def merge_lora_adapters(
    adapter_dirs: Sequence[str | Path],
    output_dir: str | Path,
    *,
    method: MergeMethod = "knots",
    weights: Sequence[float] | None = None,
    density: float = 0.7,
    target_rank: int | None = None,
    target_alpha: float | None = None,
    output_dtype: OutputDtype = "BF16",
    seed: int = 42,
    arch_family: str | None = None,
) -> tuple[Path, MergeManifest]:
    """Merge multiple PEFT LoRA adapters into a single auditable, vLLM-ready LoRA bundle."""
    dirs = [Path(d) for d in adapter_dirs]
    if len(dirs) < 2:
        raise ValueError(f"At least 2 adapter directories are required to merge (got {len(dirs)}).")
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")

    resolved_weights = (
        [1.0 / len(dirs)] * len(dirs) if weights is None else [float(w) for w in weights]
    )
    if len(resolved_weights) != len(dirs):
        raise ValueError(
            f"Length of weights ({len(resolved_weights)}) must match adapters ({len(dirs)})."
        )
    if any(not math.isfinite(w) for w in resolved_weights):
        raise ValueError(f"Non-finite merge weight detected: {resolved_weights}")

    loaded_configs: list[dict[str, Any]] = []
    loaded_pairs: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
    source_meta: list[dict[str, Any]] = []

    for adp_dir in dirs:
        cfg_path = adp_dir / "adapter_config.json"
        w_path = adp_dir / "adapter_model.safetensors"
        if not cfg_path.is_file() or not w_path.is_file():
            raise FileNotFoundError(
                f"Expected adapter_config.json and adapter_model.safetensors in {adp_dir}"
            )
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tensors, _ = load_safetensors_numpy(w_path)
        pairs = _group_lora_pairs(tensors)
        loaded_configs.append(cfg)
        loaded_pairs.append(pairs)
        source_meta.append(
            {
                "name": adp_dir.name,
                "r": int(cfg.get("r", next(iter(pairs.values()))[0].shape[0])),
                "lora_alpha": float(cfg.get("lora_alpha", cfg.get("r", 16))),
                "use_rslora": bool(cfg.get("use_rslora", False)),
                "sha256": sha256_file(w_path),
                "layer_count": len(pairs),
            }
        )

    all_prefixes = sorted({p for pairs in loaded_pairs for p in pairs})
    for prefix in all_prefixes:
        shapes = {
            (pairs[prefix][0].shape[1], pairs[prefix][1].shape[0])
            for pairs in loaded_pairs
            if prefix in pairs
        }
        if len(shapes) > 1:
            raise ValueError(
                f"Mismatched base linear dimensions across adapters for {prefix!r}: {shapes}"
            )

    inferred_rank = max(int(m["r"]) for m in source_meta)
    resolved_rank = int(target_rank or inferred_rank)
    resolved_alpha = (
        float(target_alpha)
        if target_alpha is not None
        else float(resolved_rank * 2)
    )
    out_scaling = resolved_alpha / float(resolved_rank)

    rng = np.random.default_rng(seed)
    merged_tensors: dict[str, np.ndarray] = {}

    for prefix in all_prefixes:
        active_pairs: list[tuple[np.ndarray, np.ndarray, float]] = []
        active_weights: list[float] = []
        for pairs, cfg, w in zip(loaded_pairs, loaded_configs, resolved_weights, strict=True):
            if prefix not in pairs:
                continue
            a_mat, b_mat = pairs[prefix]
            scale = _adapter_scaling(cfg, rank=a_mat.shape[0])
            active_pairs.append((a_mat, b_mat, scale))
            active_weights.append(w)

        a_out, b_out = merge_layer_lora_pairs(
            active_pairs,
            active_weights,
            method=method,
            density=density,
            target_rank=resolved_rank,
            out_scaling=out_scaling,
            rng=rng,
        )
        merged_tensors[f"{prefix}.lora_A.weight"] = a_out
        merged_tensors[f"{prefix}.lora_B.weight"] = b_out

    vllm_parity_passed: bool | None = None
    if arch_family is not None:
        parity = audit_adapter_vllm_parity(sorted(merged_tensors.keys()), arch_family)
        vllm_parity_passed = parity.passed
        if not parity.passed:
            raise ValueError(
                f"Merged adapter failed vLLM parity audit: forbidden={parity.forbidden_hits}, "
                f"unsupported={parity.unsupported_vllm_leaves}, prefix={parity.detected_prefix}"
            )

    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    out_weights = save_safetensors_numpy(
        dst / "adapter_model.safetensors",
        merged_tensors,
        dtype=output_dtype,
        metadata={
            "format": "pt",
            "tenon_merge_method": method,
            "tenon_merge_created_at_cst": now_cst_iso(),
        },
    )

    merged_cfg = dict(loaded_configs[0])
    merged_cfg["r"] = resolved_rank
    merged_cfg["lora_alpha"] = (
        int(resolved_alpha) if resolved_alpha.is_integer() else resolved_alpha
    )
    merged_cfg["use_rslora"] = False
    merged_targets = sorted(
        {
            target
            for cfg in loaded_configs
            for target in (cfg.get("target_modules") or [])
        }
    )
    if merged_targets:
        merged_cfg["target_modules"] = merged_targets
    out_cfg = atomic_write_json(dst / "adapter_config.json", merged_cfg)

    manifest = MergeManifest(
        method=method,
        weights=resolved_weights,
        density=density,
        seed=seed,
        target_rank=resolved_rank,
        target_alpha=resolved_alpha,
        output_dtype=output_dtype,
        source_adapters=source_meta,
        merged_adapter_sha256=sha256_file(out_weights),
        merged_layer_count=len(all_prefixes),
        vllm_parity_passed=vllm_parity_passed,
    )
    out_manifest = atomic_write_json(dst / "merge_manifest.json", manifest)

    tracked = [
        ("adapter_config.json", out_cfg),
        ("adapter_model.safetensors", out_weights),
        ("merge_manifest.json", out_manifest),
    ]
    sums = [f"{sha256_file(p)}  {rel}" for rel, p in tracked]
    atomic_write_text(dst / "SHA256SUMS.txt", "\n".join(sums) + "\n")
    return dst, manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Merge multiple PEFT LoRA adapters via Task Arithmetic (linear), TIES, DARE-TIES, "
            "or KnOTS SVD-aligned merging into an auditable vLLM-ready bundle."
        )
    )
    parser.add_argument("--adapters", nargs="+", required=True, help="Input PEFT adapter dirs.")
    parser.add_argument(
        "--weights", nargs="+", type=float, default=None, help="Per-adapter merge weights."
    )
    parser.add_argument(
        "--method",
        choices=("linear", "ties", "dare_ties", "knots"),
        default="knots",
    )
    parser.add_argument("--density", type=float, default=0.7)
    parser.add_argument("--target-rank", type=int, default=None)
    parser.add_argument("--target-alpha", type=float, default=None)
    parser.add_argument("--dtype", choices=("BF16", "F16", "F32"), default="BF16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arch-family", default=None)
    parser.add_argument("--out-dir", required=True, help="Output merged adapter directory.")
    args = parser.parse_args(argv)

    out_dir, manifest = merge_lora_adapters(
        args.adapters,
        args.out_dir,
        method=args.method,
        weights=args.weights,
        density=args.density,
        target_rank=args.target_rank,
        target_alpha=args.target_alpha,
        output_dtype=args.dtype,
        seed=args.seed,
        arch_family=args.arch_family,
    )
    print(
        f"[merging] method={manifest.method} layers={manifest.merged_layer_count} "
        f"r={manifest.target_rank} sha256={manifest.merged_adapter_sha256[:12]} -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
