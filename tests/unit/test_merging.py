from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tenon.core.io_utils import atomic_write_json
from tenon.training.merging import (
    load_safetensors_numpy,
    merge_lora_adapters,
    save_safetensors_numpy,
)
from tenon.training.merging import (
    main as merging_main,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SANITIZE_CHECK_PATH = REPO_ROOT / "scripts" / "release" / "pre_public_sanitize_check.py"


def _make_adapter_dir(
    out_dir: Path,
    *,
    tensors: dict[str, np.ndarray],
    r: int,
    lora_alpha: int,
    target_modules: list[str] | None = None,
    dtype: str = "F32",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors_numpy(out_dir / "adapter_model.safetensors", tensors, dtype=dtype)  # type: ignore[arg-type]
    atomic_write_json(
        out_dir / "adapter_config.json",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
            "r": r,
            "lora_alpha": lora_alpha,
            "lora_dropout": 0.05,
            "target_modules": target_modules or ["q_proj", "v_proj"],
            "use_rslora": False,
        },
    )
    return out_dir


def _reconstruct_deltas(adapter_dir: Path) -> dict[str, np.ndarray]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    tensors, _ = load_safetensors_numpy(adapter_dir / "adapter_model.safetensors")
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    prefixes = sorted({k.rsplit(".lora_", 1)[0] for k in tensors})
    out: dict[str, np.ndarray] = {}
    for pref in prefixes:
        a = tensors[f"{pref}.lora_A.weight"]
        b = tensors[f"{pref}.lora_B.weight"]
        out[pref] = scale * (b @ a)
    return out


def test_safetensors_bf16_f16_f32_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    arr = rng.normal(0.0, 0.5, size=(16, 12)).astype(np.float32)

    for dtype, atol in (("F32", 1e-6), ("F16", 2e-3), ("BF16", 1e-2)):
        path = tmp_path / f"sample_{dtype}.safetensors"
        save_safetensors_numpy(
            path,
            {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": arr},
            dtype=dtype,  # type: ignore[arg-type]
            metadata={"format": "pt"},
        )
        loaded, meta = load_safetensors_numpy(path)
        assert meta["format"] == "pt"
        reloaded = loaded["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
        assert reloaded.shape == arr.shape
        np.testing.assert_allclose(reloaded, arr, atol=atol)


def test_merge_linear_exact_task_arithmetic_mixed_ranks(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    pref = "base_model.model.model.layers.0.self_attn.q_proj"
    a1 = rng.normal(0, 0.3, size=(4, 16)).astype(np.float32)
    b1 = rng.normal(0, 0.3, size=(12, 4)).astype(np.float32)
    a2 = rng.normal(0, 0.3, size=(6, 16)).astype(np.float32)
    b2 = rng.normal(0, 0.3, size=(12, 6)).astype(np.float32)

    d1 = _make_adapter_dir(
        tmp_path / "adp1",
        tensors={f"{pref}.lora_A.weight": a1, f"{pref}.lora_B.weight": b1},
        r=4,
        lora_alpha=8,  # scale = 2.0
    )
    d2 = _make_adapter_dir(
        tmp_path / "adp2",
        tensors={f"{pref}.lora_A.weight": a2, f"{pref}.lora_B.weight": b2},
        r=6,
        lora_alpha=18,  # scale = 3.0
    )

    out_dir, manifest = merge_lora_adapters(
        [d1, d2],
        tmp_path / "merged_linear",
        method="linear",
        weights=[0.6, 0.4],
        target_rank=10,
        target_alpha=20,
        output_dtype="F32",
    )
    assert manifest.method == "linear"
    assert manifest.target_rank == 10
    merged = _reconstruct_deltas(out_dir)[pref]
    expected = 0.6 * (2.0 * (b1 @ a1)) + 0.4 * (3.0 * (b2 @ a2))
    np.testing.assert_allclose(merged, expected, atol=1e-4)


def test_merge_ties_preserves_disjoint_features_and_dare_is_deterministic(tmp_path: Path) -> None:
    pref = "base_model.model.model.layers.0.self_attn.v_proj"
    # Construct two adapters with completely disjoint non-zero support in delta space.
    a1 = np.zeros((2, 8), dtype=np.float32)
    b1 = np.zeros((8, 2), dtype=np.float32)
    a1[0, 0] = 1.0
    b1[0, 0] = 2.0  # delta1[0, 0] = 2.0 * scale(1.0) = 2.0

    a2 = np.zeros((2, 8), dtype=np.float32)
    b2 = np.zeros((8, 2), dtype=np.float32)
    a2[0, 4] = 1.0
    b2[4, 0] = -3.0  # delta2[4, 4] = -3.0 * scale(1.0) = -3.0

    d1 = _make_adapter_dir(
        tmp_path / "t1",
        tensors={f"{pref}.lora_A.weight": a1, f"{pref}.lora_B.weight": b1},
        r=2,
        lora_alpha=2,
    )
    d2 = _make_adapter_dir(
        tmp_path / "t2",
        tensors={f"{pref}.lora_A.weight": a2, f"{pref}.lora_B.weight": b2},
        r=2,
        lora_alpha=2,
    )

    out_ties, _ = merge_lora_adapters(
        [d1, d2],
        tmp_path / "merged_ties",
        method="ties",
        weights=[0.5, 0.5],
        density=1.0,
        target_rank=4,
        output_dtype="F32",
    )
    delta_ties = _reconstruct_deltas(out_ties)[pref]
    # Disjoint merge keeps full un-diluted values for non-conflicting coordinates.
    assert np.isclose(delta_ties[0, 0], 2.0, atol=1e-4)
    assert np.isclose(delta_ties[4, 4], -3.0, atol=1e-4)

    # DARE-TIES determinism check with identical seed.
    out_d1, m1 = merge_lora_adapters(
        [d1, d2],
        tmp_path / "dare_1",
        method="dare_ties",
        weights=[0.5, 0.5],
        density=0.7,
        seed=123,
        output_dtype="F32",
    )
    out_d2, m2 = merge_lora_adapters(
        [d1, d2],
        tmp_path / "dare_2",
        method="dare_ties",
        weights=[0.5, 0.5],
        density=0.7,
        seed=123,
        output_dtype="F32",
    )
    assert m1.merged_adapter_sha256 == m2.merged_adapter_sha256
    assert (out_d1 / "SHA256SUMS.txt").is_file()
    assert (out_d2 / "SHA256SUMS.txt").is_file()


def test_merge_knots_svd_alignment_vllm_parity_and_sanitizer_pass(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    p_q = "base_model.model.model.layers.0.self_attn.q_proj"
    p_v = "base_model.model.model.layers.0.self_attn.v_proj"

    a_q = rng.normal(0, 0.25, size=(4, 16)).astype(np.float32)
    b_q = rng.normal(0, 0.25, size=(16, 4)).astype(np.float32)
    a_v = rng.normal(0, 0.25, size=(4, 16)).astype(np.float32)
    b_v = rng.normal(0, 0.25, size=(16, 4)).astype(np.float32)

    # Identical adapters under KnOTS (density=1.0, weights=[0.5, 0.5]) must reproduce exact delta.
    d1 = _make_adapter_dir(
        tmp_path / "k1",
        tensors={
            f"{p_q}.lora_A.weight": a_q,
            f"{p_q}.lora_B.weight": b_q,
            f"{p_v}.lora_A.weight": a_v,
            f"{p_v}.lora_B.weight": b_v,
        },
        r=4,
        lora_alpha=8,
    )
    # Apply an arbitrary invertible basis rotation Q to prove KnOTS is gauge-invariant!
    q_rot = np.linalg.qr(rng.normal(size=(4, 4)))[0].astype(np.float32)
    d2 = _make_adapter_dir(
        tmp_path / "k2",
        tensors={
            f"{p_q}.lora_A.weight": q_rot.T @ a_q,
            f"{p_q}.lora_B.weight": b_q @ q_rot,
            f"{p_v}.lora_A.weight": q_rot.T @ a_v,
            f"{p_v}.lora_B.weight": b_v @ q_rot,
        },
        r=4,
        lora_alpha=8,
    )

    out_dir, manifest = merge_lora_adapters(
        [d1, d2],
        tmp_path / "merged_knots",
        method="knots",
        weights=[0.5, 0.5],
        density=1.0,
        target_rank=4,
        target_alpha=8,
        output_dtype="F32",
        arch_family="hybrid_moe_ple",
    )
    assert manifest.vllm_parity_passed is True
    assert manifest.merged_layer_count == 2
    reconstructed = _reconstruct_deltas(out_dir)
    np.testing.assert_allclose(reconstructed[p_q], 2.0 * (b_q @ a_q), atol=1e-4)
    np.testing.assert_allclose(reconstructed[p_v], 2.0 * (b_v @ a_v), atol=1e-4)

    # Verify full auditable bundle passes pre_public_sanitize_check Gate 6 (SHA256SUMS.txt).
    spec = importlib.util.spec_from_file_location("tenon_sanitize_merge", SANITIZE_CHECK_PATH)
    assert spec is not None and spec.loader is not None
    san_mod = importlib.util.module_from_spec(spec)
    sys.modules["tenon_sanitize_merge"] = san_mod
    spec.loader.exec_module(san_mod)
    san_rep = san_mod.run_sanitize_check(release_dir=out_dir)
    assert san_rep.passed is True, f"Merged adapter failed sanitizer: {san_rep.findings}"
    assert san_rep.verified_sha256_files == 3


def test_merge_cli_and_validation_errors(tmp_path: Path) -> None:
    pref = "base_model.model.model.layers.0.self_attn.q_proj"
    d1 = _make_adapter_dir(
        tmp_path / "c1",
        tensors={
            f"{pref}.lora_A.weight": np.ones((2, 6), dtype=np.float32),
            f"{pref}.lora_B.weight": np.ones((6, 2), dtype=np.float32),
        },
        r=2,
        lora_alpha=4,
    )
    d2 = _make_adapter_dir(
        tmp_path / "c2",
        tensors={
            f"{pref}.lora_A.weight": np.ones((2, 6), dtype=np.float32) * 0.5,
            f"{pref}.lora_B.weight": np.ones((6, 2), dtype=np.float32),
        },
        r=2,
        lora_alpha=4,
    )
    out_cli = tmp_path / "cli_merged"
    rc = merging_main(
        [
            "--adapters",
            str(d1),
            str(d2),
            "--weights",
            "0.7",
            "0.3",
            "--method",
            "knots",
            "--density",
            "0.8",
            "--out-dir",
            str(out_cli),
        ]
    )
    assert rc == 0
    assert (out_cli / "adapter_model.safetensors").is_file()
    assert (out_cli / "SHA256SUMS.txt").is_file()

    with pytest.raises(ValueError, match="At least 2 adapter"):
        merge_lora_adapters([d1], tmp_path / "bad1")
    with pytest.raises(ValueError, match="Length of weights"):
        merge_lora_adapters([d1, d2], tmp_path / "bad2", weights=[1.0])
