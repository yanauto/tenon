from __future__ import annotations

from typing import Literal

from tenon.colab.client import ColabClient, ColabError


def bootstrap_colab_env(
    client: ColabClient,
    session: str,
    *,
    remote_repo_dir: str = "/content/tenon",
    vllm_mode: Literal["none", "stable", "nightly"] = "none",
    install_fla: bool = True,
    idle_timeout: int = 900,
) -> str:
    """Run idempotent Colab GPU setup (torchao fix, transformers>=5.26, peft, trl, vLLM)."""
    fla_flag = "1" if install_fla else "0"
    cmd = (
        f"set -euo pipefail; "
        f"INSTALL_VLLM={vllm_mode} INSTALL_FLA={fla_flag} "
        f"bash {remote_repo_dir}/scripts/colab/setup_env.sh {remote_repo_dir}"
    )
    res = client.rsh(session, cmd, idle_timeout=idle_timeout)
    if res.returncode != 0:
        raise ColabError(f"Colab bootstrap failed (rc={res.returncode}):\n{res.output}")
    return res.output
