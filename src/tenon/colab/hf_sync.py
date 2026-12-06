from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from tenon.colab.client import ColabClient, ColabError

_HOST_PATH_RE = re.compile(r"(/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/)")
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")
_TEXT_EXTS = frozenset({".json", ".jsonl", ".md", ".txt", ".py", ".yaml", ".yml", ".toml", ".sh"})


class SanitizationError(ColabError):
    pass


def scan_directory_for_leaks(directory: str | Path) -> list[str]:
    """Check text files in a release bundle for host-private paths or HF token strings."""
    root = Path(directory)
    findings: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _TEXT_EXTS:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = path.relative_to(root).as_posix()
        if _HOST_PATH_RE.search(text):
            findings.append(f"{rel}: contains host-private user path")
        if _HF_TOKEN_RE.search(text):
            findings.append(f"{rel}: contains Hugging Face token pattern")
    return findings


def assert_sanitized_bundle(directory: str | Path) -> None:
    findings = scan_directory_for_leaks(directory)
    if findings:
        raise SanitizationError(
            "Public release sanitization gate failed:\n- " + "\n- ".join(findings)
        )


def resolve_hf_token(explicit_token: str | None = None) -> str:
    if explicit_token:
        return explicit_token.strip()
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    try:
        from huggingface_hub import get_token

        cached = get_token()
        if cached:
            return cached.strip()
    except Exception:
        pass
    raise ColabError(
        "No HF token available (pass explicit token, set HF_TOKEN, or run `hf auth login`)."
    )


def upload_dir_from_colab(
    client: ColabClient,
    session: str,
    remote_dir: str,
    repo_id: str,
    *,
    private: bool = False,
    repo_type: str = "model",
    commit_message: str = "Upload Tenon defensive adapter & reproducibility bundle",
    token: str | None = None,
    remote_token_path: str = "/content/hf_token",
) -> str:
    """Push a remote Colab directory to Hugging Face without exposing tokens in CLI/logs/git.

    Default `private=False` reflects authorized public Tenon releases; pass `private=True`
    for intermediate staging before verifier pre-public-push sanitization audit.
    """
    resolved_token = resolve_hf_token(token)
    fd, tmp_name = tempfile.mkstemp(prefix=".tenon_hf_tok_", suffix=".tmp")
    local_token_file = Path(tmp_name)
    try:
        os.chmod(local_token_file, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(resolved_token)
            fh.flush()
            os.fsync(fh.fileno())
        client.upload(session, local_token_file, remote_token_path)
    finally:
        # Delete local ephemeral token file immediately regardless of upload result.
        local_token_file.unlink(missing_ok=True)

    private_literal = "True" if private else "False"
    # Remote trap guarantees /content/hf_token deletion on success, error, or signal.
    remote_cmd = f"""set -euo pipefail
trap 'rm -f "{remote_token_path}"' EXIT
chmod 600 "{remote_token_path}"
python3 - <<'PY'
import os, pathlib, re
from huggingface_hub import HfApi

tok_path = pathlib.Path("{remote_token_path}")
token = tok_path.read_text(encoding="utf-8").strip()
folder = pathlib.Path("{remote_dir}")
if not folder.is_dir():
    raise FileNotFoundError(f"Remote upload directory missing: {{folder}}")

if not {private_literal}:
    host_re = re.compile(r"(/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/)")
    tok_re = re.compile(r"\\bhf_[A-Za-z0-9]{{20,}}\\b")
    exts = {{".json", ".jsonl", ".md", ".txt", ".py", ".yaml", ".yml", ".toml", ".sh"}}
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            txt = p.read_text(encoding="utf-8", errors="replace")
            if host_re.search(txt) or tok_re.search(txt):
                raise RuntimeError(f"Sanitization failed before public push: {{p.name}}")

api = HfApi(token=token)
api.create_repo(
    repo_id="{repo_id}", repo_type="{repo_type}", private={private_literal}, exist_ok=True
)
info = api.upload_folder(
    folder_path=str(folder),
    repo_id="{repo_id}",
    repo_type="{repo_type}",
    commit_message={commit_message!r},
)
print(f"[hf_sync] uploaded={{folder}} repo={repo_id} private={private_literal} url={{info}}")
PY
"""
    res = client.rsh(session, remote_cmd, idle_timeout=900)
    if res.returncode != 0:
        raise ColabError(
            f"Remote HF upload to {repo_id} failed (rc={res.returncode}): {res.output}"
        )
    return res.output


def upload_from_colab(
    session: str,
    remote_dir: str,
    repo_id: str,
    *,
    private: bool = False,
    repo_type: str = "model",
    commit_message: str = "Upload Tenon defensive adapter & reproducibility bundle",
    token: str | None = None,
    client: ColabClient | None = None,
) -> str:
    """CLI-friendly entrypoint wrapping `upload_dir_from_colab`."""
    colab_client = client or ColabClient()
    return upload_dir_from_colab(
        colab_client,
        session,
        remote_dir,
        repo_id,
        private=private,
        repo_type=repo_type,
        commit_message=commit_message,
        token=token,
    )
