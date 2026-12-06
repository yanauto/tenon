from __future__ import annotations

import json
import os
import ssl
from pathlib import Path
from typing import Any

import httpx

from tenon.core.io_utils import atomic_write_text


def _build_ssl_context() -> ssl.SSLContext | bool:
    # Agent shells sometimes export a proxy CA bundle that breaks public HF/GitHub TLS.
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return True


def _http_proxy_only() -> str | None:
    """Use HTTP(S) proxy env var if set, skipping SOCKS proxies when `socksio` is absent."""
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = os.environ.get(key)
        if val and val.lower().startswith(("http://", "https://")):
            return val
    return None


def make_http_client(timeout: float = 30.0) -> httpx.Client:
    headers = {"User-Agent": "tenon-dataset-builder/0.1"}
    gh_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"
    # trust_env=False avoids httpx crashing on ALL_PROXY=socks5:// when socksio is uninstalled.
    return httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers=headers,
        verify=_build_ssl_context(),
        trust_env=False,
        proxy=_http_proxy_only(),
    )


def fetch_cached_text(
    url: str,
    cache_path: Path,
    *,
    client: httpx.Client | None = None,
    force: bool = False,
) -> str:
    if cache_path.exists() and not force:
        return cache_path.read_text(encoding="utf-8")
    owns = client is None
    http = client or make_http_client()
    try:
        resp = http.get(url)
        resp.raise_for_status()
        text = resp.text
    finally:
        if owns:
            http.close()
    atomic_write_text(cache_path, text)
    return text


def fetch_cached_bytes(
    url: str,
    cache_path: Path,
    *,
    client: httpx.Client | None = None,
    force: bool = False,
) -> bytes:
    if cache_path.exists() and not force:
        return cache_path.read_bytes()
    owns = client is None
    http = client or make_http_client(timeout=60.0)
    try:
        resp = http.get(url)
        resp.raise_for_status()
        data = resp.content
    finally:
        if owns:
            http.close()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(cache_path)
    return data


def fetch_cached_json(
    url: str,
    cache_path: Path,
    *,
    client: httpx.Client | None = None,
    force: bool = False,
) -> Any:
    return json.loads(fetch_cached_text(url, cache_path, client=client, force=force))
