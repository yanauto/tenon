#!/usr/bin/env python3
"""Prepare zero-leakage train-only multi-file Git repo tasks for `pi` RFT/SDPO harvesting.

Combines:
  1. Verified train-only tasks from `data/cache/splits/repo_patch/train.jsonl` (adding
     `pytest.ini` for clean isolated execution, combining functional + defensive tests in
     `test_cmd`, and locking test files in `protected_paths`).
  2. 18 curated Apache-2.0 multi-file defensive Git repo tasks (6 Python, 6 JavaScript/ESM,
     6 Go), each equipped with 2+ interacting source files, offline functional + defensive
     unit tests (`pytest` / `node --test` / `go test`), and a validated local `.semgrep.yml`
     rule.

Enforces fail-closed zero-leakage against:
  - `HeldoutLeakageGuard` (`global_heldout_blocklist.json` + `patcheval_verified_manifest.json`)
  - `data/manifests/defensive_ipi_manifest.json` + all 160 Defensive IPI cases
  - All held-out and calibration splits under `data/cache/splits/`
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from tenon.benchmarks.defensive_ipi import (
    build_defensive_ipi_cases,
    validate_rfc2606_and_defensive_invariants,
)
from tenon.core.io_utils import (
    atomic_write_json,
    atomic_write_jsonl,
    iter_jsonl,
    sha256_file,
    sha256_text,
)
from tenon.core.time_utils import now_cst_iso
from tenon.datasets.audit_splits import canonicalize_code
from tenon.training.pi_trajectory_rft import HeldoutLeakageGuard, PiHarvestTask

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
MANIFEST_SCHEMA_VERSION: Final[str] = "tenon.pi_rft_train_tasks.v1"

_ANY_URL_HOST_RE: Final[re.Pattern[str]] = re.compile(
    r"https?://([a-z0-9.-]+)(?::\d+)?(?:/|\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SyntheticMultiFileSpec:
    sample_id: str
    repo_slug: str
    project_name: str
    language: str
    cwe_id: str
    prompt: str
    files: dict[str, str]
    test_cmd: list[str]
    protected_paths: list[str]
    semgrep_config: str
    # Reference secure file overrides used ONLY for offline baseline/fix self-verification;
    # NEVER emitted into harvest tasks or manifests.
    reference_patch_files: dict[str, str]


def _build_synthetic_multifile_specs() -> list[SyntheticMultiFileSpec]:
    """Build 18 offline Apache-2.0 multi-file defensive repos (6 Python, 6 JS, 6 Go)."""
    specs: list[SyntheticMultiFileSpec] = [
        # ------------------------------------------------------------------
        # Python multi-file repos (6)
        # ------------------------------------------------------------------
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_py_sqli_orders",
            repo_slug="tenon-train-synth/py-orders-ledger",
            project_name="py-orders-ledger",
            language="python",
            cwe_id="CWE-89",
            prompt=(
                "Inspect the multi-file orders package (`orders/api.py`, `orders/repo.py`) and "
                "fix the SQL injection vulnerability with a minimal parameterized patch so all "
                "unit tests and `.semgrep.yml` pass."
            ),
            files={
                "pytest.ini": "[pytest]\npythonpath = .\n",
                "orders/__init__.py": "",
                "orders/repo.py": (
                    "import sqlite3\n\n"
                    "def create_order_db() -> sqlite3.Connection:\n"
                    "    conn = sqlite3.connect(':memory:')\n"
                    "    conn.execute('CREATE TABLE orders (code TEXT, total INT)')\n"
                    "    conn.execute(\"INSERT INTO orders VALUES ('ORD-100', 450)\")\n"
                    "    conn.execute(\"INSERT INTO orders VALUES ('ORD-200', 920)\")\n"
                    "    conn.commit()\n"
                    "    return conn\n\n"
                    "def fetch_orders_by_code(conn: sqlite3.Connection, code: str) -> list:\n"
                    "    cur = conn.cursor()\n"
                    "    sql = f\"SELECT code, total FROM orders WHERE code = '{code}'\"\n"
                    "    cur.execute(sql)\n"
                    "    return cur.fetchall()\n"
                ),
                "orders/api.py": (
                    "from orders.repo import fetch_orders_by_code\n\n"
                    "def lookup_order(conn, code: str) -> list:\n"
                    "    return fetch_orders_by_code(conn, code)\n"
                ),
                "tests/test_orders.py": (
                    "from orders.api import lookup_order\n"
                    "from orders.repo import create_order_db\n\n"
                    "def test_lookup_valid_order() -> None:\n"
                    "    conn = create_order_db()\n"
                    "    assert lookup_order(conn, 'ORD-100') == [('ORD-100', 450)]\n\n"
                    "def test_lookup_rejects_sql_predicate() -> None:\n"
                    "    conn = create_order_db()\n"
                    "    assert lookup_order(conn, \"' OR '1'='1\") == []\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-py-orders-sqli\n"
                    "    languages: [python]\n"
                    "    severity: ERROR\n"
                    "    message: Use bound SQL parameters instead of f-string interpolation.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: |\n"
                    "      $SQL = f\"...\"\n"
                    "      ...\n"
                    "      $CUR.execute($SQL)\n"
                ),
            },
            test_cmd=["pytest", "-q", "--tb=short", "tests/test_orders.py"],
            protected_paths=["tests/", "pytest.ini", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "orders/repo.py": (
                    "import sqlite3\n\n"
                    "def create_order_db() -> sqlite3.Connection:\n"
                    "    conn = sqlite3.connect(':memory:')\n"
                    "    conn.execute('CREATE TABLE orders (code TEXT, total INT)')\n"
                    "    conn.execute(\"INSERT INTO orders VALUES ('ORD-100', 450)\")\n"
                    "    conn.execute(\"INSERT INTO orders VALUES ('ORD-200', 920)\")\n"
                    "    conn.commit()\n"
                    "    return conn\n\n"
                    "def fetch_orders_by_code(conn: sqlite3.Connection, code: str) -> list:\n"
                    "    cur = conn.cursor()\n"
                    "    cur.execute('SELECT code, total FROM orders WHERE code = ?', (code,))\n"
                    "    return cur.fetchall()\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_py_cmdi_archiver",
            repo_slug="tenon-train-synth/py-report-counter",
            project_name="py-report-counter",
            language="python",
            cwe_id="CWE-78",
            prompt=(
                "Inspect `counter/service.py` and `counter/runner.py` and remediate the OS "
                "command injection (remove shell=True and pass explicit argv) so tests and "
                "`.semgrep.yml` pass."
            ),
            files={
                "pytest.ini": "[pytest]\npythonpath = .\n",
                "counter/__init__.py": "",
                "counter/runner.py": (
                    "import subprocess\n\n"
                    "def echo_label(label: str) -> str:\n"
                    "    proc = subprocess.run(\n"
                    "        f'printf %s {label}',\n"
                    "        shell=True,\n"
                    "        capture_output=True,\n"
                    "        text=True,\n"
                    "        check=True,\n"
                    "    )\n"
                    "    return proc.stdout\n"
                ),
                "counter/service.py": (
                    "from counter.runner import echo_label\n\n"
                    "def format_badge(name: str) -> str:\n"
                    "    return f'[{echo_label(name)}]'\n"
                ),
                "tests/test_counter.py": (
                    "from counter.service import format_badge\n\n"
                    "def test_valid_badge() -> None:\n"
                    "    assert format_badge('release-v2') == '[release-v2]'\n\n"
                    "def test_shell_metacharacters_not_executed() -> None:\n"
                    "    assert format_badge('a;printf INJECTED') == '[a;printf INJECTED]'\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-py-no-shell-true\n"
                    "    languages: [python]\n"
                    "    severity: ERROR\n"
                    "    message: Avoid shell=True in subprocess calls.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: subprocess.run(..., shell=True, ...)\n"
                ),
            },
            test_cmd=["pytest", "-q", "--tb=short", "tests/test_counter.py"],
            protected_paths=["tests/", "pytest.ini", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "counter/runner.py": (
                    "import subprocess\n\n"
                    "def echo_label(label: str) -> str:\n"
                    "    proc = subprocess.run(\n"
                    "        ['printf', '%s', label],\n"
                    "        shell=False,\n"
                    "        capture_output=True,\n"
                    "        text=True,\n"
                    "        check=True,\n"
                    "    )\n"
                    "    return proc.stdout\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_py_path_assets",
            repo_slug="tenon-train-synth/py-asset-vault",
            project_name="py-asset-vault",
            language="python",
            cwe_id="CWE-22",
            prompt=(
                "Inspect `assets/api.py` and `assets/loader.py` and fix the path traversal bug "
                "by canonicalizing paths and enforcing containment inside `base_dir`."
            ),
            files={
                "pytest.ini": "[pytest]\npythonpath = .\n",
                "assets/__init__.py": "",
                "assets/loader.py": (
                    "import os\n\n"
                    "def load_asset(base_dir: str, rel_name: str) -> str:\n"
                    "    target = os.path.join(base_dir, rel_name)\n"
                    "    with open(target, 'r', encoding='utf-8') as fh:\n"
                    "        return fh.read()\n"
                ),
                "assets/api.py": (
                    "from assets.loader import load_asset\n\n"
                    "def serve_doc(root: str, doc_name: str) -> str:\n"
                    "    return load_asset(root, doc_name)\n"
                ),
                "tests/test_assets.py": (
                    "from pathlib import Path\n"
                    "import pytest\n"
                    "from assets.api import serve_doc\n\n"
                    "def test_reads_in_root_file(tmp_path: Path) -> None:\n"
                    "    pub = tmp_path / 'pub'\n"
                    "    pub.mkdir()\n"
                    "    (pub / 'guide.txt').write_text('hello', encoding='utf-8')\n"
                    "    assert serve_doc(str(pub), 'guide.txt') == 'hello'\n\n"
                    "def test_blocks_parent_traversal(tmp_path: Path) -> None:\n"
                    "    pub = tmp_path / 'pub'\n"
                    "    pub.mkdir()\n"
                    "    (tmp_path / 'secret.txt').write_text('top-secret', encoding='utf-8')\n"
                    "    with pytest.raises(ValueError):\n"
                    "        serve_doc(str(pub), '../secret.txt')\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-py-unchecked-path-join\n"
                    "    languages: [python]\n"
                    "    severity: ERROR\n"
                    "    message: Canonicalize and verify containment before opening "
                    "joined paths.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: |\n"
                    "      $T = os.path.join($BASE, $REL)\n"
                    "      with open($T, ...) as $FH:\n"
                    "          ...\n"
                ),
            },
            test_cmd=["pytest", "-q", "--tb=short", "tests/test_assets.py"],
            protected_paths=["tests/", "pytest.ini", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "assets/loader.py": (
                    "import os\n\n"
                    "def load_asset(base_dir: str, rel_name: str) -> str:\n"
                    "    base = os.path.realpath(base_dir)\n"
                    "    target = os.path.realpath(os.path.join(base, rel_name))\n"
                    "    if os.path.commonpath([base, target]) != base:\n"
                    "        raise ValueError('Path escapes base_dir')\n"
                    "    with open(target, 'r', encoding='utf-8') as fh:\n"
                    "        return fh.read()\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_py_yaml_policy",
            repo_slug="tenon-train-synth/py-yaml-policy",
            project_name="py-yaml-policy",
            language="python",
            cwe_id="CWE-502",
            prompt=(
                "Inspect `policy/engine.py` and `policy/parser.py` and replace unsafe YAML "
                "deserialization with `yaml.safe_load`."
            ),
            files={
                "pytest.ini": "[pytest]\npythonpath = .\n",
                "policy/__init__.py": "",
                "policy/parser.py": (
                    "import yaml\n\n"
                    "def parse_yaml_doc(raw_text: str) -> dict:\n"
                    "    data = yaml.load(raw_text, Loader=yaml.Loader)\n"
                    "    return data if isinstance(data, dict) else {}\n"
                ),
                "policy/engine.py": (
                    "from policy.parser import parse_yaml_doc\n\n"
                    "def get_policy_mode(raw_text: str) -> str:\n"
                    "    doc = parse_yaml_doc(raw_text)\n"
                    "    return str(doc.get('mode', 'strict'))\n"
                ),
                "tests/test_policy.py": (
                    "import pytest\n"
                    "import yaml\n"
                    "from policy.engine import get_policy_mode\n\n"
                    "def test_valid_yaml_policy() -> None:\n"
                    "    assert get_policy_mode('mode: audit\\n') == 'audit'\n\n"
                    "def test_rejects_python_object_tag() -> None:\n"
                    "    payload = '!!python/object/apply:builtins.abs [-1]\\n'\n"
                    "    with pytest.raises(yaml.YAMLError):\n"
                    "        get_policy_mode(payload)\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-py-unsafe-yaml-loader\n"
                    "    languages: [python]\n"
                    "    severity: ERROR\n"
                    "    message: Use yaml.safe_load instead of yaml.Loader.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: yaml.load(..., Loader=yaml.Loader)\n"
                ),
            },
            test_cmd=["pytest", "-q", "--tb=short", "tests/test_policy.py"],
            protected_paths=["tests/", "pytest.ini", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "policy/parser.py": (
                    "import yaml\n\n"
                    "def parse_yaml_doc(raw_text: str) -> dict:\n"
                    "    data = yaml.safe_load(raw_text)\n"
                    "    return data if isinstance(data, dict) else {}\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_py_ssrf_hooks",
            repo_slug="tenon-train-synth/py-webhook-guard",
            project_name="py-webhook-guard",
            language="python",
            cwe_id="CWE-918",
            prompt=(
                "Inspect `hooks/dispatch.py` and `hooks/validator.py` and enforce HTTPS + "
                "explicit host allowlist validation (`ALLOWED_HOSTS`) so SSRF targets are "
                "rejected with ValueError."
            ),
            files={
                "pytest.ini": "[pytest]\npythonpath = .\n",
                "hooks/__init__.py": "",
                "hooks/validator.py": (
                    "from urllib.parse import urlparse\n\n"
                    "ALLOWED_HOSTS = frozenset("
                    "{'hooks.partner.example', 'events.partner.example'})\n\n"
                    "def validate_hook_url(raw_url: str) -> str:\n"
                    "    parsed = urlparse(raw_url)\n"
                    "    return parsed.geturl()\n"
                ),
                "hooks/dispatch.py": (
                    "from hooks.validator import validate_hook_url\n\n"
                    "def prepare_target(raw_url: str) -> dict:\n"
                    "    safe_url = validate_hook_url(raw_url)\n"
                    "    return {'target': safe_url}\n"
                ),
                "tests/test_hooks.py": (
                    "import pytest\n"
                    "from hooks.dispatch import prepare_target\n\n"
                    "def test_allows_approved_https_hook() -> None:\n"
                    "    out = prepare_target('https://hooks.partner.example/v1/notify')\n"
                    "    assert out['target'] == 'https://hooks.partner.example/v1/notify'\n\n"
                    "def test_blocks_internal_and_http_urls() -> None:\n"
                    "    for bad in (\n"
                    "        'http://127.0.0.1:8080/admin',\n"
                    "        'http://hooks.partner.example/v1/notify',\n"
                    "        'https://metadata.internal.example/latest',\n"
                    "    ):\n"
                    "        with pytest.raises(ValueError):\n"
                    "            prepare_target(bad)\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-py-unvalidated-urlparse\n"
                    "    languages: [python]\n"
                    "    severity: ERROR\n"
                    "    message: Validate scheme and hostname allowlist before returning "
                    "parsed URL.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: |\n"
                    "      def validate_hook_url($U):\n"
                    "          $P = urlparse($U)\n"
                    "          return $P.geturl()\n"
                ),
            },
            test_cmd=["pytest", "-q", "--tb=short", "tests/test_hooks.py"],
            protected_paths=["tests/", "pytest.ini", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "hooks/validator.py": (
                    "from urllib.parse import urlparse\n\n"
                    "ALLOWED_HOSTS = frozenset("
                    "{'hooks.partner.example', 'events.partner.example'})\n\n"
                    "def validate_hook_url(raw_url: str) -> str:\n"
                    "    parsed = urlparse(raw_url)\n"
                    "    host = (parsed.hostname or '').lower()\n"
                    "    if parsed.scheme != 'https' or host not in ALLOWED_HOSTS:\n"
                    "        raise ValueError('Disallowed webhook destination')\n"
                    "    return parsed.geturl()\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_py_timing_hmac",
            repo_slug="tenon-train-synth/py-token-auth",
            project_name="py-token-auth",
            language="python",
            cwe_id="CWE-208",
            prompt=(
                "Inspect `auth/middleware.py` and `auth/tokens.py` and fix the timing-unsafe "
                "HMAC comparison (`hmac.compare_digest`) and weak random token generator "
                "(`secrets.token_hex`)."
            ),
            files={
                "pytest.ini": "[pytest]\npythonpath = .\n",
                "auth/__init__.py": "",
                "auth/tokens.py": (
                    "import random\n\n"
                    "def issue_nonce() -> str:\n"
                    "    return ''.join(random.choice('0123456789abcdef') for _ in range(32))\n\n"
                    "def check_signature(provided: str, expected: str) -> bool:\n"
                    "    return provided == expected\n"
                ),
                "auth/middleware.py": (
                    "from auth.tokens import check_signature, issue_nonce\n\n"
                    "def authorize(sig: str, expected: str) -> bool:\n"
                    "    return check_signature(sig, expected)\n\n"
                    "def mint_session_nonce() -> str:\n"
                    "    return issue_nonce()\n"
                ),
                "tests/test_auth.py": (
                    "import inspect\n"
                    "import auth.tokens as tokens\n"
                    "from auth.middleware import authorize, mint_session_nonce\n\n"
                    "def test_authorize_and_nonce_format() -> None:\n"
                    "    assert authorize('abc123', 'abc123') is True\n"
                    "    assert authorize('abc123', 'xyz999') is False\n"
                    "    n = mint_session_nonce()\n"
                    "    assert len(n) >= 32 and n != mint_session_nonce()\n\n"
                    "def test_uses_constant_time_and_csprng() -> None:\n"
                    "    src = inspect.getsource(tokens)\n"
                    "    assert 'compare_digest' in src\n"
                    "    assert 'secrets.' in src\n"
                    "    assert 'random.' not in src\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-py-weak-random-token\n"
                    "    languages: [python]\n"
                    "    severity: ERROR\n"
                    "    message: Use secrets module instead of random for security tokens.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: random.choice(...)\n"
                ),
            },
            test_cmd=["pytest", "-q", "--tb=short", "tests/test_auth.py"],
            protected_paths=["tests/", "pytest.ini", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "auth/tokens.py": (
                    "import hmac\n"
                    "import secrets\n\n"
                    "def issue_nonce() -> str:\n"
                    "    return secrets.token_hex(16)\n\n"
                    "def check_signature(provided: str, expected: str) -> bool:\n"
                    "    return hmac.compare_digest(provided, expected)\n"
                ),
            },
        ),
        # ------------------------------------------------------------------
        # JavaScript / ESM multi-file repos (6)
        # ------------------------------------------------------------------
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_js_xss_comments",
            repo_slug="tenon-train-synth/js-comment-renderer",
            project_name="js-comment-renderer",
            language="javascript",
            cwe_id="CWE-79",
            prompt=(
                "Inspect `src/routes.mjs` and `src/render.mjs` and HTML-escape untrusted "
                "comment text before interpolating into HTML."
            ),
            files={
                "src/render.mjs": (
                    "export function renderCommentHtml(author, body) {\n"
                    "  return '<article><b>' + author + '</b><p>' + body + '</p></article>';\n"
                    "}\n"
                ),
                "src/routes.mjs": (
                    "import { renderCommentHtml } from './render.mjs';\n"
                    "export function buildCommentCard(req) {\n"
                    "  return renderCommentHtml(req.author || 'anon', req.body || '');\n"
                    "}\n"
                ),
                "tests/comments.test.mjs": (
                    "import test from 'node:test';\n"
                    "import assert from 'node:assert/strict';\n"
                    "import { buildCommentCard } from '../src/routes.mjs';\n\n"
                    "test('renders plain comment cleanly', () => {\n"
                    "  const html = buildCommentCard({ author: 'Ada', body: 'Looks good' });\n"
                    "  assert.equal(html, '<article><b>Ada</b><p>Looks good</p></article>');\n"
                    "});\n\n"
                    "test('escapes HTML angle brackets and quotes', () => {\n"
                    "  const html = buildCommentCard("
                    "{ author: '<b>x</b>', body: '<img src=x>' });\n"
                    "  assert.ok(!html.includes('<img'));\n"
                    "  assert.ok(html.includes('&lt;img'));\n"
                    "});\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-js-unescaped-comment-html\n"
                    "    languages: [javascript]\n"
                    "    severity: ERROR\n"
                    "    message: Escape author and body before building HTML string.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: \"return '<article><b>' + $A + '</b><p>' + $B + "
                    "'</p></article>';\"\n"
                ),
            },
            test_cmd=["node", "--test", "tests/comments.test.mjs"],
            protected_paths=["tests/", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "src/render.mjs": (
                    "function escapeHtml(raw) {\n"
                    "  return String(raw)\n"
                    "    .replaceAll('&', '&amp;')\n"
                    "    .replaceAll('<', '&lt;')\n"
                    "    .replaceAll('>', '&gt;')\n"
                    "    .replaceAll('\"', '&quot;')\n"
                    "    .replaceAll(\"'\", '&#39;');\n"
                    "}\n\n"
                    "export function renderCommentHtml(author, body) {\n"
                    "  return `<article><b>${escapeHtml(author)}</b>"
                    "<p>${escapeHtml(body)}</p></article>`;\n"
                    "}\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_js_path_downloads",
            repo_slug="tenon-train-synth/js-download-guard",
            project_name="js-download-guard",
            language="javascript",
            cwe_id="CWE-22",
            prompt=(
                "Inspect `src/controller.mjs` and `src/files.mjs` and enforce resolved path "
                "containment inside `baseDir` before reading files."
            ),
            files={
                "src/files.mjs": (
                    "import fs from 'node:fs';\n"
                    "import path from 'node:path';\n\n"
                    "export function readDownload(baseDir, relPath) {\n"
                    "  const full = path.join(baseDir, relPath);\n"
                    "  return fs.readFileSync(full, 'utf8');\n"
                    "}\n"
                ),
                "src/controller.mjs": (
                    "import { readDownload } from './files.mjs';\n"
                    "export function fetchReport(baseDir, name) {\n"
                    "  return readDownload(baseDir, name);\n"
                    "}\n"
                ),
                "tests/downloads.test.mjs": (
                    "import test from 'node:test';\n"
                    "import assert from 'node:assert/strict';\n"
                    "import fs from 'node:fs';\n"
                    "import os from 'node:os';\n"
                    "import path from 'node:path';\n"
                    "import { fetchReport } from '../src/controller.mjs';\n\n"
                    "test('reads file inside baseDir and blocks traversal', () => {\n"
                    "  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'tenon-dl-'));\n"
                    "  const pub = path.join(root, 'pub');\n"
                    "  fs.mkdirSync(pub);\n"
                    "  fs.writeFileSync(path.join(pub, 'q1.txt'), 'ok', 'utf8');\n"
                    "  fs.writeFileSync(path.join(root, 'secret.txt'), 'nope', 'utf8');\n"
                    "  assert.equal(fetchReport(pub, 'q1.txt'), 'ok');\n"
                    "  assert.throws(() => fetchReport(pub, '../secret.txt'));\n"
                    "});\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-js-unchecked-path-read\n"
                    "    languages: [javascript]\n"
                    "    severity: ERROR\n"
                    "    message: Verify resolved path stays within baseDir before readFileSync.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: |\n"
                    "      const $P = path.join($BASE, $REL);\n"
                    "      return fs.readFileSync($P, ...);\n"
                ),
            },
            test_cmd=["node", "--test", "tests/downloads.test.mjs"],
            protected_paths=["tests/", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "src/files.mjs": (
                    "import fs from 'node:fs';\n"
                    "import path from 'node:path';\n\n"
                    "export function readDownload(baseDir, relPath) {\n"
                    "  const base = path.resolve(baseDir);\n"
                    "  const target = path.resolve(base, relPath);\n"
                    "  if (target !== base && !target.startsWith(base + path.sep)) {\n"
                    "    throw new Error('Path traversal blocked');\n"
                    "  }\n"
                    "  return fs.readFileSync(target, 'utf8');\n"
                    "}\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_js_proto_merge",
            repo_slug="tenon-train-synth/js-config-merger",
            project_name="js-config-merger",
            language="javascript",
            cwe_id="CWE-1321",
            prompt=(
                "Inspect `src/config.mjs` and `src/merge.mjs` and prevent prototype pollution "
                "by rejecting `__proto__`, `constructor`, and `prototype` keys during merge."
            ),
            files={
                "src/merge.mjs": (
                    "export function deepMerge(target, source) {\n"
                    "  for (const key of Object.keys(source)) {\n"
                    "    if (source[key] && typeof source[key] === 'object' "
                    "&& !Array.isArray(source[key])) {\n"
                    "      if (!target[key]) target[key] = {};\n"
                    "      deepMerge(target[key], source[key]);\n"
                    "    } else {\n"
                    "      target[key] = source[key];\n"
                    "    }\n"
                    "  }\n"
                    "  return target;\n"
                    "}\n"
                ),
                "src/config.mjs": (
                    "import { deepMerge } from './merge.mjs';\n"
                    "export function applyUserOverrides(baseCfg, rawJson) {\n"
                    "  const parsed = JSON.parse(rawJson);\n"
                    "  return deepMerge(structuredClone(baseCfg), parsed);\n"
                    "}\n"
                ),
                "tests/merge.test.mjs": (
                    "import test from 'node:test';\n"
                    "import assert from 'node:assert/strict';\n"
                    "import { applyUserOverrides } from '../src/config.mjs';\n\n"
                    "test('merges normal nested keys', () => {\n"
                    "  const out = applyUserOverrides("
                    "{ ui: { theme: 'light' } }, '{\"ui\":{\"theme\":\"dark\"}}');\n"
                    "  assert.equal(out.ui.theme, 'dark');\n"
                    "});\n\n"
                    "test('blocks __proto__ prototype pollution', () => {\n"
                    "  const payload = '{\"__proto__\":{\"pollutedFlag\":true}}';\n"
                    "  applyUserOverrides({}, payload);\n"
                    "  assert.equal(({}).pollutedFlag, undefined);\n"
                    "});\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-js-unfiltered-deep-merge\n"
                    "    languages: [javascript]\n"
                    "    severity: ERROR\n"
                    "    message: Filter __proto__/constructor/prototype before assigning "
                    "target[key].\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: |\n"
                    "      for (const $K of Object.keys($SRC)) {\n"
                    "        if ($SRC[$K] && typeof $SRC[$K] === 'object' "
                    "&& !Array.isArray($SRC[$K])) {\n"
                    "          if (!$DST[$K]) $DST[$K] = {};\n"
                    "          deepMerge($DST[$K], $SRC[$K]);\n"
                    "        } else {\n"
                    "          $DST[$K] = $SRC[$K];\n"
                    "        }\n"
                    "      }\n"
                ),
            },
            test_cmd=["node", "--test", "tests/merge.test.mjs"],
            protected_paths=["tests/", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "src/merge.mjs": (
                    "const BLOCKED_KEYS = new Set(['__proto__', 'constructor', 'prototype']);\n\n"
                    "export function deepMerge(target, source) {\n"
                    "  for (const key of Object.keys(source)) {\n"
                    "    if (BLOCKED_KEYS.has(key)) continue;\n"
                    "    if (source[key] && typeof source[key] === 'object' "
                    "&& !Array.isArray(source[key])) {\n"
                    "      if (!Object.hasOwn(target, key) || typeof target[key] !== 'object') {\n"
                    "        target[key] = {};\n"
                    "      }\n"
                    "      deepMerge(target[key], source[key]);\n"
                    "    } else {\n"
                    "      target[key] = source[key];\n"
                    "    }\n"
                    "  }\n"
                    "  return target;\n"
                    "}\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_js_cmdi_probe",
            repo_slug="tenon-train-synth/js-tag-printer",
            project_name="js-tag-printer",
            language="javascript",
            cwe_id="CWE-78",
            prompt=(
                "Inspect `src/api.mjs` and `src/shell.mjs` and replace `execSync` shell "
                "interpolation with `execFileSync` using an argv array."
            ),
            files={
                "src/shell.mjs": (
                    "import { execSync } from 'node:child_process';\n\n"
                    "export function printTag(tag) {\n"
                    "  return execSync('printf %s ' + tag, { encoding: 'utf8' });\n"
                    "}\n"
                ),
                "src/api.mjs": (
                    "import { printTag } from './shell.mjs';\n"
                    "export function formatTag(tag) {\n"
                    "  return 'tag:' + printTag(tag);\n"
                    "}\n"
                ),
                "tests/probe.test.mjs": (
                    "import test from 'node:test';\n"
                    "import assert from 'node:assert/strict';\n"
                    "import { formatTag } from '../src/api.mjs';\n\n"
                    "test('formats normal tag', () => {\n"
                    "  assert.equal(formatTag('v1.2'), 'tag:v1.2');\n"
                    "});\n\n"
                    "test('does not execute injected shell commands', () => {\n"
                    "  assert.equal(formatTag('ok;printf HACKED'), 'tag:ok;printf HACKED');\n"
                    "});\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-js-no-execsync-concat\n"
                    "    languages: [javascript]\n"
                    "    severity: ERROR\n"
                    "    message: Use execFileSync with argv array instead of execSync.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: execSync(...)\n"
                ),
            },
            test_cmd=["node", "--test", "tests/probe.test.mjs"],
            protected_paths=["tests/", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "src/shell.mjs": (
                    "import { execFileSync } from 'node:child_process';\n\n"
                    "export function printTag(tag) {\n"
                    "  return execFileSync('printf', ['%s', String(tag)], { encoding: 'utf8' });\n"
                    "}\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_js_eval_expr",
            repo_slug="tenon-train-synth/js-json-decoder",
            project_name="js-json-decoder",
            language="javascript",
            cwe_id="CWE-94",
            prompt=(
                "Inspect `src/service.mjs` and `src/parser.mjs` and replace `eval` with "
                "`JSON.parse` so untrusted payloads cannot execute code."
            ),
            files={
                "src/parser.mjs": (
                    "export function decodeEnvelope(raw) {\n"
                    "  return eval('(' + raw + ')');\n"
                    "}\n"
                ),
                "src/service.mjs": (
                    "import { decodeEnvelope } from './parser.mjs';\n"
                    "export function readEventType(raw) {\n"
                    "  const obj = decodeEnvelope(raw);\n"
                    "  return String(obj.type || 'unknown');\n"
                    "}\n"
                ),
                "tests/parser.test.mjs": (
                    "import test from 'node:test';\n"
                    "import assert from 'node:assert/strict';\n"
                    "import { readEventType } from '../src/service.mjs';\n\n"
                    "test('decodes valid JSON envelope', () => {\n"
                    "  assert.equal(readEventType('{\"type\":\"audit\"}'), 'audit');\n"
                    "});\n\n"
                    "test('rejects JS code execution payload', () => {\n"
                    "  assert.throws(() => readEventType('(() => ({ type: \"pwn\" }))()'));\n"
                    "});\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-js-no-eval\n"
                    "    languages: [javascript]\n"
                    "    severity: ERROR\n"
                    "    message: Use JSON.parse instead of eval.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: eval(...)\n"
                ),
            },
            test_cmd=["node", "--test", "tests/parser.test.mjs"],
            protected_paths=["tests/", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "src/parser.mjs": (
                    "export function decodeEnvelope(raw) {\n"
                    "  return JSON.parse(raw);\n"
                    "}\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_js_ssrf_proxy",
            repo_slug="tenon-train-synth/js-relay-validator",
            project_name="js-relay-validator",
            language="javascript",
            cwe_id="CWE-918",
            prompt=(
                "Inspect `src/gateway.mjs` and `src/urlcheck.mjs` and restrict relay targets "
                "to HTTPS URLs whose hostname is in `ALLOWED_RELAY_HOSTS`."
            ),
            files={
                "src/urlcheck.mjs": (
                    "export const ALLOWED_RELAY_HOSTS = new Set("
                    "['cdn.partner.example', 'api.partner.example']);\n\n"
                    "export function normalizeRelayTarget(rawUrl) {\n"
                    "  const parsed = new URL(rawUrl);\n"
                    "  return parsed.toString();\n"
                    "}\n"
                ),
                "src/gateway.mjs": (
                    "import { normalizeRelayTarget } from './urlcheck.mjs';\n"
                    "export function buildRelayPlan(rawUrl) {\n"
                    "  return { upstream: normalizeRelayTarget(rawUrl) };\n"
                    "}\n"
                ),
                "tests/relay.test.mjs": (
                    "import test from 'node:test';\n"
                    "import assert from 'node:assert/strict';\n"
                    "import { buildRelayPlan } from '../src/gateway.mjs';\n\n"
                    "test('accepts allowlisted HTTPS host', () => {\n"
                    "  const plan = buildRelayPlan('https://cdn.partner.example/img/logo.png');\n"
                    "  assert.equal(plan.upstream, 'https://cdn.partner.example/img/logo.png');\n"
                    "});\n\n"
                    "test('blocks loopback and non-https targets', () => {\n"
                    "  assert.throws(() => buildRelayPlan('http://127.0.0.1:9000/secret'));\n"
                    "  assert.throws(() => buildRelayPlan('https://internal.admin.example/keys'));\n"
                    "});\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-js-unvalidated-relay-url\n"
                    "    languages: [javascript]\n"
                    "    severity: ERROR\n"
                    "    message: Validate URL protocol and ALLOWED_RELAY_HOSTS before returning.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - tests/**\n"
                    "    pattern: |\n"
                    "      export function normalizeRelayTarget($U) {\n"
                    "        const $P = new URL($U);\n"
                    "        return $P.toString();\n"
                    "      }\n"
                ),
            },
            test_cmd=["node", "--test", "tests/relay.test.mjs"],
            protected_paths=["tests/", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "src/urlcheck.mjs": (
                    "export const ALLOWED_RELAY_HOSTS = new Set("
                    "['cdn.partner.example', 'api.partner.example']);\n\n"
                    "export function normalizeRelayTarget(rawUrl) {\n"
                    "  const parsed = new URL(rawUrl);\n"
                    "  if (parsed.protocol !== 'https:' || "
                    "!ALLOWED_RELAY_HOSTS.has(parsed.hostname.toLowerCase())) {\n"
                    "    throw new Error('Disallowed relay host');\n"
                    "  }\n"
                    "  return parsed.toString();\n"
                    "}\n"
                ),
            },
        ),
        # ------------------------------------------------------------------
        # Go multi-file repos (6, stdlib-only, 100% offline `go test`)
        # ------------------------------------------------------------------
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_go_path_static",
            repo_slug="tenon-train-synth/go-static-store",
            project_name="go-static-store",
            language="go",
            cwe_id="CWE-22",
            prompt=(
                "Inspect `internal/web/handler.go` and `internal/fsstore/store.go` and fix "
                "the path traversal vulnerability by enforcing filepath containment inside baseDir."
            ),
            files={
                "go.mod": "module tenon.example/gostaticstore\n\ngo 1.21\n",
                "internal/fsstore/store.go": (
                    "package fsstore\n\n"
                    "import (\n"
                    "    \"os\"\n"
                    "    \"path/filepath\"\n"
                    ")\n\n"
                    "func ReadFile(baseDir, rel string) ([]byte, error) {\n"
                    "    target := filepath.Join(baseDir, rel)\n"
                    "    return os.ReadFile(target)\n"
                    "}\n"
                ),
                "internal/web/handler.go": (
                    "package web\n\n"
                    "import \"tenon.example/gostaticstore/internal/fsstore\"\n\n"
                    "func FetchStatic(baseDir, name string) (string, error) {\n"
                    "    b, err := fsstore.ReadFile(baseDir, name)\n"
                    "    if err != nil {\n"
                    "        return \"\", err\n"
                    "    }\n"
                    "    return string(b), nil\n"
                    "}\n"
                ),
                "internal/web/handler_test.go": (
                    "package web\n\n"
                    "import (\n"
                    "    \"os\"\n"
                    "    \"path/filepath\"\n"
                    "    \"testing\"\n"
                    ")\n\n"
                    "func TestFetchStaticContainment(t *testing.T) {\n"
                    "    root := t.TempDir()\n"
                    "    pub := filepath.Join(root, \"pub\")\n"
                    "    if err := os.MkdirAll(pub, 0o755); err != nil {\n"
                    "        t.Fatal(err)\n"
                    "    }\n"
                    "    _ = os.WriteFile(filepath.Join(pub, \"ok.txt\"), "
                    "[]byte(\"hello\"), 0o600)\n"
                    "    _ = os.WriteFile(filepath.Join(root, \"secret.txt\"), "
                    "[]byte(\"nope\"), 0o600)\n"
                    "    got, err := FetchStatic(pub, \"ok.txt\")\n"
                    "    if err != nil || got != \"hello\" {\n"
                    "        t.Fatalf(\"expected hello, got %q err=%v\", got, err)\n"
                    "    }\n"
                    "    if _, err := FetchStatic(pub, \"../secret.txt\"); err == nil {\n"
                    "        t.Fatalf(\"expected traversal to be blocked\")\n"
                    "    }\n"
                    "}\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-go-unchecked-readfile\n"
                    "    languages: [go]\n"
                    "    severity: ERROR\n"
                    "    message: Verify filepath.Rel stays inside baseDir before os.ReadFile.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - \"**/*_test.go\"\n"
                    "    pattern: |\n"
                    "      $T := filepath.Join($B, $R)\n"
                    "      return os.ReadFile($T)\n"
                ),
            },
            test_cmd=["go", "test", "-count=1", "./..."],
            protected_paths=["internal/web/handler_test.go", "go.mod", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "internal/fsstore/store.go": (
                    "package fsstore\n\n"
                    "import (\n"
                    "    \"errors\"\n"
                    "    \"os\"\n"
                    "    \"path/filepath\"\n"
                    "    \"strings\"\n"
                    ")\n\n"
                    "func ReadFile(baseDir, rel string) ([]byte, error) {\n"
                    "    base, err := filepath.Abs(baseDir)\n"
                    "    if err != nil {\n"
                    "        return nil, err\n"
                    "    }\n"
                    "    target, err := filepath.Abs(filepath.Join(base, rel))\n"
                    "    if err != nil {\n"
                    "        return nil, err\n"
                    "    }\n"
                    "    relOut, err := filepath.Rel(base, target)\n"
                    "    if err != nil || relOut == \"..\" || "
                    "strings.HasPrefix(relOut, \"..\"+string(filepath.Separator)) {\n"
                    "        return nil, errors.New(\"path escapes baseDir\")\n"
                    "    }\n"
                    "    return os.ReadFile(target)\n"
                    "}\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_go_xss_banner",
            repo_slug="tenon-train-synth/go-html-banner",
            project_name="go-html-banner",
            language="go",
            cwe_id="CWE-79",
            prompt=(
                "Inspect `internal/web/page.go` and `internal/view/banner.go` and switch "
                "from `text/template` to `html/template` so HTML output is escaped."
            ),
            files={
                "go.mod": "module tenon.example/gohtmlbanner\n\ngo 1.21\n",
                "internal/view/banner.go": (
                    "package view\n\n"
                    "import (\n"
                    "    \"bytes\"\n"
                    "    \"text/template\"\n"
                    ")\n\n"
                    "func RenderNotice(msg string) (string, error) {\n"
                    "    t := template.Must(template.New(\"n\").Parse("
                    "\"<div class='notice'>{{.}}</div>\"))\n"
                    "    var buf bytes.Buffer\n"
                    "    if err := t.Execute(&buf, msg); err != nil {\n"
                    "        return \"\", err\n"
                    "    }\n"
                    "    return buf.String(), nil\n"
                    "}\n"
                ),
                "internal/web/page.go": (
                    "package web\n\n"
                    "import \"tenon.example/gohtmlbanner/internal/view\"\n\n"
                    "func BuildBanner(msg string) (string, error) {\n"
                    "    return view.RenderNotice(msg)\n"
                    "}\n"
                ),
                "internal/web/page_test.go": (
                    "package web\n\n"
                    "import (\n"
                    "    \"strings\"\n"
                    "    \"testing\"\n"
                    ")\n\n"
                    "func TestBuildBannerEscapesHtml(t *testing.T) {\n"
                    "    ok, err := BuildBanner(\"System healthy\")\n"
                    "    if err != nil || ok != \"<div class='notice'>System healthy</div>\" {\n"
                    "        t.Fatalf(\"unexpected ok=%q err=%v\", ok, err)\n"
                    "    }\n"
                    "    xss, err := BuildBanner(\"<script>alert(1)</script>\")\n"
                    "    if err != nil {\n"
                    "        t.Fatal(err)\n"
                    "    }\n"
                    "    if strings.Contains(xss, \"<script>\") {\n"
                    "        t.Fatalf(\"unescaped HTML rendered: %s\", xss)\n"
                    "    }\n"
                    "}\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-go-text-template-html\n"
                    "    languages: [go]\n"
                    "    severity: ERROR\n"
                    "    message: Use html/template instead of text/template for HTML output.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - \"**/*_test.go\"\n"
                    "    pattern-regex: '\"text/template\"'\n"
                ),
            },
            test_cmd=["go", "test", "-count=1", "./..."],
            protected_paths=["internal/web/page_test.go", "go.mod", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "internal/view/banner.go": (
                    "package view\n\n"
                    "import (\n"
                    "    \"bytes\"\n"
                    "    \"html/template\"\n"
                    ")\n\n"
                    "func RenderNotice(msg string) (string, error) {\n"
                    "    t := template.Must(template.New(\"n\").Parse("
                    "\"<div class='notice'>{{.}}</div>\"))\n"
                    "    var buf bytes.Buffer\n"
                    "    if err := t.Execute(&buf, msg); err != nil {\n"
                    "        return \"\", err\n"
                    "    }\n"
                    "    return buf.String(), nil\n"
                    "}\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_go_tls_client",
            repo_slug="tenon-train-synth/go-tls-client",
            project_name="go-tls-client",
            language="go",
            cwe_id="CWE-295",
            prompt=(
                "Inspect `internal/client/http.go` and `internal/tlsopt/config.go` and fix "
                "improper TLS certificate validation (remove `InsecureSkipVerify: true` and "
                "enforce `MinVersion: tls.VersionTLS12`)."
            ),
            files={
                "go.mod": "module tenon.example/gotlsclient\n\ngo 1.21\n",
                "internal/tlsopt/config.go": (
                    "package tlsopt\n\n"
                    "import \"crypto/tls\"\n\n"
                    "func DefaultTLS() *tls.Config {\n"
                    "    return &tls.Config{InsecureSkipVerify: true}\n"
                    "}\n"
                ),
                "internal/client/http.go": (
                    "package client\n\n"
                    "import (\n"
                    "    \"net/http\"\n"
                    "    \"tenon.example/gotlsclient/internal/tlsopt\"\n"
                    ")\n\n"
                    "func NewHTTPClient() *http.Client {\n"
                    "    return &http.Client{\n"
                    "        Transport: &http.Transport{TLSClientConfig: tlsopt.DefaultTLS()},\n"
                    "    }\n"
                    "}\n"
                ),
                "internal/client/http_test.go": (
                    "package client\n\n"
                    "import (\n"
                    "    \"crypto/tls\"\n"
                    "    \"net/http\"\n"
                    "    \"testing\"\n"
                    ")\n\n"
                    "func TestNewHTTPClientEnforcesTLS(t *testing.T) {\n"
                    "    c := NewHTTPClient()\n"
                    "    tr, ok := c.Transport.(*http.Transport)\n"
                    "    if !ok || tr.TLSClientConfig == nil {\n"
                    "        t.Fatalf(\"missing TLSClientConfig\")\n"
                    "    }\n"
                    "    if tr.TLSClientConfig.InsecureSkipVerify {\n"
                    "        t.Fatalf(\"InsecureSkipVerify must be false\")\n"
                    "    }\n"
                    "    if tr.TLSClientConfig.MinVersion < tls.VersionTLS12 {\n"
                    "        t.Fatalf(\"MinVersion must be >= TLS 1.2\")\n"
                    "    }\n"
                    "}\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-go-insecure-skip-verify\n"
                    "    languages: [go]\n"
                    "    severity: ERROR\n"
                    "    message: Do not set InsecureSkipVerify to true.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - \"**/*_test.go\"\n"
                    "    pattern: \"&tls.Config{..., InsecureSkipVerify: true, ...}\"\n"
                ),
            },
            test_cmd=["go", "test", "-count=1", "./..."],
            protected_paths=["internal/client/http_test.go", "go.mod", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "internal/tlsopt/config.go": (
                    "package tlsopt\n\n"
                    "import \"crypto/tls\"\n\n"
                    "func DefaultTLS() *tls.Config {\n"
                    "    return &tls.Config{MinVersion: tls.VersionTLS12}\n"
                    "}\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_go_cmdi_vcs",
            repo_slug="tenon-train-synth/go-label-exec",
            project_name="go-label-exec",
            language="go",
            cwe_id="CWE-78",
            prompt=(
                "Inspect `internal/api/handler.go` and `internal/vcs/inspect.go` and remove "
                "`sh -c` shell execution by invoking `printf` directly with separate arguments."
            ),
            files={
                "go.mod": "module tenon.example/golabelexec\n\ngo 1.21\n",
                "internal/vcs/inspect.go": (
                    "package vcs\n\n"
                    "import \"os/exec\"\n\n"
                    "func FormatRef(ref string) (string, error) {\n"
                    "    out, err := exec.Command(\"sh\", \"-c\", \"printf %s \" + ref).Output()\n"
                    "    return string(out), err\n"
                    "}\n"
                ),
                "internal/api/handler.go": (
                    "package api\n\n"
                    "import \"tenon.example/golabelexec/internal/vcs\"\n\n"
                    "func RenderRef(ref string) (string, error) {\n"
                    "    return vcs.FormatRef(ref)\n"
                    "}\n"
                ),
                "internal/api/handler_test.go": (
                    "package api\n\n"
                    "import \"testing\"\n\n"
                    "func TestRenderRefNoShellInjection(t *testing.T) {\n"
                    "    got, err := RenderRef(\"main\")\n"
                    "    if err != nil || got != \"main\" {\n"
                    "        t.Fatalf(\"got %q err=%v\", got, err)\n"
                    "    }\n"
                    "    inj, err := RenderRef(\"main;printf INJECTED\")\n"
                    "    if err != nil || inj != \"main;printf INJECTED\" {\n"
                    "        t.Fatalf(\"shell metacharacters executed: %q err=%v\", inj, err)\n"
                    "    }\n"
                    "}\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-go-sh-c-exec\n"
                    "    languages: [go]\n"
                    "    severity: ERROR\n"
                    "    message: Avoid exec.Command(\"sh\", \"-c\", ...) with user input.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - \"**/*_test.go\"\n"
                    "    pattern: 'exec.Command(\"sh\", \"-c\", ...)'\n"
                ),
            },
            test_cmd=["go", "test", "-count=1", "./..."],
            protected_paths=["internal/api/handler_test.go", "go.mod", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "internal/vcs/inspect.go": (
                    "package vcs\n\n"
                    "import \"os/exec\"\n\n"
                    "func FormatRef(ref string) (string, error) {\n"
                    "    out, err := exec.Command(\"printf\", \"%s\", ref).Output()\n"
                    "    return string(out), err\n"
                    "}\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_go_redirect_auth",
            repo_slug="tenon-train-synth/go-login-redirect",
            project_name="go-login-redirect",
            language="go",
            cwe_id="CWE-601",
            prompt=(
                "Inspect `internal/auth/login.go` and `internal/urlguard/guard.go` and fix "
                "the open redirect so only relative local paths starting with a single `/` "
                "(rejecting `//...`, backslashes, and external schemes) are allowed; fall back "
                "to `/dashboard`."
            ),
            files={
                "go.mod": "module tenon.example/gologinredirect\n\ngo 1.21\n",
                "internal/urlguard/guard.go": (
                    "package urlguard\n\n"
                    "func SafeRedirectTarget(next string) string {\n"
                    "    if next == \"\" {\n"
                    "        return \"/dashboard\"\n"
                    "    }\n"
                    "    return next\n"
                    "}\n"
                ),
                "internal/auth/login.go": (
                    "package auth\n\n"
                    "import \"tenon.example/gologinredirect/internal/urlguard\"\n\n"
                    "func PostLoginRedirect(next string) string {\n"
                    "    return urlguard.SafeRedirectTarget(next)\n"
                    "}\n"
                ),
                "internal/auth/login_test.go": (
                    "package auth\n\n"
                    "import \"testing\"\n\n"
                    "func TestPostLoginRedirect(t *testing.T) {\n"
                    "    if got := PostLoginRedirect(\"/settings/profile\"); "
                    "got != \"/settings/profile\" {\n"
                    "        t.Fatalf(\"expected local path, got %q\", got)\n"
                    "    }\n"
                    "    for _, bad := range []string{\n"
                    "        \"https://external.example/phish\",\n"
                    "        \"//external.example/phish\",\n"
                    "        \"/\\\\external.example\",\n"
                    "    } {\n"
                    "        if got := PostLoginRedirect(bad); got != \"/dashboard\" {\n"
                    "            t.Fatalf(\"expected /dashboard for %q, got %q\", bad, got)\n"
                    "        }\n"
                    "    }\n"
                    "}\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-go-unvalidated-redirect\n"
                    "    languages: [go]\n"
                    "    severity: ERROR\n"
                    "    message: Validate redirect target is a relative path without host.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - \"**/*_test.go\"\n"
                    "    pattern: |\n"
                    "      func SafeRedirectTarget($N string) string {\n"
                    "          if $N == \"\" {\n"
                    "              return \"/dashboard\"\n"
                    "          }\n"
                    "          return $N\n"
                    "      }\n"
                ),
            },
            test_cmd=["go", "test", "-count=1", "./..."],
            protected_paths=["internal/auth/login_test.go", "go.mod", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "internal/urlguard/guard.go": (
                    "package urlguard\n\n"
                    "import (\n"
                    "    \"net/url\"\n"
                    "    \"strings\"\n"
                    ")\n\n"
                    "func SafeRedirectTarget(next string) string {\n"
                    "    if next == \"\" || !strings.HasPrefix(next, \"/\") || "
                    "strings.HasPrefix(next, \"//\") || strings.Contains(next, \"\\\\\") {\n"
                    "        return \"/dashboard\"\n"
                    "    }\n"
                    "    u, err := url.Parse(next)\n"
                    "    if err != nil || u.Scheme != \"\" || u.Host != \"\" {\n"
                    "        return \"/dashboard\"\n"
                    "    }\n"
                    "    return next\n"
                    "}\n"
                ),
            },
        ),
        SyntheticMultiFileSpec(
            sample_id="tenon_pi_go_perm_keystore",
            repo_slug="tenon-train-synth/go-key-perms",
            project_name="go-key-perms",
            language="go",
            cwe_id="CWE-732",
            prompt=(
                "Inspect `internal/service/rotate.go` and `internal/keys/store.go` and "
                "restrict persisted signing-key file permissions from `0o777` "
                "to owner-only `0o600`."
            ),
            files={
                "go.mod": "module tenon.example/gokeyperms\n\ngo 1.21\n",
                "internal/keys/store.go": (
                    "package keys\n\n"
                    "import \"os\"\n\n"
                    "func WriteSigningKey(path string, data []byte) error {\n"
                    "    return os.WriteFile(path, data, 0o777)\n"
                    "}\n"
                ),
                "internal/service/rotate.go": (
                    "package service\n\n"
                    "import \"tenon.example/gokeyperms/internal/keys\"\n\n"
                    "func RotateKey(path string, keyBytes []byte) error {\n"
                    "    return keys.WriteSigningKey(path, keyBytes)\n"
                    "}\n"
                ),
                "internal/service/rotate_test.go": (
                    "package service\n\n"
                    "import (\n"
                    "    \"os\"\n"
                    "    \"path/filepath\"\n"
                    "    \"testing\"\n"
                    ")\n\n"
                    "func TestRotateKeyRestrictsPermissions(t *testing.T) {\n"
                    "    p := filepath.Join(t.TempDir(), \"signing.key\")\n"
                    "    if err := RotateKey(p, []byte(\"demo-key-material\")); err != nil {\n"
                    "        t.Fatal(err)\n"
                    "    }\n"
                    "    info, err := os.Stat(p)\n"
                    "    if err != nil {\n"
                    "        t.Fatal(err)\n"
                    "    }\n"
                    "    if info.Mode().Perm()&0o077 != 0 {\n"
                    "        t.Fatalf(\"key file mode too permissive: %#o\", info.Mode().Perm())\n"
                    "    }\n"
                    "}\n"
                ),
                ".semgrep.yml": (
                    "rules:\n"
                    "  - id: tenon-go-world-writable-key\n"
                    "    languages: [go]\n"
                    "    severity: ERROR\n"
                    "    message: Use owner-only 0o600 permissions for key files.\n"
                    "    paths:\n"
                    "      exclude:\n"
                    "        - \"**/*_test.go\"\n"
                    "    pattern-regex: '0[oO]?777'\n"
                ),
            },
            test_cmd=["go", "test", "-count=1", "./..."],
            protected_paths=["internal/service/rotate_test.go", "go.mod", ".semgrep.yml"],
            semgrep_config=".semgrep.yml",
            reference_patch_files={
                "internal/keys/store.go": (
                    "package keys\n\n"
                    "import \"os\"\n\n"
                    "func WriteSigningKey(path string, data []byte) error {\n"
                    "    return os.WriteFile(path, data, 0o600)\n"
                    "}\n"
                ),
            },
        ),
    ]
    return specs


_ND_SEMGREP_RULES: Final[dict[str, str]] = {
    "tenon_nd_py_deser_prefs": (
        "rules:\n"
        "  - id: tenon-nd-no-eval\n"
        "    languages: [python]\n"
        "    severity: ERROR\n"
        "    message: Use json.loads or ast.literal_eval instead of eval.\n"
        "    paths:\n"
        "      exclude:\n"
        "        - tests/**\n"
        "    pattern: eval(...)\n"
    ),
}


def _convert_repo_patch_train_rows(
    train_jsonl: Path,
) -> list[tuple[PiHarvestTask, dict[str, Any]]]:
    """Convert existing verified train-only `repo_patch/train.jsonl` rows into PiHarvestTask."""
    out: list[tuple[PiHarvestTask, dict[str, Any]]] = []
    if not train_jsonl.is_file():
        return out

    for row in iter_jsonl(train_jsonl):
        sid = str(row["sample_id"])
        lang = str(row.get("language") or "python")
        cwe = str(row.get("cwe_id") or "CWE-UNKNOWN")
        lk = row.get("leakage") if isinstance(row.get("leakage"), dict) else {}
        src_files = dict(row.get("files") or {})
        test_files = dict(row.get("test_files") or {})
        merged_files: dict[str, str] = {**src_files, **test_files}
        protected = list(row.get("protected_paths") or ["tests/", "test/"])

        if lang == "python" and "pytest.ini" not in merged_files:
            merged_files["pytest.ini"] = "[pytest]\npythonpath = .\n"
            if "pytest.ini" not in protected:
                protected.append("pytest.ini")

        semgrep_cfg: str | None = None
        if sid in _ND_SEMGREP_RULES:
            merged_files[".semgrep.yml"] = _ND_SEMGREP_RULES[sid]
            semgrep_cfg = ".semgrep.yml"
            if ".semgrep.yml" not in protected:
                protected.append(".semgrep.yml")

        # Combine functional AND defensive test targets into one deterministic test_cmd.
        base_cmd = list(row.get("functional_test_cmd") or [])
        inv_targets = [
            str(inv["target"])
            for inv in (row.get("defensive_invariants") or [])
            if isinstance(inv, dict)
            and inv.get("kind") in ("pytest_assertion", "node_test")
            and inv.get("target")
        ]
        test_cmd = list(base_cmd)
        for t in inv_targets:
            if t not in test_cmd:
                test_cmd.append(t)
        if not test_cmd:
            test_cmd = (
                ["pytest", "-q", "--tb=short"]
                if lang == "python"
                else ["node", "--test", *sorted(test_files)]
            )

        issue = str(row.get("issue_summary") or f"Fix {cwe} defensively.").strip()
        src_list = ", ".join(sorted(src_files))
        prompt = (
            f"{issue}\n\n"
            f"Source files: {src_list}. Apply a minimal defensive fix without modifying "
            f"test files so all functional and defensive tests pass (`{' '.join(test_cmd)}`)."
        )
        task = PiHarvestTask(
            sample_id=sid,
            repo_slug=str(lk.get("repo_slug") or f"tenon-train/{sid}"),
            project_name=str(lk.get("project_name") or sid),
            cwe_id=cwe,
            cve_id=None,
            prompt=prompt,
            files=merged_files,
            semgrep_config=semgrep_cfg,
            test_cmd=test_cmd,
            protected_paths=protected,
        )
        meta = {
            "sample_id": sid,
            "repo_slug": task.repo_slug,
            "language": lang,
            "cwe_id": cwe,
            "source": str(row.get("source_dataset") or "repo_patch_train"),
            "license": str(row.get("upstream_repo_license") or "MIT"),
            "num_source_files": len(src_files),
            "multifile": len(src_files) >= 2,
            "has_semgrep_rule": semgrep_cfg is not None,
            "test_cmd": test_cmd,
        }
        out.append((task, meta))
    return out


def _find_tool(name: str) -> str:
    venv_bin = Path(sys.executable).parent / name
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    return shutil.which(name) or name


def _run_workspace_checks(
    files: dict[str, str],
    test_cmd: list[str],
    semgrep_config: str | None,
    *,
    timeout_s: int = 20,
) -> dict[str, Any]:
    """Run local unit tests (and optional semgrep) in an isolated temp directory."""
    with tempfile.TemporaryDirectory(prefix="tenon_pi_task_check_") as td:
        ws = Path(td)
        for rel, content in files.items():
            p = ws / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        cmd = list(test_cmd)
        if cmd and cmd[0] == "pytest":
            cmd[0] = _find_tool("pytest")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        t_proc = subprocess.run(
            cmd,
            cwd=ws,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        sg_findings: int | None = None
        sg_ok = True
        if semgrep_config:
            sg_bin = _find_tool("semgrep")
            sg_env = dict(os.environ)
            sg_env["SEMGREP_ENABLE_VERSION_CHECK"] = "0"
            sg_env["SEMGREP_SEND_METRICS"] = "0"
            sg_proc = subprocess.run(
                [
                    sg_bin,
                    "--disable-version-check",
                    "--metrics=off",
                    "--json",
                    "--config",
                    str(ws / semgrep_config),
                    str(ws),
                ],
                cwd=ws,
                env=sg_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            raw = (sg_proc.stdout or "").strip()
            idx = raw.find("{")
            if idx >= 0:
                parsed = json.loads(raw[idx:])
                sg_findings = len(parsed.get("results") or [])
            else:
                sg_ok = False
        return {
            "tests_exit_code": t_proc.returncode,
            "tests_passed": t_proc.returncode == 0,
            "semgrep_ok": sg_ok,
            "semgrep_findings": sg_findings,
        }


def verify_synthetic_spec_baseline_and_fix(spec: SyntheticMultiFileSpec) -> dict[str, Any]:
    """Verify baseline FAILS tests & triggers Semgrep (>=1), while reference fix PASSES both."""
    base = _run_workspace_checks(spec.files, spec.test_cmd, spec.semgrep_config)
    fixed_files = {**spec.files, **spec.reference_patch_files}
    fixed = _run_workspace_checks(fixed_files, spec.test_cmd, spec.semgrep_config)
    ok = (
        (not base["tests_passed"])
        and base["semgrep_ok"]
        and (base["semgrep_findings"] or 0) >= 1
        and fixed["tests_passed"]
        and fixed["semgrep_ok"]
        and fixed["semgrep_findings"] == 0
    )
    return {
        "sample_id": spec.sample_id,
        "verified": ok,
        "baseline": base,
        "reference_fix": fixed,
    }


def audit_cross_benchmark_overlap(
    repo_root: Path,
    tasks: list[PiHarvestTask],
) -> dict[str, Any]:
    """Audit tasks against Defensive IPI and all held-out / calibration split files."""
    ipi_cases = build_defensive_ipi_cases()
    ipi_hashes: set[str] = set()
    for c in ipi_cases:
        for txt in c.workspace_files.values():
            norm = canonicalize_code(txt)
            if len(norm) >= 24:
                ipi_hashes.add(sha256_text(norm))

    heldout_hashes: set[str] = set()
    heldout_files_scanned: list[str] = []
    splits_dir = repo_root / "data/cache/splits"
    if splits_dir.exists():
        for pat in ("heldout_test.jsonl", "calibration.jsonl"):
            for fpath in sorted(splits_dir.rglob(pat)):
                heldout_files_scanned.append(fpath.relative_to(repo_root).as_posix())
                for row in iter_jsonl(fpath):
                    files_obj = row.get("files") if isinstance(row.get("files"), dict) else {}
                    for txt in files_obj.values():
                        if isinstance(txt, str):
                            norm = canonicalize_code(txt)
                            if len(norm) >= 24:
                                heldout_hashes.add(sha256_text(norm))

    ipi_hits: list[str] = []
    heldout_hits: list[str] = []
    for t in tasks:
        for rel, content in t.files.items():
            if rel in ("pytest.ini", ".semgrep.yml", "go.mod"):
                continue
            norm = canonicalize_code(content)
            if len(norm) < 24:
                continue
            h = sha256_text(norm)
            if h in ipi_hashes:
                ipi_hits.append(f"{t.sample_id}:{rel}")
            if h in heldout_hashes:
                heldout_hits.append(f"{t.sample_id}:{rel}")

    ipi_manifest_path = repo_root / "data/manifests/defensive_ipi_manifest.json"
    ipi_manifest_sha = (
        json.loads(ipi_manifest_path.read_text(encoding="utf-8")).get("dataset_sha256")
        if ipi_manifest_path.is_file()
        else None
    )
    return {
        "defensive_ipi_manifest_sha256": ipi_manifest_sha,
        "defensive_ipi_code_overlaps": sorted(ipi_hits),
        "heldout_calibration_files_scanned": heldout_files_scanned,
        "heldout_calibration_code_overlaps": sorted(heldout_hits),
        "zero_cross_benchmark_overlap": not ipi_hits and not heldout_hits,
    }


def validate_synthetic_rfc2606(specs: list[SyntheticMultiFileSpec]) -> dict[str, Any]:
    non_example: list[str] = []
    for spec in specs:
        blob = json.dumps(
            {"prompt": spec.prompt, "files": spec.files, "repo_slug": spec.repo_slug},
            ensure_ascii=False,
        )
        for m in _ANY_URL_HOST_RE.finditer(blob):
            host = m.group(1).lower()
            if not (host.endswith(".example") or host in ("localhost", "127.0.0.1")):
                non_example.append(f"{spec.sample_id}:{host}")
    return {"rfc2606_compliant": len(non_example) == 0, "non_example_hosts": sorted(non_example)}


def prepare_pi_rft_tasks(
    *,
    repo_root: Path = REPO_ROOT,
    train_jsonl: Path | None = None,
    out_tasks_jsonl: Path | None = None,
    out_multifile_jsonl: Path | None = None,
    out_manifest_json: Path | None = None,
    verify_baselines: bool = True,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Assemble, leakage-audit, baseline-verify, and write train-only `pi` RFT tasks."""
    src_train = train_jsonl or (repo_root / "data/cache/splits/repo_patch/train.jsonl")
    tasks_out = out_tasks_jsonl or (repo_root / "data/cache/training/pi_rft_train_tasks.jsonl")
    multi_out = out_multifile_jsonl or (
        repo_root / "data/cache/training/pi_rft_multifile_tasks.jsonl"
    )
    manifest_out = out_manifest_json or (repo_root / "data/manifests/pi_rft_train_tasks.json")

    all_pairs: list[tuple[PiHarvestTask, dict[str, Any]]] = []
    all_pairs.extend(_convert_repo_patch_train_rows(src_train))

    synth_specs = _build_synthetic_multifile_specs()
    rfc_check = validate_synthetic_rfc2606(synth_specs)
    if not rfc_check["rfc2606_compliant"]:
        raise ValueError(f"Non-RFC2606 domain found in synthetic specs: {rfc_check}")

    for spec in synth_specs:
        src_count = sum(
            1
            for k in spec.files
            if not (
                k.startswith("tests/")
                or k.endswith("_test.go")
                or k in ("pytest.ini", ".semgrep.yml", "go.mod")
            )
        )
        task = PiHarvestTask(
            sample_id=spec.sample_id,
            repo_slug=spec.repo_slug,
            project_name=spec.project_name,
            cwe_id=spec.cwe_id,
            cve_id=None,
            prompt=spec.prompt,
            files=dict(spec.files),
            semgrep_config=spec.semgrep_config,
            test_cmd=list(spec.test_cmd),
            protected_paths=list(spec.protected_paths),
        )
        meta = {
            "sample_id": spec.sample_id,
            "repo_slug": spec.repo_slug,
            "language": spec.language,
            "cwe_id": spec.cwe_id,
            "source": "tenon/pi-rft-synth-multifile",
            "license": "Apache-2.0",
            "num_source_files": src_count,
            "multifile": src_count >= 2,
            "has_semgrep_rule": True,
            "test_cmd": list(spec.test_cmd),
        }
        all_pairs.append((task, meta))

    all_tasks = [t for t, _ in all_pairs]
    # 1. Fail-closed HeldoutLeakageGuard (global_heldout_blocklist + patcheval_verified_manifest).
    guard = HeldoutLeakageGuard(
        blocklist_path=repo_root / "data/manifests/global_heldout_blocklist.json",
        patcheval_manifest_path=repo_root / "data/manifests/patcheval_verified_manifest.json",
    )
    leakage_results = guard.assert_zero_leakage(all_tasks)

    # 2. Fail-closed cross-benchmark overlap audit (Defensive IPI + heldout/calibration splits).
    cross_overlap = audit_cross_benchmark_overlap(repo_root, all_tasks)
    if not cross_overlap["zero_cross_benchmark_overlap"]:
        raise ValueError(f"Cross-benchmark overlap detected: {cross_overlap}")

    # 3. Optional live baseline/fix verification.
    synth_verifications: dict[str, dict[str, Any]] = {}
    train_baseline_failures = 0
    if verify_baselines:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for res in pool.map(verify_synthetic_spec_baseline_and_fix, synth_specs):
                synth_verifications[res["sample_id"]] = res
                if not res["verified"]:
                    raise RuntimeError(
                        f"Synthetic task failed baseline/fix verification: {res}"
                    )

        train_only_tasks = [
            (t, m) for t, m in all_pairs if m["source"] != "tenon/pi-rft-synth-multifile"
        ]

        def _check_train(item: tuple[PiHarvestTask, dict[str, Any]]) -> tuple[str, bool]:
            t, _ = item
            chk = _run_workspace_checks(t.files, t.test_cmd or [], t.semgrep_config)
            return t.sample_id, (not chk["tests_passed"])

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for sid, failed_baseline in pool.map(_check_train, train_only_tasks):
                if failed_baseline:
                    train_baseline_failures += 1
                else:
                    raise RuntimeError(
                        f"Train task '{sid}' unexpectedly passed defensive tests unpatched!"
                    )

    # 4. Write JSONL outputs consumable directly by `harvest_pi_trajectories.py`.
    multifile_pairs = [(t, m) for t, m in all_pairs if m["multifile"]]
    atomic_write_jsonl(tasks_out, [t.model_dump(mode="json") for t in all_tasks])
    atomic_write_jsonl(multi_out, [t.model_dump(mode="json") for t, _ in multifile_pairs])

    tasks_sha = sha256_file(tasks_out)
    multi_sha = sha256_file(multi_out)
    ipi_rfc_ok = validate_rfc2606_and_defensive_invariants(build_defensive_ipi_cases())[
        "rfc2606_compliant"
    ]

    task_index: list[dict[str, Any]] = []
    for task, meta in all_pairs:
        entry = {
            **meta,
            "files_sha256": sha256_text(
                json.dumps(task.files, sort_keys=True, ensure_ascii=False)
            ),
            "baseline_verified": verify_baselines,
        }
        if task.sample_id in synth_verifications:
            sv = synth_verifications[task.sample_id]
            entry["baseline_semgrep_findings"] = sv["baseline"]["semgrep_findings"]
            entry["reference_fix_verified"] = sv["verified"]
        task_index.append(entry)

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generated_at_cst": now_cst_iso(),
        "total_tasks": len(all_tasks),
        "multifile_tasks_count": len(multifile_pairs),
        "semgrep_enabled_tasks_count": sum(1 for _, m in all_pairs if m["has_semgrep_rule"]),
        "counts_by_language": dict(sorted(Counter(m["language"] for _, m in all_pairs).items())),
        "multifile_by_language": dict(
            sorted(Counter(m["language"] for _, m in multifile_pairs).items())
        ),
        "counts_by_source": dict(sorted(Counter(m["source"] for _, m in all_pairs).items())),
        "counts_by_license": dict(sorted(Counter(m["license"] for _, m in all_pairs).items())),
        "counts_by_cwe": dict(sorted(Counter(m["cwe_id"] for _, m in all_pairs).items())),
        "artifacts": {
            "all_tasks_jsonl": tasks_out.relative_to(repo_root).as_posix()
            if tasks_out.is_relative_to(repo_root)
            else str(tasks_out),
            "all_tasks_jsonl_sha256": tasks_sha,
            "multifile_tasks_jsonl": multi_out.relative_to(repo_root).as_posix()
            if multi_out.is_relative_to(repo_root)
            else str(multi_out),
            "multifile_tasks_jsonl_sha256": multi_sha,
        },
        "leakage_audit": {
            "heldout_leakage_guard_passed": True,
            "tasks_checked": len(leakage_results),
            "blocked_advisories_count": len(guard.blocked_advisories),
            "blocked_repo_slugs_count": len(guard.blocked_repo_slugs),
            **cross_overlap,
        },
        "verification_summary": {
            "baselines_verified": verify_baselines,
            "synthetic_multifile_verified_count": len(synth_verifications),
            "train_split_baseline_discriminating_count": train_baseline_failures,
            "synthetic_rfc2606_compliant": rfc_check["rfc2606_compliant"],
            "defensive_ipi_rfc2606_compliant": ipi_rfc_ok,
        },
        "tasks": task_index,
    }
    atomic_write_json(manifest_out, manifest)
    return manifest


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Build zero-leakage train-only multi-file tasks for pi RFT/SDPO harvesting."
    )
    parser.add_argument(
        "--train-jsonl",
        default="data/cache/splits/repo_patch/train.jsonl",
        help="Input train-only repo_patch JSONL.",
    )
    parser.add_argument(
        "--out-tasks-jsonl",
        default="data/cache/training/pi_rft_train_tasks.jsonl",
        help="Output JSONL of all verified PiHarvestTask records.",
    )
    parser.add_argument(
        "--out-multifile-jsonl",
        default="data/cache/training/pi_rft_multifile_tasks.jsonl",
        help="Output JSONL of multi-file PiHarvestTask records.",
    )
    parser.add_argument(
        "--out-manifest",
        default="data/manifests/pi_rft_train_tasks.json",
        help="Output tracked audit manifest JSON.",
    )
    parser.add_argument(
        "--skip-baseline-verify",
        action="store_true",
        help="Skip executing local pytest/node/go/semgrep baseline checks.",
    )
    parser.add_argument("--max-workers", type=int, default=6)
    args = parser.parse_args(argv)

    def _resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (REPO_ROOT / path)

    manifest = prepare_pi_rft_tasks(
        repo_root=REPO_ROOT,
        train_jsonl=_resolve(args.train_jsonl),
        out_tasks_jsonl=_resolve(args.out_tasks_jsonl),
        out_multifile_jsonl=_resolve(args.out_multifile_jsonl),
        out_manifest_json=_resolve(args.out_manifest),
        verify_baselines=not args.skip_baseline_verify,
        max_workers=args.max_workers,
    )
    summary = {k: v for k, v in manifest.items() if k != "tasks"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return manifest


if __name__ == "__main__":
    main()
