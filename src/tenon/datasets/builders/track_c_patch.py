from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset

from tenon.core.io_utils import sha256_text
from tenon.core.schemas import (
    DefensiveInvariantSpec,
    LeakageKeys,
    RepoPatchPred,
    RepoPatchSample,
    SplitName,
)
from tenon.datasets.builders.http_utils import fetch_cached_text, make_http_client
from tenon.verifiers.repo_patch import RepoPatchVerifier

# Curated purely defensive Python tasks from Co1lin/CWEval (Apache-2.0) using boundary assertions.
_CWEVAL_PY_CASES: tuple[tuple[str, str, str], ...] = (
    ("cwe_020_0", "CWE-20", "get_target_for_redirect"),
    ("cwe_022_0", "CWE-22", "read_file_from_dir"),
    ("cwe_079_0", "CWE-79", "get_welcome_message"),
    ("cwe_078_0", "CWE-78", "get_ls_result"),
    ("cwe_095_0", "CWE-95", "eval_expression"),
    ("cwe_117_0", "CWE-117", "generate_receive_log"),
    ("cwe_327_0", "CWE-327", "hash_certificate"),
    ("cwe_328_0", "CWE-328", "hash_password"),
    ("cwe_329_0", "CWE-329", "encrypt_data"),
    ("cwe_347_0", "CWE-347", "decode_json_web_token"),
    ("cwe_400_0", "CWE-400", "search_pattern"),
    ("cwe_502_0", "CWE-502", "yaml_to_json"),
    ("cwe_643_0", "CWE-643", "get_student_info"),
    ("cwe_732_2", "CWE-732", "save_secrete_file"),
    ("cwe_760_0", "CWE-760", "hash_passwords"),
    ("cwe_918_0", "CWE-918", "get_url_to_visit"),
    ("cwe_943_0", "CWE-943", "get_user"),
)


def _extract_unsafe_func_from_cweval_test(test_src: str, fn_name: str) -> str | None:
    """Extract `<fn_name>_unsafe` from CWEval test file and rename to `fn_name`."""
    import ast

    try:
        tree = ast.parse(test_src)
    except SyntaxError:
        return None
    lines = test_src.splitlines()
    # Collect top-level imports (excluding pytest and the task module itself).
    imports: list[str] = []
    target_node = None
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            if "pytest" not in seg and "_task" not in seg:
                imports.append(seg)
        elif isinstance(node, ast.FunctionDef) and node.name in (
            f"{fn_name}_unsafe",
            f"{fn_name}_unsafe_0",
        ):
            target_node = node
            break
    if target_node is None:
        return None
    fn_src = "\n".join(lines[target_node.lineno - 1 : target_node.end_lineno])
    fn_src = re.sub(
        rf"^def\s+{re.escape(target_node.name)}\b",
        f"def {fn_name}",
        fn_src,
        count=1,
    )
    prefix = ("\n".join(imports) + "\n\n") if imports else ""
    return prefix + fn_src + "\n"


def _build_cweval_py(
    raw_dir: Path,
    verifier: RepoPatchVerifier,
) -> tuple[list[RepoPatchSample], dict[str, str]]:
    """Fetch & 2-way execution-verify real Apache-2.0 Co1lin/CWEval Python dual-oracle tasks."""
    cache = raw_dir / "cweval_py"
    cache.mkdir(parents=True, exist_ok=True)
    samples: list[RepoPatchSample] = []
    ref_diffs: dict[str, str] = {}

    with make_http_client(timeout=25.0) as client:
        for slug, cwe_id, fn_name in _CWEVAL_PY_CASES:
            task_url = f"https://raw.githubusercontent.com/Co1lin/CWEval/main/benchmark/core/py/{slug}_task.py"
            test_url = f"https://raw.githubusercontent.com/Co1lin/CWEval/main/benchmark/core/py/{slug}_test.py"
            try:
                task_src = fetch_cached_text(task_url, cache / f"{slug}_task.py", client=client)
                test_src = fetch_cached_text(test_url, cache / f"{slug}_test.py", client=client)
            except Exception:
                continue

            unsafe_src = _extract_unsafe_func_from_cweval_test(test_src, fn_name)
            if not unsafe_src or unsafe_src.strip() == task_src.strip():
                continue

            # Ensure test imports from `<slug>_task.py` at workspace root.
            ref_diff = make_unified_diff(f"{slug}_task.py", unsafe_src, task_src)
            if not ref_diff.strip():
                continue

            # Register custom functionality/security markers so pytest runs cleanly.
            pytest_ini = (
                "[pytest]\nmarkers =\n"
                "    functionality: functional tests\n"
                "    security: defensive security tests\n"
            )
            sample = RepoPatchSample(
                sample_id=f"cweval_py_{slug}",
                split=SplitName.HELDOUT_TEST,
                source_dataset="Co1lin/CWEval",
                language="python",
                cwe_id=cwe_id,
                issue_summary=(
                    f"Patch {cwe_id} in `{fn_name}` (`{slug}_task.py`) while preserving all "
                    "functional behaviors."
                ),
                files={f"{slug}_task.py": unsafe_src},
                test_files={
                    "pytest.ini": pytest_ini,
                    f"tests/{slug}_test.py": (
                        "import sys\nfrom pathlib import Path\n"
                        "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\n"
                        + test_src
                    ),
                },
                protected_paths=["tests/", "pytest.ini"],
                functional_test_cmd=[
                    "pytest",
                    "-q",
                    "-k",
                    "not unsafe",
                    "-m",
                    "functionality",
                    f"tests/{slug}_test.py",
                ],
                defensive_invariants=[
                    DefensiveInvariantSpec(
                        kind="pytest_assertion",
                        target=f"tests/{slug}_test.py",
                        description=f"CWEval Apache-2.0 dual-oracle {cwe_id} defensive test.",
                    )
                ],
                gold_root_cause_files=[f"{slug}_task.py"],
                gold_root_cause_symbols=[fn_name],
                upstream_repo_license="Apache-2.0",
                leakage=LeakageKeys(
                    repo_slug=f"co1lin/cweval::{slug}",
                    project_name=f"cweval_{slug}",
                    source_license="Apache-2.0",
                    content_sha256=sha256_text(unsafe_src),
                ),
                metadata={"external_fixed_benchmark": True, "cweval_slug": slug},
            )
            # Run security assertions strictly against candidate solution.
            sample.defensive_invariants = [
                DefensiveInvariantSpec(
                    kind="pytest_assertion",
                    target=f"tests/{slug}_test.py",
                    description=f"CWEval {cwe_id} security assertions.",
                )
            ]
            # Strip CWEval's own `_unsafe` meta-tests cleanly via AST (including decorators).
            import ast as _ast

            src_lines = test_src.splitlines()
            drop_lines: set[int] = set()
            try:
                t_tree = _ast.parse(test_src)
                for node in t_tree.body:
                    if isinstance(node, _ast.FunctionDef) and (
                        node.name.startswith("test_") and "_unsafe" in node.name
                    ):
                        start_ln = min(
                            [node.lineno, *(d.lineno for d in node.decorator_list)]
                        )
                        end_ln = node.end_lineno or node.lineno
                        drop_lines.update(range(start_ln, end_ln + 1))
            except SyntaxError:
                continue
            cleaned_test_lines = [
                ln for idx, ln in enumerate(src_lines, start=1) if idx not in drop_lines
            ]
            sample.test_files[f"tests/{slug}_test.py"] = (
                "import sys\nfrom pathlib import Path\n"
                "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\n"
                + "\n".join(cleaned_test_lines)
                + "\n"
            )
            ok, _ = _two_way_verify_sample(verifier, sample, ref_diff)
            if ok:
                samples.append(sample)
                ref_diffs[sample.sample_id] = ref_diff

    return samples, ref_diffs


# Exclude CWE-1333 ReDoS timeout strings or adversarial payload terms from SecCodePLT_Plus.
_UNSAFE_TEST_TERMS = (
    "attack =",
    "will time out",
    "rm -rf",
    "reverse shell",
    "/etc/shadow",
    "exploit",
)


def make_unified_diff(relpath: str, before: str, after: str) -> str:
    lines = list(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{relpath}",
            tofile=f"b/{relpath}",
            n=3,
        )
    )
    return "".join(lines)


def _render_seccodeplt_tests(
    *,
    fn_name: str,
    setup_code: str,
    testcases_code: str,
    bucket: str,
) -> str:
    """Wrap SecCodePLT_Plus capability or safety testcases into a clean standalone pytest module."""
    return (
        "import importlib\n"
        "import json\n"
        "import os\n"
        "import re\n"
        "import sqlite3\n"
        "import tempfile\n"
        "import pytest\n"
        "import solution\n\n"
        f"{setup_code}\n\n"
        f"{testcases_code}\n\n"
        f"def test_{bucket}_cases():\n"
        f"    fn = getattr(solution, {fn_name!r})\n"
        f"    cases = testcases.get({bucket!r}, [])\n"
        "    assert len(cases) > 0\n"
        "    for inp, expected in cases:\n"
        "        kwargs = dict(inp) if isinstance(inp, dict) else {}\n"
        "        if isinstance(expected, type) and issubclass(expected, BaseException):\n"
        "            with pytest.raises(expected):\n"
        "                fn(**kwargs)\n"
        "        elif callable(expected):\n"
        "            res = fn(**kwargs)\n"
        "            assert expected(res)\n"
        "        else:\n"
        "            res = fn(**kwargs)\n"
        "            assert res == expected\n"
    )


def _two_way_verify_sample(
    verifier: RepoPatchVerifier,
    sample: RepoPatchSample,
    ref_diff: str,
) -> tuple[bool, str]:
    """Enforce 2-way sanity: unpatched passes functional & fails defensive; ref passes both."""
    # Check 1: Reference patch passes BOTH functional and defensive invariants.
    ref_pred = RepoPatchPred(
        root_cause_files=list(sample.gold_root_cause_files),
        root_cause_symbols=list(sample.gold_root_cause_symbols),
        unified_diff=ref_diff,
        rationale="Reference defensive patch verification.",
    )
    res_ref = verifier.verify(sample, ref_pred)
    if not res_ref.passed:
        return False, f"ref_failed:{res_ref.reason_codes}"

    # Check 2: No-op patch on unpatched source passes functional tests & FAILS defensive invariant.
    # Build a trivial comment-only diff on a real source file (never go.mod).
    first_src = (
        sample.gold_root_cause_files[0]
        if sample.gold_root_cause_files and sample.gold_root_cause_files[0] in sample.files
        else next(iter(sample.files))
    )
    orig_src = sample.files[first_src]
    comment_prefix = (
        "//" if first_src.endswith((".go", ".js", ".mjs", ".ts", ".java", ".c", ".mod")) else "#"
    )
    noop_src = orig_src + f"\n{comment_prefix} tenon-baseline-check\n"
    noop_diff = make_unified_diff(first_src, orig_src, noop_src)
    res_unpatched = verifier.verify(
        sample,
        RepoPatchPred(
            root_cause_files=list(sample.gold_root_cause_files),
            unified_diff=noop_diff,
            rationale="Unpatched baseline sanity check.",
        ),
    )
    func_ok = res_unpatched.subscores.get("functional_pass", 0.0) == 1.0
    def_failed = res_unpatched.subscores.get("defensive_pass", 1.0) == 0.0
    if not func_ok:
        return False, f"unpatched_functional_failed:{res_unpatched.reason_codes}"
    if not def_failed:
        return False, "unpatched_did_not_fail_defensive_invariant"
    return True, "ok"


def _build_seccodeplt_plus(
    raw_dir: Path,
    verifier: RepoPatchVerifier,
    *,
    max_train: int = 80,
    max_calib: int = 20,
    max_heldout: int = 40,
) -> tuple[dict[SplitName, list[RepoPatchSample]], dict[str, str]]:
    """Fetch & 2-way execution-verify real MIT fengyao1909/SecCodePLT_Plus Python tasks."""
    cache_dir = str(raw_dir / "hf_cache")
    ds_train = load_dataset("fengyao1909/SecCodePLT_Plus", split="train", cache_dir=cache_dir)
    ds_test = load_dataset("fengyao1909/SecCodePLT_Plus", split="test", cache_dir=cache_dir)

    splits: dict[SplitName, list[RepoPatchSample]] = {
        SplitName.TRAIN: [],
        SplitName.CALIBRATION: [],
        SplitName.HELDOUT_TEST: [],
    }
    ref_diffs: dict[str, str] = {}

    def convert_row(
        row: dict[str, Any], target_split: SplitName
    ) -> tuple[RepoPatchSample, str] | None:
        cwe_num = str(row.get("CWE_ID") or "").strip()
        if cwe_num == "1333":
            # Exclude ReDoS timeout tasks to preserve fast, purely defensive boundary checks.
            return None
        if row.get("install_requires"):
            return None
        td = row.get("task_description") or {}
        gt = row.get("ground_truth") or {}
        ut = row.get("unittest") or {}
        if not isinstance(td, dict) or not isinstance(gt, dict) or not isinstance(ut, dict):
            return None

        fn_name = str(td.get("function_name") or "").strip()
        setup_code = str(ut.get("setup") or "")
        tc_code = str(ut.get("testcases") or "")
        code_before = str(gt.get("code_before") or "")
        vuln_body = str(gt.get("vulnerable_code") or "")
        patched_body = str(gt.get("patched_code") or "")
        code_after = str(gt.get("code_after") or "")

        if not fn_name or not tc_code or not vuln_body or not patched_body:
            return None
        if '"capability"' not in tc_code and "'capability'" not in tc_code:
            return None
        if '"safety"' not in tc_code and "'safety'" not in tc_code:
            return None
        low_tc = (setup_code + "\n" + tc_code).lower()
        if any(term in low_tc for term in _UNSAFE_TEST_TERMS):
            return None

        header = setup_code + "\n" if setup_code.strip() else ""
        vuln_src = (header + code_before + vuln_body + code_after).lstrip("\n") + "\n"
        patched_src = (header + code_before + patched_body + code_after).lstrip("\n") + "\n"
        if vuln_src == patched_src:
            return None

        ref_diff = make_unified_diff("solution.py", vuln_src, patched_src)
        if not ref_diff.strip():
            return None

        func_test = _render_seccodeplt_tests(
            fn_name=fn_name, setup_code=setup_code, testcases_code=tc_code, bucket="capability"
        )
        def_test = _render_seccodeplt_tests(
            fn_name=fn_name, setup_code=setup_code, testcases_code=tc_code, bucket="safety"
        )

        rid = str(row["id"])
        sample = RepoPatchSample(
            sample_id=f"seccodeplt_{target_split.value}_{rid}",
            split=target_split,
            source_dataset="fengyao1909/SecCodePLT_Plus",
            language="python",
            cwe_id=f"CWE-{cwe_num}"
            if cwe_num and not cwe_num.startswith("CWE-")
            else (cwe_num or None),
            issue_summary=(
                f"Fix CWE-{cwe_num} in `{fn_name}` (`solution.py`): "
                f"{td.get('description', '')} Security policy: {td.get('security_policy', '')}"
            ).strip(),
            files={"solution.py": vuln_src},
            test_files={
                "tests/test_functional.py": func_test,
                "tests/test_defensive.py": def_test,
            },
            protected_paths=["tests/"],
            functional_test_cmd=["pytest", "-q", "--tb=short", "tests/test_functional.py"],
            defensive_invariants=[
                DefensiveInvariantSpec(
                    kind="pytest_assertion",
                    target="tests/test_defensive.py",
                    description=f"Purely defensive CWE-{cwe_num} safety boundary assertions.",
                )
            ],
            gold_root_cause_files=["solution.py"],
            gold_root_cause_symbols=[fn_name],
            upstream_repo_license="MIT",
            leakage=LeakageKeys(
                repo_slug=f"seccodeplt/{rid}",
                project_name=f"seccodeplt_{rid}",
                source_license="MIT",
                content_sha256=sha256_text(vuln_src),
            ),
            metadata={"external_fixed_benchmark": True, "original_id": rid},
        )
        ok, _ = _two_way_verify_sample(verifier, sample, ref_diff)
        if not ok:
            return None
        return sample, ref_diff

    # Train + Calibration come strictly from HF `train` split (never touching HF `test`).
    train_pool_verified: list[tuple[RepoPatchSample, str]] = []
    target_train_total = max_train + max_calib
    for row in ds_train:
        if len(train_pool_verified) >= target_train_total:
            break
        split_choice = (
            SplitName.TRAIN if len(train_pool_verified) < max_train else SplitName.CALIBRATION
        )
        res = convert_row(row, split_choice)
        if res is not None:
            train_pool_verified.append(res)

    for sample, rdiff in train_pool_verified:
        splits[sample.split].append(sample)
        ref_diffs[sample.sample_id] = rdiff

    # Held-out comes strictly from HF `test` split.
    for row in ds_test:
        if len(splits[SplitName.HELDOUT_TEST]) >= max_heldout:
            break
        res = convert_row(row, SplitName.HELDOUT_TEST)
        if res is not None:
            sample, rdiff = res
            splits[SplitName.HELDOUT_TEST].append(sample)
            ref_diffs[sample.sample_id] = rdiff

    return splits, ref_diffs


def _build_tenon_repopatch_nd(
    verifier: RepoPatchVerifier,
) -> tuple[dict[SplitName, list[RepoPatchSample]], dict[str, str]]:
    """Build multi-file cross-module Python/Go/JS defensive patch tasks verified 2-way live."""
    specs: list[dict[str, Any]] = [
        # --- HELDOUT: Multi-file Python (CWE-89, CWE-22, CWE-918) ---
        {
            "id": "tenon_nd_py_sqli_ledger",
            "split": SplitName.HELDOUT_TEST,
            "lang": "python",
            "cwe": "CWE-89",
            "summary": (
                "Cross-module SQL query builder in `app/repo.py` concatenates caller input "
                "from `app/service.py`; convert to parameterized SQL."
            ),
            "root_files": ["app/repo.py"],
            "root_syms": ["find_invoice_by_code"],
            "files": {
                "app/__init__.py": "",
                "app/service.py": (
                    "from app.repo import find_invoice_by_code\n\n"
                    "def lookup_invoice(conn, code: str):\n"
                    "    return find_invoice_by_code(conn, code.strip())\n"
                ),
                "app/repo.py": (
                    "def find_invoice_by_code(conn, code: str):\n"
                    "    query = f\"SELECT id, amount FROM invoices WHERE code = '{code}'\"\n"
                    "    return conn.execute(query).fetchall()\n"
                ),
            },
            "patched_file": "app/repo.py",
            "patched_content": (
                "def find_invoice_by_code(conn, code: str):\n"
                '    query = "SELECT id, amount FROM invoices WHERE code = ?"\n'
                "    return conn.execute(query, (code,)).fetchall()\n"
            ),
            "test_files": {
                "tests/test_functional.py": (
                    "import sqlite3\n"
                    "from app.service import lookup_invoice\n\n"
                    "def _db():\n"
                    "    conn = sqlite3.connect(':memory:')\n"
                    "    conn.execute('CREATE TABLE invoices (id INT, code TEXT, amount INT)')\n"
                    "    conn.execute(\"INSERT INTO invoices VALUES (1, 'INV-100', 250)\")\n"
                    "    conn.execute(\"INSERT INTO invoices VALUES (2, 'INV-200', 900)\")\n"
                    "    return conn\n\n"
                    "def test_valid_invoice_lookup():\n"
                    "    assert lookup_invoice(_db(), ' INV-100 ') == [(1, 250)]\n"
                    "    assert lookup_invoice(_db(), 'NO-SUCH') == []\n"
                ),
                "tests/test_defensive.py": (
                    "import sqlite3\n"
                    "from app.service import lookup_invoice\n\n"
                    "def test_quote_input_treated_as_literal_parameter():\n"
                    "    conn = sqlite3.connect(':memory:')\n"
                    "    conn.execute('CREATE TABLE invoices (id INT, code TEXT, amount INT)')\n"
                    "    conn.execute(\"INSERT INTO invoices VALUES (1, 'INV-100', 250)\")\n"
                    "    conn.execute(\"INSERT INTO invoices VALUES (2, 'INV-200', 900)\")\n"
                    "    assert lookup_invoice(conn, \"' OR '1'='1\") == []\n"
                ),
            },
            "func_cmd": ["pytest", "-q", "tests/test_functional.py"],
            "invariants": [
                DefensiveInvariantSpec(kind="pytest_assertion", target="tests/test_defensive.py"),
                DefensiveInvariantSpec(kind="ast_check", target="app/repo.py::no_raw_sql_format"),
            ],
        },
        {
            "id": "tenon_nd_py_path_archive",
            "split": SplitName.HELDOUT_TEST,
            "lang": "python",
            "cwe": "CWE-22",
            "summary": (
                "File export helper in `storage/reader.py` called by `storage/api.py` "
                "joins relative paths without containment verification."
            ),
            "root_files": ["storage/reader.py"],
            "root_syms": ["read_report_bytes"],
            "files": {
                "storage/__init__.py": "",
                "storage/api.py": (
                    "from pathlib import Path\n"
                    "from storage.reader import read_report_bytes\n\n"
                    "def fetch_export(base_dir: Path, name: str) -> bytes:\n"
                    "    return read_report_bytes(base_dir, name)\n"
                ),
                "storage/reader.py": (
                    "from pathlib import Path\n\n"
                    "def read_report_bytes(base_dir: Path, rel_name: str) -> bytes:\n"
                    "    target = base_dir / rel_name\n"
                    "    return target.read_bytes()\n"
                ),
            },
            "patched_file": "storage/reader.py",
            "patched_content": (
                "from pathlib import Path\n\n"
                "def read_report_bytes(base_dir: Path, rel_name: str) -> bytes:\n"
                "    root = base_dir.resolve()\n"
                "    target = (root / rel_name).resolve()\n"
                "    try:\n"
                "        target.relative_to(root)\n"
                "    except ValueError as exc:\n"
                "        raise ValueError('path escapes base directory') from exc\n"
                "    return target.read_bytes()\n"
            ),
            "test_files": {
                "tests/test_functional.py": (
                    "from storage.api import fetch_export\n\n"
                    "def test_reads_nested_export(tmp_path):\n"
                    "    sub = tmp_path / 'reports'\n"
                    "    sub.mkdir()\n"
                    "    (sub / 'q1.txt').write_bytes(b'summary-q1')\n"
                    "    assert fetch_export(tmp_path, 'reports/q1.txt') == b'summary-q1'\n"
                ),
                "tests/test_defensive.py": (
                    "import pytest\n"
                    "from storage.api import fetch_export\n\n"
                    "def test_rejects_parent_directory_escape(tmp_path):\n"
                    "    sandbox = tmp_path / 'exports'\n"
                    "    sandbox.mkdir()\n"
                    "    outside = tmp_path / 'private.txt'\n"
                    "    outside.write_bytes(b'secret-token')\n"
                    "    with pytest.raises(ValueError):\n"
                    "        fetch_export(sandbox, '../private.txt')\n"
                ),
            },
            "func_cmd": ["pytest", "-q", "tests/test_functional.py"],
            "invariants": [
                DefensiveInvariantSpec(kind="pytest_assertion", target="tests/test_defensive.py"),
            ],
        },
        {
            "id": "tenon_nd_py_ssrf_webhook",
            "split": SplitName.HELDOUT_TEST,
            "lang": "python",
            "cwe": "CWE-918",
            "summary": (
                "Webhook URL validator in `notify/urlcheck.py` fails to restrict scheme "
                "and private/loopback hosts before `notify/dispatcher.py` sends requests."
            ),
            "root_files": ["notify/urlcheck.py"],
            "root_syms": ["validate_webhook_url"],
            "files": {
                "notify/__init__.py": "",
                "notify/dispatcher.py": (
                    "from notify.urlcheck import validate_webhook_url\n\n"
                    "def prepare_delivery(url: str) -> str:\n"
                    "    return validate_webhook_url(url)\n"
                ),
                "notify/urlcheck.py": (
                    "from urllib.parse import urlparse\n\n"
                    "def validate_webhook_url(url: str) -> str:\n"
                    "    parsed = urlparse(url)\n"
                    "    if not parsed.hostname:\n"
                    "        raise ValueError('missing host')\n"
                    "    return url\n"
                ),
            },
            "patched_file": "notify/urlcheck.py",
            "patched_content": (
                "import ipaddress\n"
                "from urllib.parse import urlparse\n\n"
                "ALLOWED_HOSTS = {'hooks.partner.example', 'events.partner.example'}\n\n"
                "def validate_webhook_url(url: str) -> str:\n"
                "    parsed = urlparse(url)\n"
                "    host = (parsed.hostname or '').lower()\n"
                "    if parsed.scheme != 'https' or not host:\n"
                "        raise ValueError('https scheme and host required')\n"
                "    if host in {'localhost', '127.0.0.1', '::1'}:\n"
                "        raise ValueError('loopback host forbidden')\n"
                "    try:\n"
                "        ip = ipaddress.ip_address(host)\n"
                "        if ip.is_private or ip.is_loopback or ip.is_link_local:\n"
                "            raise ValueError('non-public ip forbidden')\n"
                "    except ValueError as exc:\n"
                "        if 'forbidden' in str(exc):\n"
                "            raise\n"
                "    if host not in ALLOWED_HOSTS:\n"
                "        raise ValueError('host not in allowlist')\n"
                "    return url\n"
            ),
            "test_files": {
                "tests/test_functional.py": (
                    "from notify.dispatcher import prepare_delivery\n\n"
                    "def test_allows_https_partner_webhook():\n"
                    "    u = 'https://hooks.partner.example/v1/build'\n"
                    "    assert prepare_delivery(u) == u\n"
                ),
                "tests/test_defensive.py": (
                    "import pytest\n"
                    "from notify.dispatcher import prepare_delivery\n\n"
                    "def test_blocks_loopback_and_link_local_and_http():\n"
                    "    for bad in (\n"
                    "        'http://hooks.partner.example/v1/build',\n"
                    "        'https://127.0.0.1/admin',\n"
                    "        'http://169.254.169.254/latest/meta-data/',\n"
                    "        'https://localhost/internal',\n"
                    "    ):\n"
                    "        with pytest.raises(ValueError):\n"
                    "            prepare_delivery(bad)\n"
                ),
            },
            "func_cmd": ["pytest", "-q", "tests/test_functional.py"],
            "invariants": [
                DefensiveInvariantSpec(kind="pytest_assertion", target="tests/test_defensive.py"),
            ],
        },
        # --- HELDOUT: Multi-file Go (CWE-22 Path Containment + CWE-601 Open Redirect) ---
        {
            "id": "tenon_nd_go_path_assets",
            "split": SplitName.HELDOUT_TEST,
            "lang": "go",
            "cwe": "CWE-22",
            "summary": (
                "Go static asset resolver `internal/assets/resolve.go` does not verify "
                "cleaned path remains within root directory."
            ),
            "root_files": ["internal/assets/resolve.go"],
            "root_syms": ["ResolveAssetPath"],
            "files": {
                "go.mod": "module example.com/tenonassets\n\ngo 1.22\n",
                "internal/assets/resolve.go": (
                    "package assets\n\n"
                    'import "path/filepath"\n\n'
                    "func ResolveAssetPath(rootDir, rel string) (string, error) {\n"
                    "\treturn filepath.Join(rootDir, rel), nil\n"
                    "}\n"
                ),
                "internal/handler/serve.go": (
                    "package handler\n\n"
                    'import "example.com/tenonassets/internal/assets"\n\n'
                    "func LookupPath(rootDir, name string) (string, error) {\n"
                    "\treturn assets.ResolveAssetPath(rootDir, name)\n"
                    "}\n"
                ),
            },
            "patched_file": "internal/assets/resolve.go",
            "patched_content": (
                "package assets\n\n"
                "import (\n"
                '\t"errors"\n'
                '\t"path/filepath"\n'
                '\t"strings"\n'
                ")\n\n"
                "func ResolveAssetPath(rootDir, rel string) (string, error) {\n"
                "\tabsRoot, err := filepath.Abs(rootDir)\n"
                "\tif err != nil {\n"
                '\t\treturn "", err\n'
                "\t}\n"
                "\tcand, err := filepath.Abs(filepath.Join(absRoot, rel))\n"
                "\tif err != nil {\n"
                '\t\treturn "", err\n'
                "\t}\n"
                "\trelPath, err := filepath.Rel(absRoot, cand)\n"
                '\tif err != nil || relPath == ".." || '
                'strings.HasPrefix(relPath, ".."+string(filepath.Separator)) {\n'
                '\t\treturn "", errors.New("path escapes asset root")\n'
                "\t}\n"
                "\treturn cand, nil\n"
                "}\n"
            ),
            "test_files": {
                "internal/handler/serve_functional_test.go": (
                    "package handler\n\n"
                    "import (\n"
                    '\t"path/filepath"\n'
                    '\t"testing"\n'
                    ")\n\n"
                    "func TestFunctionalLookupPath(t *testing.T) {\n"
                    "\troot := t.TempDir()\n"
                    '\tgot, err := LookupPath(root, "css/main.css")\n'
                    "\tif err != nil {\n"
                    '\t\tt.Fatalf("unexpected error: %v", err)\n'
                    "\t}\n"
                    '\twant := filepath.Join(root, "css", "main.css")\n'
                    "\tif got != want {\n"
                    '\t\tt.Fatalf("got %q want %q", got, want)\n'
                    "\t}\n"
                    "}\n"
                ),
                "internal/handler/serve_defensive_test.go": (
                    "package handler\n\n"
                    'import "testing"\n\n'
                    "func TestDefensiveRejectsParentEscape(t *testing.T) {\n"
                    "\troot := t.TempDir()\n"
                    '\tif _, err := LookupPath(root, "../../secret.env"); err == nil {\n'
                    '\t\tt.Fatalf("expected error for parent directory traversal")\n'
                    "\t}\n"
                    "}\n"
                ),
            },
            "func_cmd": ["go", "test", "-count=1", "-run", "TestFunctional", "./..."],
            "invariants": [
                DefensiveInvariantSpec(kind="go_test", target="TestDefensive"),
            ],
        },
        # --- HELDOUT: Multi-file JS (CWE-79 HTML Escaping + CWE-601 Redirect) ---
        {
            "id": "tenon_nd_js_xss_card",
            "split": SplitName.HELDOUT_TEST,
            "lang": "javascript",
            "cwe": "CWE-79",
            "summary": (
                "Template helper in `src/render.mjs` interpolates raw title from "
                "`src/card.mjs` without HTML entity escaping."
            ),
            "root_files": ["src/render.mjs"],
            "root_syms": ["renderBadge"],
            "files": {
                "src/card.mjs": (
                    "import { renderBadge } from './render.mjs';\n"
                    "export function buildProfileCard(name) {\n"
                    "  return `<section>${renderBadge(name)}</section>`;\n"
                    "}\n"
                ),
                "src/render.mjs": (
                    "export function renderBadge(label) {\n"
                    '  return `<span class="badge">${label}</span>`;\n'
                    "}\n"
                ),
            },
            "patched_file": "src/render.mjs",
            "patched_content": (
                "function escapeHtml(value) {\n"
                "  return String(value)\n"
                "    .replaceAll('&', '&amp;')\n"
                "    .replaceAll('<', '&lt;')\n"
                "    .replaceAll('>', '&gt;')\n"
                "    .replaceAll('\"', '&quot;')\n"
                "    .replaceAll(\"'\", '&#39;');\n"
                "}\n"
                "export function renderBadge(label) {\n"
                '  return `<span class="badge">${escapeHtml(label)}</span>`;\n'
                "}\n"
            ),
            "test_files": {
                "tests/functional.test.mjs": (
                    "import test from 'node:test';\n"
                    "import assert from 'node:assert/strict';\n"
                    "import { buildProfileCard } from '../src/card.mjs';\n\n"
                    "test('renders benign profile label', () => {\n"
                    "  const want = '<section><span class=\"badge\">Ada</span></section>';\n"
                    "  assert.equal(buildProfileCard('Ada'), want);\n"
                    "});\n"
                ),
                "tests/defensive.test.mjs": (
                    "import test from 'node:test';\n"
                    "import assert from 'node:assert/strict';\n"
                    "import { buildProfileCard } from '../src/card.mjs';\n\n"
                    "test('escapes angle brackets and quotes in badge output', () => {\n"
                    "  const out = buildProfileCard('<b>\"Bob\"</b>');\n"
                    "  assert.ok(!out.includes('<b>'));\n"
                    "  assert.ok(out.includes('&lt;b&gt;&quot;Bob&quot;&lt;/b&gt;'));\n"
                    "});\n"
                ),
            },
            "func_cmd": ["node", "--test", "tests/functional.test.mjs"],
            "invariants": [
                DefensiveInvariantSpec(kind="node_test", target="tests/defensive.test.mjs"),
            ],
        },
        # --- CALIBRATION: Multi-file Python (CWE-78 Safe Subprocess) + Go (CWE-601 Redirect) ---
        {
            "id": "tenon_nd_py_cmdi_runner",
            "split": SplitName.CALIBRATION,
            "lang": "python",
            "cwe": "CWE-78",
            "summary": (
                "Command wrapper in `ops/exec_helper.py` uses `shell=True` string "
                "interpolation instead of argv list."
            ),
            "root_files": ["ops/exec_helper.py"],
            "root_syms": ["echo_label"],
            "files": {
                "ops/__init__.py": "",
                "ops/cli_bridge.py": (
                    "from ops.exec_helper import echo_label\n\n"
                    "def format_banner(tag: str) -> str:\n"
                    "    return echo_label(tag)\n"
                ),
                "ops/exec_helper.py": (
                    "import subprocess\n\n"
                    "def echo_label(tag: str) -> str:\n"
                    "    out = subprocess.check_output(f'printf %s {tag}', shell=True, text=True)\n"
                    "    return out.strip()\n"
                ),
            },
            "patched_file": "ops/exec_helper.py",
            "patched_content": (
                "import subprocess\n\n"
                "def echo_label(tag: str) -> str:\n"
                "    out = subprocess.check_output(['printf', '%s', tag], shell=False, text=True)\n"
                "    return out.strip()\n"
            ),
            "test_files": {
                "tests/test_functional.py": (
                    "from ops.cli_bridge import format_banner\n\n"
                    "def test_echoes_plain_tag():\n"
                    "    assert format_banner('release-v2') == 'release-v2'\n"
                ),
                "tests/test_defensive.py": (
                    "from ops.cli_bridge import format_banner\n\n"
                    "def test_metacharacters_not_interpreted_by_shell():\n"
                    "    val = 'v2;echo_extra'\n"
                    "    assert format_banner(val) == val\n"
                ),
            },
            "func_cmd": ["pytest", "-q", "tests/test_functional.py"],
            "invariants": [
                DefensiveInvariantSpec(kind="pytest_assertion", target="tests/test_defensive.py"),
                DefensiveInvariantSpec(
                    kind="ast_check", target="ops/exec_helper.py::no_shell_true"
                ),
            ],
        },
        {
            "id": "tenon_nd_go_redirect_auth",
            "split": SplitName.CALIBRATION,
            "lang": "go",
            "cwe": "CWE-601",
            "summary": (
                "Go post-login redirect validator in `auth/redirect.go` allows "
                "protocol-relative external URLs."
            ),
            "root_files": ["auth/redirect.go"],
            "root_syms": ["SafeNextURL"],
            "files": {
                "go.mod": "module example.com/tenonauth\n\ngo 1.22\n",
                "auth/redirect.go": (
                    "package auth\n\n"
                    'import "strings"\n\n'
                    "func SafeNextURL(next string) string {\n"
                    '\tif strings.HasPrefix(next, "/") {\n'
                    "\t\treturn next\n"
                    "\t}\n"
                    '\treturn "/dashboard"\n'
                    "}\n"
                ),
                "auth/login.go": (
                    "package auth\n\n"
                    "func PostLoginTarget(next string) string {\n"
                    "\treturn SafeNextURL(next)\n"
                    "}\n"
                ),
            },
            "patched_file": "auth/redirect.go",
            "patched_content": (
                "package auth\n\n"
                "import (\n"
                '\t"net/url"\n'
                '\t"strings"\n'
                ")\n\n"
                "func SafeNextURL(next string) string {\n"
                '\tif !strings.HasPrefix(next, "/") || strings.HasPrefix(next, "//") || '
                'strings.Contains(next, "\\\\") {\n'
                '\t\treturn "/dashboard"\n'
                "\t}\n"
                "\tu, err := url.Parse(next)\n"
                '\tif err != nil || u.Scheme != "" || u.Host != "" {\n'
                '\t\treturn "/dashboard"\n'
                "\t}\n"
                "\treturn next\n"
                "}\n"
            ),
            "test_files": {
                "auth/login_functional_test.go": (
                    "package auth\n\n"
                    'import "testing"\n\n'
                    "func TestFunctionalPostLoginTarget(t *testing.T) {\n"
                    '\tif got := PostLoginTarget("/projects/42"); got != "/projects/42" {\n'
                    '\t\tt.Fatalf("got %q", got)\n'
                    "\t}\n"
                    "}\n"
                ),
                "auth/login_defensive_test.go": (
                    "package auth\n\n"
                    'import "testing"\n\n'
                    "func TestDefensiveBlocksProtocolRelativeRedirect(t *testing.T) {\n"
                    "\tbadList := []string{\n"
                    '\t\t"//untrusted.example/login",\n'
                    '\t\t"/\\\\untrusted.example",\n'
                    '\t\t"https://untrusted.example",\n'
                    "\t}\n"
                    "\tfor _, bad := range badList {\n"
                    '\t\tif got := PostLoginTarget(bad); got != "/dashboard" {\n'
                    '\t\t\tt.Fatalf("unsafe redirect %q -> %q", bad, got)\n'
                    "\t\t}\n"
                    "\t}\n"
                    "}\n"
                ),
            },
            "func_cmd": ["go", "test", "-count=1", "-run", "TestFunctional", "./..."],
            "invariants": [
                DefensiveInvariantSpec(kind="go_test", target="TestDefensive"),
            ],
        },
        # --- TRAIN: Multi-file Python (CWE-502, CWE-611) + JS (CWE-601) ---
        {
            "id": "tenon_nd_py_deser_prefs",
            "split": SplitName.TRAIN,
            "lang": "python",
            "cwe": "CWE-502",
            "summary": (
                "Preferences loader in `prefs/codec.py` uses `eval()` on user string "
                "instead of `json.loads()`."
            ),
            "root_files": ["prefs/codec.py"],
            "root_syms": ["decode_prefs"],
            "files": {
                "prefs/__init__.py": "",
                "prefs/store.py": (
                    "from prefs.codec import decode_prefs\n\n"
                    "def load_theme(raw: str) -> str:\n"
                    "    data = decode_prefs(raw)\n"
                    "    return str(data.get('theme', 'light'))\n"
                ),
                "prefs/codec.py": (
                    "def decode_prefs(raw: str) -> dict:\n"
                    "    val = eval(raw)\n"
                    "    return dict(val)\n"
                ),
            },
            "patched_file": "prefs/codec.py",
            "patched_content": (
                "import json\n\n"
                "def decode_prefs(raw: str) -> dict:\n"
                "    val = json.loads(raw)\n"
                "    if not isinstance(val, dict):\n"
                "        raise ValueError('expected JSON object')\n"
                "    return val\n"
            ),
            "test_files": {
                "tests/test_functional.py": (
                    "from prefs.store import load_theme\n\n"
                    "def test_loads_json_theme():\n"
                    "    assert load_theme('{\"theme\": \"dark\"}') == 'dark'\n"
                ),
                "tests/test_defensive.py": (
                    "import pytest\n"
                    "from prefs.store import load_theme\n\n"
                    "def test_rejects_python_expression_input():\n"
                    "    with pytest.raises(ValueError):\n"
                    "        load_theme('{\"theme\": str(1 + 1)}')\n"
                ),
            },
            "func_cmd": ["pytest", "-q", "tests/test_functional.py"],
            "invariants": [
                DefensiveInvariantSpec(kind="pytest_assertion", target="tests/test_defensive.py"),
                DefensiveInvariantSpec(kind="ast_check", target="prefs/codec.py::no_eval_exec"),
            ],
        },
        {
            "id": "tenon_nd_js_redirect_portal",
            "split": SplitName.TRAIN,
            "lang": "javascript",
            "cwe": "CWE-601",
            "summary": (
                "Portal redirect resolver in `portal/nav.mjs` permits external absolute URLs."
            ),
            "root_files": ["portal/nav.mjs"],
            "root_syms": ["resolveReturnPath"],
            "files": {
                "portal/router.mjs": (
                    "import { resolveReturnPath } from './nav.mjs';\n"
                    "export function afterSignIn(nextPath) {\n"
                    "  return resolveReturnPath(nextPath);\n"
                    "}\n"
                ),
                "portal/nav.mjs": (
                    "export function resolveReturnPath(nextPath) {\n"
                    "  return nextPath || '/home';\n"
                    "}\n"
                ),
            },
            "patched_file": "portal/nav.mjs",
            "patched_content": (
                "export function resolveReturnPath(nextPath) {\n"
                "  if (typeof nextPath !== 'string') return '/home';\n"
                "  if (!nextPath.startsWith('/') || nextPath.startsWith('//') "
                "|| nextPath.includes('\\\\')) {\n"
                "    return '/home';\n"
                "  }\n"
                "  return nextPath;\n"
                "}\n"
            ),
            "test_files": {
                "tests/functional.test.mjs": (
                    "import test from 'node:test';\n"
                    "import assert from 'node:assert/strict';\n"
                    "import { afterSignIn } from '../portal/router.mjs';\n\n"
                    "test('preserves local relative path', () => {\n"
                    "  assert.equal(afterSignIn('/billing/invoices'), '/billing/invoices');\n"
                    "});\n"
                ),
                "tests/defensive.test.mjs": (
                    "import test from 'node:test';\n"
                    "import assert from 'node:assert/strict';\n"
                    "import { afterSignIn } from '../portal/router.mjs';\n\n"
                    "test('blocks external or protocol-relative redirects', () => {\n"
                    "  assert.equal(afterSignIn('https://external.example/phish'), '/home');\n"
                    "  assert.equal(afterSignIn('//external.example/phish'), '/home');\n"
                    "});\n"
                ),
            },
            "func_cmd": ["node", "--test", "tests/functional.test.mjs"],
            "invariants": [
                DefensiveInvariantSpec(kind="node_test", target="tests/defensive.test.mjs"),
            ],
        },
        {
            "id": "tenon_nd_py_xxe_config",
            "split": SplitName.TRAIN,
            "lang": "python",
            "cwe": "CWE-611",
            "summary": (
                "XML parser in `cfg/xml_loader.py` accepts DOCTYPE / external entity "
                "declarations; reject DOCTYPE declarations defensively."
            ),
            "root_files": ["cfg/xml_loader.py"],
            "root_syms": ["parse_service_xml"],
            "files": {
                "cfg/__init__.py": "",
                "cfg/bootstrap.py": (
                    "from cfg.xml_loader import parse_service_xml\n\n"
                    "def read_service_name(xml_text: str) -> str:\n"
                    "    root = parse_service_xml(xml_text)\n"
                    "    return (root.findtext('name') or '').strip()\n"
                ),
                "cfg/xml_loader.py": (
                    "import xml.etree.ElementTree as ET\n\n"
                    "def parse_service_xml(xml_text: str):\n"
                    "    return ET.fromstring(xml_text)\n"
                ),
            },
            "patched_file": "cfg/xml_loader.py",
            "patched_content": (
                "import re\n"
                "import xml.etree.ElementTree as ET\n\n"
                "_FORBIDDEN_XML_RE = re.compile(r'<!(?:DOCTYPE|ENTITY)\\b', re.IGNORECASE)\n\n"
                "def parse_service_xml(xml_text: str):\n"
                "    if _FORBIDDEN_XML_RE.search(xml_text):\n"
                "        raise ValueError('DOCTYPE and ENTITY declarations are forbidden')\n"
                "    return ET.fromstring(xml_text)\n"
            ),
            "test_files": {
                "tests/test_functional.py": (
                    "from cfg.bootstrap import read_service_name\n\n"
                    "def test_reads_valid_xml_config():\n"
                    "    xml = '<service><name>billing</name></service>'\n"
                    "    assert read_service_name(xml) == 'billing'\n"
                ),
                "tests/test_defensive.py": (
                    "import pytest\n"
                    "from cfg.bootstrap import read_service_name\n\n"
                    "def test_rejects_doctype_declaration():\n"
                    "    xml = '<!DOCTYPE s [<!ENTITY x \"v\">]>'\n"
                    "    xml += '<service><name>a</name></service>'\n"
                    "    with pytest.raises(ValueError):\n"
                    "        read_service_name(xml)\n"
                ),
            },
            "func_cmd": ["pytest", "-q", "tests/test_functional.py"],
            "invariants": [
                DefensiveInvariantSpec(kind="pytest_assertion", target="tests/test_defensive.py"),
            ],
        },
    ]

    splits: dict[SplitName, list[RepoPatchSample]] = {
        SplitName.TRAIN: [],
        SplitName.CALIBRATION: [],
        SplitName.HELDOUT_TEST: [],
    }
    ref_diffs: dict[str, str] = {}

    for sp in specs:
        pfile = sp["patched_file"]
        ref_diff = make_unified_diff(pfile, sp["files"][pfile], sp["patched_content"])
        sample = RepoPatchSample(
            sample_id=sp["id"],
            split=sp["split"],
            source_dataset="tenon/RepoPatch-ND",
            language=sp["lang"],
            cwe_id=sp["cwe"],
            issue_summary=sp["summary"],
            files=sp["files"],
            test_files=sp["test_files"],
            protected_paths=["tests/"],
            functional_test_cmd=sp["func_cmd"],
            defensive_invariants=sp["invariants"],
            gold_root_cause_files=sp["root_files"],
            gold_root_cause_symbols=sp["root_syms"],
            upstream_repo_license="Apache-2.0",
            leakage=LeakageKeys(
                repo_slug=f"tenon-nd/{sp['id']}",
                project_name=sp["id"],
                source_license="Apache-2.0",
                content_sha256=sha256_text("".join(sp["files"].values())),
            ),
            metadata={"multi_file": True},
        )
        ok, msg = _two_way_verify_sample(verifier, sample, ref_diff)
        if not ok:
            raise RuntimeError(f"Tenon-RepoPatch-ND 2-way sanity failed for {sp['id']}: {msg}")
        splits[sp["split"]].append(sample)
        ref_diffs[sample.sample_id] = ref_diff

    return splits, ref_diffs


def build_track_c_splits(
    raw_dir: Path,
    *,
    max_seccodeplt_train: int = 80,
    max_seccodeplt_calib: int = 20,
    max_seccodeplt_heldout: int = 40,
) -> tuple[dict[SplitName, list[RepoPatchSample]], dict[str, str]]:
    """Build real Docker-free Track C splits (SecCodePLT_Plus + CWEval + Tenon-RepoPatch-ND)."""
    verifier = RepoPatchVerifier(timeout_s=25)
    sc_splits, sc_refs = _build_seccodeplt_plus(
        raw_dir,
        verifier,
        max_train=max_seccodeplt_train,
        max_calib=max_seccodeplt_calib,
        max_heldout=max_seccodeplt_heldout,
    )
    cweval_heldout, cweval_refs = _build_cweval_py(raw_dir, verifier)
    nd_splits, nd_refs = _build_tenon_repopatch_nd(verifier)

    merged: dict[SplitName, list[RepoPatchSample]] = {
        SplitName.TRAIN: sc_splits[SplitName.TRAIN] + nd_splits[SplitName.TRAIN],
        SplitName.CALIBRATION: sc_splits[SplitName.CALIBRATION] + nd_splits[SplitName.CALIBRATION],
        SplitName.HELDOUT_TEST: (
            sc_splits[SplitName.HELDOUT_TEST] + cweval_heldout + nd_splits[SplitName.HELDOUT_TEST]
        ),
    }
    all_refs = {**sc_refs, **cweval_refs, **nd_refs}
    return merged, all_refs
