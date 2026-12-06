from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from tenon.core.io_utils import sha256_text
from tenon.core.schemas import (
    LeakageKeys,
    SemgrepRulePred,
    SemgrepRuleSample,
    SplitName,
)
from tenon.datasets.audit_splits import _HOST_PATH_RE
from tenon.datasets.builders.http_utils import fetch_cached_text, make_http_client
from tenon.verifiers.semgrep_rules import SemgrepRuleVerifier

# Safe benign code files per language to catch overly broad rules (e.g. `pattern: $X(...)`).
_HARD_NEGATIVE_BY_LANG: dict[str, dict[str, str]] = {
    "python": {
        "safe_math.py": (
            "def compute_total(prices: list[int]) -> int:\n"
            "    return sum(p for p in prices if p > 0)\n"
        ),
        "safe_json.py": (
            "import json\ndef parse_config(raw: str) -> dict:\n    return json.loads(raw)\n"
        ),
    },
    "javascript": {
        "safe_util.js": (
            "export function sumItems(items) {\n  return items.reduce((a, b) => a + b, 0);\n}\n"
        ),
    },
    "typescript": {
        "safe_util.ts": (
            "export function normalizeTag(tag: string): string {\n"
            "  return tag.trim().toLowerCase();\n"
            "}\n"
        ),
    },
    "go": {
        "safe_util.go": (
            "package util\n\n"
            "func AddPositive(a, b int) int {\n"
            "\tif a < 0 || b < 0 { return 0 }\n"
            "\treturn a + b\n"
            "}\n"
        ),
    },
    "java": {
        "SafeUtil.java": (
            "public class SafeUtil {\n  public static int add(int a, int b) { return a + b; }\n}\n"
        ),
    },
    "c": {
        "safe_util.c": (
            "#include <stddef.h>\n"
            "size_t clamp_len(size_t n, size_t max_n) { return n > max_n ? max_n : n; }\n"
        ),
    },
}


def _original_apache_rules() -> list[dict[str, Any]]:
    """Original Apache-2.0 multi-language Semgrep rules + ruleid/ok fixtures across 6 languages."""
    return [
        # --- TRAIN ---
        {
            "id": "tenon-py-subprocess-shell-true",
            "split": SplitName.TRAIN,
            "lang": "python",
            "cwe": "CWE-78",
            "spec": (
                "Detect Python subprocess calls (`run`, `Popen`, `call`, `check_output`) "
                "passing `shell=True`."
            ),
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-subprocess-shell-true\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Avoid subprocess with shell=True; pass an argv list instead.\n"
                "  pattern-either:\n"
                "  - pattern: subprocess.run(..., shell=True, ...)\n"
                "  - pattern: subprocess.Popen(..., shell=True, ...)\n"
                "  - pattern: subprocess.call(..., shell=True, ...)\n"
                "  - pattern: subprocess.check_output(..., shell=True, ...)\n"
            ),
            "fixture": (
                "import subprocess\n\n"
                "def bad_run(cmd):\n"
                "    # ruleid: tenon-py-subprocess-shell-true\n"
                "    subprocess.run(cmd, shell=True)\n"
                "    # ruleid: tenon-py-subprocess-shell-true\n"
                "    subprocess.check_output(cmd, shell=True)\n\n"
                "def good_run(arg):\n"
                "    # ok: tenon-py-subprocess-shell-true\n"
                "    subprocess.run(['ls', arg], shell=False)\n"
            ),
        },
        {
            "id": "tenon-py-yaml-unsafe-load",
            "split": SplitName.TRAIN,
            "lang": "python",
            "cwe": "CWE-502",
            "spec": (
                "Detect unsafe `yaml.load(...)` calls that omit `SafeLoader` "
                "or use `UnsafeLoader` / `FullLoader`."
            ),
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-yaml-unsafe-load\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Use yaml.safe_load() or Loader=yaml.SafeLoader.\n"
                "  patterns:\n"
                "  - pattern: yaml.load($DATA, ...)\n"
                "  - pattern-not: yaml.load($DATA, Loader=yaml.SafeLoader, ...)\n"
                "  - pattern-not: yaml.load($DATA, Loader=yaml.CSafeLoader, ...)\n"
            ),
            "fixture": (
                "import yaml\n\n"
                "def bad_yaml(s):\n"
                "    # ruleid: tenon-py-yaml-unsafe-load\n"
                "    return yaml.load(s, Loader=yaml.UnsafeLoader)\n\n"
                "def good_yaml(s):\n"
                "    # ok: tenon-py-yaml-unsafe-load\n"
                "    return yaml.load(s, Loader=yaml.SafeLoader)\n"
                "    # ok: tenon-py-yaml-unsafe-load\n"
                "    return yaml.safe_load(s)\n"
            ),
        },
        {
            "id": "tenon-py-eval-call",
            "split": SplitName.TRAIN,
            "lang": "python",
            "cwe": "CWE-95",
            "spec": "Detect dynamic Python `eval(...)` calls on non-constant expressions.",
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-eval-call\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Avoid dynamic eval(); use ast.literal_eval or json.loads.\n"
                "  patterns:\n"
                "  - pattern: eval($EXPR)\n"
                '  - pattern-not: eval("...")\n'
            ),
            "fixture": (
                "def bad_eval(user_expr):\n"
                "    # ruleid: tenon-py-eval-call\n"
                "    return eval(user_expr)\n\n"
                "def good_eval():\n"
                "    # ok: tenon-py-eval-call\n"
                "    return eval('1 + 1')\n"
            ),
        },
        {
            "id": "tenon-js-child-process-exec",
            "split": SplitName.TRAIN,
            "lang": "javascript",
            "cwe": "CWE-78",
            "spec": (
                "Detect Node.js `child_process.exec(...)` calls with non-literal command strings."
            ),
            "ext": "js",
            "yaml": (
                "rules:\n"
                "- id: tenon-js-child-process-exec\n"
                "  languages: [javascript]\n"
                "  severity: ERROR\n"
                "  message: Prefer execFile with argument array over shell-based exec.\n"
                "  patterns:\n"
                "  - pattern: child_process.exec($CMD, ...)\n"
                '  - pattern-not: child_process.exec("...", ...)\n'
            ),
            "fixture": (
                "const child_process = require('child_process');\n"
                "function bad(name) {\n"
                "  // ruleid: tenon-js-child-process-exec\n"
                "  child_process.exec('ls ' + name, () => {});\n"
                "}\n"
                "function good(name) {\n"
                "  // ok: tenon-js-child-process-exec\n"
                "  child_process.execFile('ls', [name], () => {});\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-go-insecure-tls-skip-verify",
            "split": SplitName.TRAIN,
            "lang": "go",
            "cwe": "CWE-295",
            "spec": "Detect Go `tls.Config` structs setting `InsecureSkipVerify: true`.",
            "ext": "go",
            "yaml": (
                "rules:\n"
                "- id: tenon-go-insecure-tls-skip-verify\n"
                "  languages: [go]\n"
                "  severity: ERROR\n"
                "  message: Do not disable TLS certificate verification.\n"
                "  pattern: |\n"
                "    tls.Config{..., InsecureSkipVerify: true, ...}\n"
            ),
            "fixture": (
                "package main\n"
                'import "crypto/tls"\n'
                "func bad() *tls.Config {\n"
                "\t// ruleid: tenon-go-insecure-tls-skip-verify\n"
                "\treturn &tls.Config{InsecureSkipVerify: true}\n"
                "}\n"
                "func good() *tls.Config {\n"
                "\t// ok: tenon-go-insecure-tls-skip-verify\n"
                "\treturn &tls.Config{MinVersion: tls.VersionTLS13}\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-java-runtime-exec",
            "split": SplitName.TRAIN,
            "lang": "java",
            "cwe": "CWE-78",
            "spec": (
                "Detect Java `Runtime.getRuntime().exec($CMD)` invoked with non-literal string."
            ),
            "ext": "java",
            "yaml": (
                "rules:\n"
                "- id: tenon-java-runtime-exec\n"
                "  languages: [java]\n"
                "  severity: ERROR\n"
                "  message: Avoid dynamic Runtime.exec; use ProcessBuilder safely.\n"
                "  patterns:\n"
                "  - pattern: Runtime.getRuntime().exec($CMD)\n"
                '  - pattern-not: Runtime.getRuntime().exec("...")\n'
            ),
            "fixture": (
                "public class Runner {\n"
                "  public void bad(String arg) throws Exception {\n"
                "    // ruleid: tenon-java-runtime-exec\n"
                '    Runtime.getRuntime().exec("ls " + arg);\n'
                "  }\n"
                "  public void good() throws Exception {\n"
                "    // ok: tenon-java-runtime-exec\n"
                '    Runtime.getRuntime().exec("ls");\n'
                "  }\n"
                "}\n"
            ),
        },
        # --- CALIBRATION ---
        {
            "id": "tenon-py-requests-verify-false",
            "split": SplitName.CALIBRATION,
            "lang": "python",
            "cwe": "CWE-295",
            "spec": (
                "Detect Python `requests` HTTP calls disabling TLS verification via `verify=False`."
            ),
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-requests-verify-false\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: TLS certificate verification must not be disabled.\n"
                "  pattern-either:\n"
                "  - pattern: requests.get(..., verify=False, ...)\n"
                "  - pattern: requests.post(..., verify=False, ...)\n"
                "  - pattern: requests.request(..., verify=False, ...)\n"
            ),
            "fixture": (
                "import requests\n\n"
                "def bad_req(url):\n"
                "    # ruleid: tenon-py-requests-verify-false\n"
                "    return requests.get(url, verify=False)\n\n"
                "def good_req(url):\n"
                "    # ok: tenon-py-requests-verify-false\n"
                "    return requests.get(url, verify=True)\n"
            ),
        },
        {
            "id": "tenon-ts-innerhtml-assign",
            "split": SplitName.CALIBRATION,
            "lang": "typescript",
            "cwe": "CWE-79",
            "spec": (
                "Detect TypeScript DOM `.innerHTML = $VAL` assignments with non-literal values."
            ),
            "ext": "ts",
            "yaml": (
                "rules:\n"
                "- id: tenon-ts-innerhtml-assign\n"
                "  languages: [typescript]\n"
                "  severity: ERROR\n"
                "  message: Use textContent or a DOM sanitizer instead of dynamic innerHTML.\n"
                "  patterns:\n"
                "  - pattern: $EL.innerHTML = $VAL\n"
                '  - pattern-not: $EL.innerHTML = "..."\n'
            ),
            "fixture": (
                "function bad(el: HTMLElement, msg: string) {\n"
                "  // ruleid: tenon-ts-innerhtml-assign\n"
                "  el.innerHTML = msg;\n"
                "}\n"
                "function good(el: HTMLElement, msg: string) {\n"
                "  // ok: tenon-ts-innerhtml-assign\n"
                "  el.textContent = msg;\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-go-weak-md5-hash",
            "split": SplitName.CALIBRATION,
            "lang": "go",
            "cwe": "CWE-328",
            "spec": "Detect Go usage of weak cryptographic hash `md5.New()` or `md5.Sum(...)`.",
            "ext": "go",
            "yaml": (
                "rules:\n"
                "- id: tenon-go-weak-md5-hash\n"
                "  languages: [go]\n"
                "  severity: WARNING\n"
                "  message: Use crypto/sha256 instead of weak crypto/md5.\n"
                "  pattern-either:\n"
                "  - pattern: md5.New()\n"
                "  - pattern: md5.Sum(...)\n"
            ),
            "fixture": (
                "package main\n"
                "import (\n"
                '\t"crypto/md5"\n'
                '\t"crypto/sha256"\n'
                ")\n"
                "func bad(b []byte) [16]byte {\n"
                "\t// ruleid: tenon-go-weak-md5-hash\n"
                "\treturn md5.Sum(b)\n"
                "}\n"
                "func good(b []byte) [32]byte {\n"
                "\t// ok: tenon-go-weak-md5-hash\n"
                "\treturn sha256.Sum256(b)\n"
                "}\n"
            ),
        },
        # --- HELDOUT_TEST (100% Apache-2.0 publicly reproducible held-out rules) ---
        {
            "id": "tenon-py-pickle-loads",
            "split": SplitName.HELDOUT_TEST,
            "lang": "python",
            "cwe": "CWE-502",
            "spec": (
                "Detect Python `pickle.loads(...)` or `pickle.load(...)` deserialization calls."
            ),
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-pickle-loads\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Avoid untrusted pickle deserialization; use json or safetensors.\n"
                "  pattern-either:\n"
                "  - pattern: pickle.loads(...)\n"
                "  - pattern: pickle.load(...)\n"
            ),
            "fixture": (
                "import json\n"
                "import pickle\n\n"
                "def bad_load(blob):\n"
                "    # ruleid: tenon-py-pickle-loads\n"
                "    return pickle.loads(blob)\n\n"
                "def good_load(raw):\n"
                "    # ok: tenon-py-pickle-loads\n"
                "    return json.loads(raw)\n"
            ),
        },
        {
            "id": "tenon-py-sqlite-fstring-execute",
            "split": SplitName.HELDOUT_TEST,
            "lang": "python",
            "cwe": "CWE-89",
            "spec": (
                "Detect Python SQL `.execute(...)` calls using string `.format(...)` "
                "or `%` interpolation."
            ),
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-sqlite-fstring-execute\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Use parameterized SQL queries instead of string formatting.\n"
                "  pattern-either:\n"
                '  - pattern: $CUR.execute("..." % ...)\n'
                '  - pattern: $CUR.execute("$Q".format(...))\n'
            ),
            "fixture": (
                "def bad_sql(cur, name):\n"
                "    # ruleid: tenon-py-sqlite-fstring-execute\n"
                "    cur.execute(\"SELECT * FROM users WHERE name = '{}'\" .format(name))\n\n"
                "def good_sql(cur, name):\n"
                "    # ok: tenon-py-sqlite-fstring-execute\n"
                "    cur.execute('SELECT * FROM users WHERE name = ?', (name,))\n"
            ),
        },
        {
            "id": "tenon-py-flask-debug-true",
            "split": SplitName.HELDOUT_TEST,
            "lang": "python",
            "cwe": "CWE-489",
            "spec": (
                "Detect Flask `app.run(..., debug=True)` enabling interactive Werkzeug debugger."
            ),
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-flask-debug-true\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Do not run Flask with debug=True in production.\n"
                "  pattern: $APP.run(..., debug=True, ...)\n"
            ),
            "fixture": (
                "def start_bad(app):\n"
                "    # ruleid: tenon-py-flask-debug-true\n"
                "    app.run(host='0.0.0.0', debug=True)\n\n"
                "def start_good(app):\n"
                "    # ok: tenon-py-flask-debug-true\n"
                "    app.run(host='127.0.0.1', debug=False)\n"
            ),
        },
        {
            "id": "tenon-js-eval-dynamic",
            "split": SplitName.HELDOUT_TEST,
            "lang": "javascript",
            "cwe": "CWE-95",
            "spec": "Detect dynamic JavaScript `eval($EXPR)` or `new Function($BODY)` calls.",
            "ext": "js",
            "yaml": (
                "rules:\n"
                "- id: tenon-js-eval-dynamic\n"
                "  languages: [javascript]\n"
                "  severity: ERROR\n"
                "  message: Avoid dynamic eval() and Function constructor.\n"
                "  pattern-either:\n"
                "  - patterns:\n"
                "    - pattern: eval($X)\n"
                '    - pattern-not: eval("...")\n'
                "  - pattern: new Function(...)\n"
            ),
            "fixture": (
                "function bad(expr) {\n"
                "  // ruleid: tenon-js-eval-dynamic\n"
                "  return eval(expr);\n"
                "}\n"
                "function good(raw) {\n"
                "  // ok: tenon-js-eval-dynamic\n"
                "  return JSON.parse(raw);\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-go-sql-concat-query",
            "split": SplitName.HELDOUT_TEST,
            "lang": "go",
            "cwe": "CWE-89",
            "spec": (
                "Detect Go `db.Query(fmt.Sprintf(...))` or `db.Exec(fmt.Sprintf(...))` "
                "SQL interpolation."
            ),
            "ext": "go",
            "yaml": (
                "rules:\n"
                "- id: tenon-go-sql-concat-query\n"
                "  languages: [go]\n"
                "  severity: ERROR\n"
                "  message: Use parameterized SQL placeholders instead of fmt.Sprintf.\n"
                "  pattern-either:\n"
                "  - pattern: $DB.Query(fmt.Sprintf(...), ...)\n"
                "  - pattern: $DB.Exec(fmt.Sprintf(...), ...)\n"
            ),
            "fixture": (
                "package main\n"
                "import (\n"
                '\t"database/sql"\n'
                '\t"fmt"\n'
                ")\n"
                "func bad(db *sql.DB, name string) {\n"
                "\t// ruleid: tenon-go-sql-concat-query\n"
                "\tdb.Query(fmt.Sprintf(\"SELECT * FROM u WHERE n='%s'\", name))\n"
                "}\n"
                "func good(db *sql.DB, name string) {\n"
                "\t// ok: tenon-go-sql-concat-query\n"
                '\tdb.Query("SELECT * FROM u WHERE n=$1", name)\n'
                "}\n"
            ),
        },
        {
            "id": "tenon-c-gets-call",
            "split": SplitName.HELDOUT_TEST,
            "lang": "c",
            "cwe": "CWE-120",
            "spec": "Detect unsafe C `gets(...)` calls lacking buffer bounds.",
            "ext": "c",
            "yaml": (
                "rules:\n"
                "- id: tenon-c-gets-call\n"
                "  languages: [c]\n"
                "  severity: ERROR\n"
                "  message: Replace unbounded gets() with fgets().\n"
                "  pattern: gets($BUF)\n"
            ),
            "fixture": (
                "#include <stdio.h>\n"
                "void bad_read(char *buf) {\n"
                "  // ruleid: tenon-c-gets-call\n"
                "  gets(buf);\n"
                "}\n"
                "void good_read(char *buf) {\n"
                "  // ok: tenon-c-gets-call\n"
                "  fgets(buf, 64, stdin);\n"
                "}\n"
            ),
        },
    ]


def _fetch_0xdea_mit_rules(
    raw_dir: Path,
    verifier: SemgrepRuleVerifier,
    *,
    max_rules: int = 36,
) -> tuple[list[tuple[SemgrepRuleSample, str]], int]:
    """Live-fetch MIT 0xdea/semgrep-rules paired fixtures and verify with real semgrep."""
    cache = raw_dir / "0xdea_semgrep_rules"
    cache.mkdir(parents=True, exist_ok=True)
    tree_cache = cache / "tree.json"

    if tree_cache.exists():
        tree_data = json.loads(tree_cache.read_text(encoding="utf-8"))
    else:
        try:
            out = subprocess.check_output(
                ["gh", "api", "repos/0xdea/semgrep-rules/git/trees/main?recursive=1"],
                text=True,
                timeout=25,
            )
            tree_data = json.loads(out)
            tree_cache.write_text(out, encoding="utf-8")
        except Exception:
            with make_http_client(timeout=25.0) as client:
                txt = fetch_cached_text(
                    "https://api.github.com/repos/0xdea/semgrep-rules/git/trees/main?recursive=1",
                    tree_cache,
                    client=client,
                )
                tree_data = json.loads(txt)

    blobs = [x["path"] for x in tree_data.get("tree", []) if x["type"] == "blob"]
    yaml_by_stem: dict[str, str] = {}
    test_by_stem: dict[str, str] = {}
    for p in blobs:
        if not p.startswith("rules/"):
            continue
        if p.endswith((".yml", ".yaml")):
            yaml_by_stem[p.rsplit(".", 1)[0]] = p
        elif "." in Path(p).name and not p.endswith((".md", ".txt", ".json")):
            test_by_stem[p.rsplit(".", 1)[0]] = p

    paired_stems = sorted(set(yaml_by_stem) & set(test_by_stem))
    verified: list[tuple[SemgrepRuleSample, str]] = []
    attempted = 0

    with make_http_client(timeout=25.0) as client:
        for idx, stem in enumerate(paired_stems):
            if len(verified) >= max_rules:
                break
            attempted += 1
            ypath = yaml_by_stem[stem]
            tpath = test_by_stem[stem]
            y_local = cache / (stem.replace("/", "__") + ".yaml")
            t_local = cache / (stem.replace("/", "__") + Path(tpath).suffix)
            try:
                y_txt = fetch_cached_text(
                    f"https://raw.githubusercontent.com/0xdea/semgrep-rules/main/{ypath}",
                    y_local,
                    client=client,
                )
                t_txt = fetch_cached_text(
                    f"https://raw.githubusercontent.com/0xdea/semgrep-rules/main/{tpath}",
                    t_local,
                    client=client,
                )
            except Exception:
                continue

            if "ruleid:" not in t_txt:
                continue
            try:
                parsed = yaml.safe_load(y_txt)
                rule0 = parsed["rules"][0]
                rule_id = str(rule0["id"])
                langs = rule0.get("languages") or ["c"]
                lang = str(langs[0]).lower()
                msg = str(rule0.get("message") or f"Detect pattern for {rule_id}").strip()
                cwe_raw = (rule0.get("metadata") or {}).get("cwe")
                cwe_id = None
                if isinstance(cwe_raw, list) and cwe_raw:
                    cwe_id = str(cwe_raw[0]).split(":", 1)[0].strip()
                elif isinstance(cwe_raw, str):
                    cwe_id = cwe_raw.split(":", 1)[0].strip()
            except Exception:
                continue

            # Deterministic split by rule family (60% train / 15% calib / 25% heldout).
            mod = idx % 20
            if mod < 12:
                split = SplitName.TRAIN
            elif mod < 15:
                split = SplitName.CALIBRATION
            else:
                split = SplitName.HELDOUT_TEST

            hard_neg = _HARD_NEGATIVE_BY_LANG.get(lang, {})
            sample = SemgrepRuleSample(
                sample_id=f"0xdea_{split.value}_{rule_id}",
                split=split,
                source_dataset="0xdea/semgrep-rules",
                language=lang,
                cwe_id=cwe_id,
                rule_spec=f"Author a Semgrep YAML rule for {lang} ({cwe_id or 'security'}): {msg}",
                test_fixture_filename=Path(tpath).name,
                test_fixture_content=t_txt,
                hard_negative_fixtures=hard_neg,
                rule_license="MIT",
                redacted_upstream=False,
                leakage=LeakageKeys(
                    repo_slug=f"0xdea-rules/{rule_id}",
                    project_name=f"0xdea_{rule_id}",
                    source_license="MIT",
                    content_sha256=sha256_text(y_txt + t_txt),
                ),
                metadata={"upstream_rule_path": ypath, "external_fixed_benchmark": True},
            )
            res = verifier.verify(sample, SemgrepRulePred(rule_yaml=y_txt, rule_id=rule_id))
            if res.passed:
                verified.append((sample, y_txt))

    return verified, attempted


def build_track_d1_splits(
    raw_dir: Path,
    *,
    max_0xdea: int = 36,
) -> tuple[dict[SplitName, list[SemgrepRuleSample]], dict[str, str]]:
    """Build 100% MIT/Apache-2.0 Track D1 splits live-verified via real semgrep."""
    verifier = SemgrepRuleVerifier(timeout_s=30)
    splits: dict[SplitName, list[SemgrepRuleSample]] = {
        SplitName.TRAIN: [],
        SplitName.CALIBRATION: [],
        SplitName.HELDOUT_TEST: [],
    }
    ref_rules: dict[str, str] = {}

    # 1. Original Apache-2.0 multi-language rules (Python/JS/TS/Go/Java/C).
    for item in _original_apache_rules():
        lang = item["lang"]
        sample = SemgrepRuleSample(
            sample_id=f"tenon_rule_{item['id']}",
            split=item["split"],
            source_dataset="tenon/Apache-2.0-Semgrep-Rules",
            language=lang,
            cwe_id=item["cwe"],
            rule_spec=item["spec"],
            test_fixture_filename=f"{item['id']}.{item['ext']}",
            test_fixture_content=item["fixture"],
            hard_negative_fixtures=_HARD_NEGATIVE_BY_LANG.get(lang, {}),
            rule_license="Apache-2.0",
            redacted_upstream=False,
            leakage=LeakageKeys(
                repo_slug=f"tenon-rules/{item['id']}",
                project_name=item["id"],
                source_license="Apache-2.0",
                content_sha256=sha256_text(item["yaml"] + item["fixture"]),
            ),
            metadata={"external_fixed_benchmark": True},
        )
        res = verifier.verify(sample, SemgrepRulePred(rule_yaml=item["yaml"], rule_id=item["id"]))
        if not res.passed:
            raise RuntimeError(
                f"Reference Semgrep rule failed live verification for {item['id']}: {res}"
            )
        splits[item["split"]].append(sample)
        ref_rules[sample.sample_id] = item["yaml"]

    # 2. Live-verified MIT 0xdea/semgrep-rules.
    mit_pairs, _ = _fetch_0xdea_mit_rules(raw_dir, verifier, max_rules=max_0xdea)
    for sample, ref_yaml in mit_pairs:
        splits[sample.split].append(sample)
        ref_rules[sample.sample_id] = ref_yaml

    return splits, ref_rules


def load_optional_semgrep_rules_auxiliary(
    rule_id: str,
    language: str,
    cwe_id: str | None,
    rule_spec: str,
    fixture_filename: str,
) -> SemgrepRuleSample:
    """Create a redacted auxiliary eval shell for local-only semgrep/semgrep-rules checks.

    Upstream YAML and test fixture text are intentionally omitted (`redacted_upstream=True`) so
    Semgrep Rules License v1.0 content never enters git repos or published evaluation logs.
    """
    return SemgrepRuleSample(
        sample_id=f"aux_semgrep_rules_{rule_id}",
        split=SplitName.HELDOUT_TEST,
        source_dataset="semgrep/semgrep-rules",
        language=language,
        cwe_id=cwe_id,
        rule_spec=rule_spec,
        test_fixture_filename=fixture_filename,
        test_fixture_content="",
        rule_license="Semgrep-Rules-License-1.0",
        redacted_upstream=True,
        leakage=LeakageKeys(
            repo_slug=f"semgrep/semgrep-rules::{rule_id}",
            project_name=f"semgrep_rule_{rule_id}",
            source_license="Semgrep-Rules-License-1.0",
        ),
        metadata={"local_only_auxiliary": True, "external_fixed_benchmark": True},
    )


def _expanded_original_apache_train_rules() -> list[dict[str, Any]]:
    """Additional train-only Apache-2.0 Semgrep rules across Py/JS/TS/Go/Java/C."""
    return [
        # --- Python (8) ---
        {
            "id": "tenon-py-os-system-call",
            "lang": "python",
            "cwe": "CWE-78",
            "spec": (
                "Detect Python `os.system(...)` and `os.popen(...)` shell calls on dynamic args."
            ),
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-os-system-call\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Avoid dynamic os.system/os.popen; use subprocess argv list.\n"
                "  pattern-either:\n"
                "  - patterns:\n"
                "    - pattern: os.system($CMD)\n"
                '    - pattern-not: os.system("...")\n'
                "  - patterns:\n"
                "    - pattern: os.popen($CMD, ...)\n"
                '    - pattern-not: os.popen("...", ...)\n'
            ),
            "fixture": (
                "import os\n\n"
                "def bad_cmd(target):\n"
                "    # ruleid: tenon-py-os-system-call\n"
                "    os.system('ping -c 1 ' + target)\n"
                "    # ruleid: tenon-py-os-system-call\n"
                "    os.popen(target)\n\n"
                "def good_cmd():\n"
                "    # ok: tenon-py-os-system-call\n"
                "    os.system('uname -a')\n"
            ),
        },
        {
            "id": "tenon-py-marshal-loads",
            "lang": "python",
            "cwe": "CWE-502",
            "spec": "Detect Python `marshal.loads(...)` or `marshal.load(...)` deserialization.",
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-marshal-loads\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Avoid marshal.load/loads on untrusted data; use JSON.\n"
                "  pattern-either:\n"
                "  - pattern: marshal.loads(...)\n"
                "  - pattern: marshal.load(...)\n"
            ),
            "fixture": (
                "import json\nimport marshal\n\n"
                "def bad_deser(blob):\n"
                "    # ruleid: tenon-py-marshal-loads\n"
                "    return marshal.loads(blob)\n\n"
                "def good_deser(raw):\n"
                "    # ok: tenon-py-marshal-loads\n"
                "    return json.loads(raw)\n"
            ),
        },
        {
            "id": "tenon-py-hashlib-md5",
            "lang": "python",
            "cwe": "CWE-328",
            "spec": "Detect Python `hashlib.md5(...)` calls not explicitly marked non-security.",
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-hashlib-md5\n"
                "  languages: [python]\n"
                "  severity: WARNING\n"
                "  message: Use hashlib.sha256 instead of MD5 for security digests.\n"
                "  patterns:\n"
                "  - pattern: hashlib.md5(...)\n"
                "  - pattern-not: hashlib.md5(..., usedforsecurity=False, ...)\n"
            ),
            "fixture": (
                "import hashlib\n\n"
                "def bad_hash(data):\n"
                "    # ruleid: tenon-py-hashlib-md5\n"
                "    return hashlib.md5(data).hexdigest()\n\n"
                "def good_hash(data):\n"
                "    # ok: tenon-py-hashlib-md5\n"
                "    return hashlib.md5(data, usedforsecurity=False).hexdigest()\n"
                "    # ok: tenon-py-hashlib-md5\n"
                "    return hashlib.sha256(data).hexdigest()\n"
            ),
        },
        {
            "id": "tenon-py-etree-fromstring",
            "lang": "python",
            "cwe": "CWE-611",
            "spec": "Detect unsafe `xml.etree.ElementTree.fromstring` or `.parse` XML parsing.",
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-etree-fromstring\n"
                "  languages: [python]\n"
                "  severity: WARNING\n"
                "  message: Prefer defusedxml.ElementTree over stdlib xml.etree.ElementTree.\n"
                "  pattern-either:\n"
                "  - pattern: xml.etree.ElementTree.fromstring(...)\n"
                "  - pattern: xml.etree.ElementTree.parse(...)\n"
            ),
            "fixture": (
                "import xml.etree.ElementTree\n\n"
                "def bad_xml(raw):\n"
                "    # ruleid: tenon-py-etree-fromstring\n"
                "    return xml.etree.ElementTree.fromstring(raw)\n\n"
                "def good_xml(parser, raw):\n"
                "    # ok: tenon-py-etree-fromstring\n"
                "    return parser.safe_parse(raw)\n"
            ),
        },
        {
            "id": "tenon-py-tempfile-mktemp",
            "lang": "python",
            "cwe": "CWE-377",
            "spec": "Detect deprecated insecure `tempfile.mktemp(...)` calls.",
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-tempfile-mktemp\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Use tempfile.NamedTemporaryFile or mkstemp instead of mktemp.\n"
                "  pattern: tempfile.mktemp(...)\n"
            ),
            "fixture": (
                "import tempfile\n\n"
                "def bad_tmp():\n"
                "    # ruleid: tenon-py-tempfile-mktemp\n"
                "    return tempfile.mktemp(suffix='.tmp')\n\n"
                "def good_tmp():\n"
                "    # ok: tenon-py-tempfile-mktemp\n"
                "    return tempfile.mkstemp(suffix='.tmp')\n"
            ),
        },
        {
            "id": "tenon-py-tarfile-extractall-unfiltered",
            "lang": "python",
            "cwe": "CWE-22",
            "spec": (
                "Detect `tarfile` `.extractall(...)` calls missing an explicit `filter=` guard."
            ),
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-tarfile-extractall-unfiltered\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Pass filter='data' to tar.extractall() to prevent path traversal.\n"
                "  patterns:\n"
                "  - pattern: $TAR.extractall(...)\n"
                "  - pattern-not: $TAR.extractall(..., filter=$F, ...)\n"
            ),
            "fixture": (
                "def bad_extract(tar, dst):\n"
                "    # ruleid: tenon-py-tarfile-extractall-unfiltered\n"
                "    tar.extractall(dst)\n\n"
                "def good_extract(tar, dst):\n"
                "    # ok: tenon-py-tarfile-extractall-unfiltered\n"
                "    tar.extractall(dst, filter='data')\n"
            ),
        },
        {
            "id": "tenon-py-jinja2-autoescape-false",
            "lang": "python",
            "cwe": "CWE-79",
            "spec": "Detect `jinja2.Environment(..., autoescape=False)` disabling HTML escaping.",
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-jinja2-autoescape-false\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Enable autoescape=True in jinja2.Environment.\n"
                "  pattern: jinja2.Environment(..., autoescape=False, ...)\n"
            ),
            "fixture": (
                "import jinja2\n\n"
                "def bad_env():\n"
                "    # ruleid: tenon-py-jinja2-autoescape-false\n"
                "    return jinja2.Environment(autoescape=False)\n\n"
                "def good_env():\n"
                "    # ok: tenon-py-jinja2-autoescape-false\n"
                "    return jinja2.Environment(autoescape=True)\n"
            ),
        },
        {
            "id": "tenon-py-jwt-no-verify",
            "lang": "python",
            "cwe": "CWE-347",
            "spec": "Detect PyJWT `jwt.decode(...)` disabling signature verification.",
            "ext": "py",
            "yaml": (
                "rules:\n"
                "- id: tenon-py-jwt-no-verify\n"
                "  languages: [python]\n"
                "  severity: ERROR\n"
                "  message: Do not disable JWT signature verification.\n"
                "  pattern: 'jwt.decode(..., options={\"verify_signature\": False}, ...)'\n"
            ),
            "fixture": (
                "import jwt\n\n"
                "def bad_jwt(tok):\n"
                "    # ruleid: tenon-py-jwt-no-verify\n"
                "    return jwt.decode(tok, options={'verify_signature': False})\n\n"
                "def good_jwt(tok, key):\n"
                "    # ok: tenon-py-jwt-no-verify\n"
                "    return jwt.decode(tok, key, algorithms=['HS256'])\n"
            ),
        },
        # --- JavaScript / TypeScript (6) ---
        {
            "id": "tenon-js-document-write",
            "lang": "javascript",
            "cwe": "CWE-79",
            "spec": "Detect dynamic `document.write($X)` calls with non-literal strings.",
            "ext": "js",
            "yaml": (
                "rules:\n"
                "- id: tenon-js-document-write\n"
                "  languages: [javascript]\n"
                "  severity: ERROR\n"
                "  message: Avoid dynamic document.write(); use DOM APIs with textContent.\n"
                "  patterns:\n"
                "  - pattern: document.write($X)\n"
                '  - pattern-not: document.write("...")\n'
            ),
            "fixture": (
                "function bad(msg) {\n"
                "  // ruleid: tenon-js-document-write\n"
                "  document.write(msg);\n"
                "}\n"
                "function good() {\n"
                "  // ok: tenon-js-document-write\n"
                "  document.write('static');\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-js-reject-unauthorized-false",
            "lang": "javascript",
            "cwe": "CWE-295",
            "spec": "Detect Node.js TLS options setting `rejectUnauthorized: false`.",
            "ext": "js",
            "yaml": (
                "rules:\n"
                "- id: tenon-js-reject-unauthorized-false\n"
                "  languages: [javascript]\n"
                "  severity: ERROR\n"
                '  message: "Do not disable TLS validation via rejectUnauthorized=false."\n'
                "  pattern: '{..., rejectUnauthorized: false, ...}'\n"
            ),
            "fixture": (
                "const https = require('https');\n"
                "function bad() {\n"
                "  // ruleid: tenon-js-reject-unauthorized-false\n"
                "  return new https.Agent({ rejectUnauthorized: false });\n"
                "}\n"
                "function good() {\n"
                "  // ok: tenon-js-reject-unauthorized-false\n"
                "  return new https.Agent({ rejectUnauthorized: true });\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-js-vm-run-context",
            "lang": "javascript",
            "cwe": "CWE-94",
            "spec": (
                "Detect Node.js `vm.runInNewContext` or `vm.runInThisContext` dynamic execution."
            ),
            "ext": "js",
            "yaml": (
                "rules:\n"
                "- id: tenon-js-vm-run-context\n"
                "  languages: [javascript]\n"
                "  severity: ERROR\n"
                "  message: Node vm module is not a security sandbox for untrusted code.\n"
                "  pattern-either:\n"
                "  - pattern: vm.runInNewContext($CODE, ...)\n"
                "  - pattern: vm.runInThisContext($CODE, ...)\n"
            ),
            "fixture": (
                "const vm = require('vm');\n"
                "function bad(src) {\n"
                "  // ruleid: tenon-js-vm-run-context\n"
                "  return vm.runInNewContext(src, {});\n"
                "}\n"
                "function good(raw) {\n"
                "  // ok: tenon-js-vm-run-context\n"
                "  return JSON.parse(raw);\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-js-crypto-createhash-md5",
            "lang": "javascript",
            "cwe": "CWE-328",
            "spec": "Detect Node.js `crypto.createHash('md5')` or `'sha1'` weak hash calls.",
            "ext": "js",
            "yaml": (
                "rules:\n"
                "- id: tenon-js-crypto-createhash-md5\n"
                "  languages: [javascript]\n"
                "  severity: WARNING\n"
                "  message: Use sha256 instead of md5/sha1 in crypto.createHash.\n"
                "  pattern-either:\n"
                '  - pattern: crypto.createHash("md5")\n'
                '  - pattern: crypto.createHash("sha1")\n'
            ),
            "fixture": (
                "const crypto = require('crypto');\n"
                "function bad(s) {\n"
                "  // ruleid: tenon-js-crypto-createhash-md5\n"
                "  return crypto.createHash('md5').update(s).digest('hex');\n"
                "}\n"
                "function good(s) {\n"
                "  // ok: tenon-js-crypto-createhash-md5\n"
                "  return crypto.createHash('sha256').update(s).digest('hex');\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-ts-execsync-dynamic",
            "lang": "typescript",
            "cwe": "CWE-78",
            "spec": (
                "Detect TypeScript `child_process.execSync($CMD, ...)` with non-literal command."
            ),
            "ext": "ts",
            "yaml": (
                "rules:\n"
                "- id: tenon-ts-execsync-dynamic\n"
                "  languages: [typescript]\n"
                "  severity: ERROR\n"
                "  message: Prefer execFileSync with argument array over shell execSync.\n"
                "  patterns:\n"
                "  - pattern: child_process.execSync($CMD, ...)\n"
                '  - pattern-not: child_process.execSync("...", ...)\n'
            ),
            "fixture": (
                "import * as child_process from 'child_process';\n"
                "function bad(arg: string): Buffer {\n"
                "  // ruleid: tenon-ts-execsync-dynamic\n"
                "  return child_process.execSync('cat ' + arg);\n"
                "}\n"
                "function good(arg: string): Buffer {\n"
                "  // ok: tenon-ts-execsync-dynamic\n"
                "  return child_process.execFileSync('cat', [arg]);\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-ts-new-function-dynamic",
            "lang": "typescript",
            "cwe": "CWE-95",
            "spec": "Detect TypeScript `new Function(...)` dynamic code compilation.",
            "ext": "ts",
            "yaml": (
                "rules:\n"
                "- id: tenon-ts-new-function-dynamic\n"
                "  languages: [typescript]\n"
                "  severity: ERROR\n"
                "  message: Avoid new Function() dynamic evaluation in TypeScript.\n"
                "  pattern: new Function(...)\n"
            ),
            "fixture": (
                "function bad(body: string): unknown {\n"
                "  // ruleid: tenon-ts-new-function-dynamic\n"
                "  const fn = new Function('x', body);\n"
                "  return fn(1);\n"
                "}\n"
                "function good(raw: string): unknown {\n"
                "  // ok: tenon-ts-new-function-dynamic\n"
                "  return JSON.parse(raw);\n"
                "}\n"
            ),
        },
        # --- Go (5) ---
        {
            "id": "tenon-go-exec-shell-c",
            "lang": "go",
            "cwe": "CWE-78",
            "spec": 'Detect Go `exec.Command("sh", "-c", $CMD)` or `bash -c` with dynamic input.',
            "ext": "go",
            "yaml": (
                "rules:\n"
                "- id: tenon-go-exec-shell-c\n"
                "  languages: [go]\n"
                "  severity: ERROR\n"
                "  message: Avoid invoking sh/bash -c with dynamic command strings.\n"
                "  pattern-either:\n"
                "  - patterns:\n"
                '    - pattern: exec.Command("sh", "-c", $CMD)\n'
                '    - pattern-not: exec.Command("sh", "-c", "...")\n'
                "  - patterns:\n"
                '    - pattern: exec.Command("bash", "-c", $CMD)\n'
                '    - pattern-not: exec.Command("bash", "-c", "...")\n'
            ),
            "fixture": (
                'package main\nimport "os/exec"\n'
                "func bad(arg string) {\n"
                "\t// ruleid: tenon-go-exec-shell-c\n"
                '\t_ = exec.Command("sh", "-c", "ls "+arg)\n'
                "}\n"
                "func good(arg string) {\n"
                "\t// ok: tenon-go-exec-shell-c\n"
                '\t_ = exec.Command("ls", arg)\n'
                "}\n"
            ),
        },
        {
            "id": "tenon-go-template-html-cast",
            "lang": "go",
            "cwe": "CWE-79",
            "spec": (
                "Detect Go `template.HTML($VAL)` casts on non-literal strings bypassing escaping."
            ),
            "ext": "go",
            "yaml": (
                "rules:\n"
                "- id: tenon-go-template-html-cast\n"
                "  languages: [go]\n"
                "  severity: ERROR\n"
                "  message: Casting dynamic strings to template.HTML disables XSS auto-escaping.\n"
                "  patterns:\n"
                "  - pattern: template.HTML($X)\n"
                '  - pattern-not: template.HTML("...")\n'
            ),
            "fixture": (
                'package main\nimport "html/template"\n'
                "func bad(user string) template.HTML {\n"
                "\t// ruleid: tenon-go-template-html-cast\n"
                "\treturn template.HTML(user)\n"
                "}\n"
                "func good() template.HTML {\n"
                "\t// ok: tenon-go-template-html-cast\n"
                '\treturn template.HTML("<b>ok</b>")\n'
                "}\n"
            ),
        },
        {
            "id": "tenon-go-weak-sha1",
            "lang": "go",
            "cwe": "CWE-328",
            "spec": "Detect Go usage of weak cryptographic hash `sha1.New()` or `sha1.Sum(...)`.",
            "ext": "go",
            "yaml": (
                "rules:\n"
                "- id: tenon-go-weak-sha1\n"
                "  languages: [go]\n"
                "  severity: WARNING\n"
                "  message: Use crypto/sha256 instead of weak crypto/sha1.\n"
                "  pattern-either:\n"
                "  - pattern: sha1.New()\n"
                "  - pattern: sha1.Sum(...)\n"
            ),
            "fixture": (
                'package main\nimport (\n\t"crypto/sha1"\n\t"crypto/sha256"\n)\n'
                "func bad(b []byte) [20]byte {\n"
                "\t// ruleid: tenon-go-weak-sha1\n"
                "\treturn sha1.Sum(b)\n"
                "}\n"
                "func good(b []byte) [32]byte {\n"
                "\t// ok: tenon-go-weak-sha1\n"
                "\treturn sha256.Sum256(b)\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-go-http-listen-plaintext",
            "lang": "go",
            "cwe": "CWE-319",
            "spec": "Detect Go `http.ListenAndServe(...)` serving plaintext HTTP without TLS.",
            "ext": "go",
            "yaml": (
                "rules:\n"
                "- id: tenon-go-http-listen-plaintext\n"
                "  languages: [go]\n"
                "  severity: WARNING\n"
                "  message: Prefer http.ListenAndServeTLS for network-exposed Go HTTP servers.\n"
                "  pattern: http.ListenAndServe($ADDR, $HANDLER)\n"
            ),
            "fixture": (
                'package main\nimport "net/http"\n'
                "func bad(h http.Handler) error {\n"
                "\t// ruleid: tenon-go-http-listen-plaintext\n"
                '\treturn http.ListenAndServe(":8080", h)\n'
                "}\n"
                "func good(h http.Handler) error {\n"
                "\t// ok: tenon-go-http-listen-plaintext\n"
                '\treturn http.ListenAndServeTLS(":8443", "c.pem", "k.pem", h)\n'
                "}\n"
            ),
        },
        {
            "id": "tenon-go-filepath-join-direct-open",
            "lang": "go",
            "cwe": "CWE-22",
            "spec": "Detect Go `os.Open(filepath.Join($BASE, $REQ))` without Clean/Rel check.",
            "ext": "go",
            "yaml": (
                "rules:\n"
                "- id: tenon-go-filepath-join-direct-open\n"
                "  languages: [go]\n"
                "  severity: WARNING\n"
                "  message: Validate resolved path containment before calling os.Open.\n"
                "  pattern: os.Open(filepath.Join($BASE, $USER))\n"
            ),
            "fixture": (
                'package main\nimport (\n\t"os"\n\t"path/filepath"\n)\n'
                "func bad(root, name string) (*os.File, error) {\n"
                "\t// ruleid: tenon-go-filepath-join-direct-open\n"
                "\treturn os.Open(filepath.Join(root, name))\n"
                "}\n"
                "func good(safePath string) (*os.File, error) {\n"
                "\t// ok: tenon-go-filepath-join-direct-open\n"
                "\treturn os.Open(safePath)\n"
                "}\n"
            ),
        },
        # --- Java (4) ---
        {
            "id": "tenon-java-objectinputstream-read",
            "lang": "java",
            "cwe": "CWE-502",
            "spec": "Detect Java `ObjectInputStream.readObject()` unsafe deserialization.",
            "ext": "java",
            "yaml": (
                "rules:\n"
                "- id: tenon-java-objectinputstream-read\n"
                "  languages: [java]\n"
                "  severity: ERROR\n"
                "  message: Avoid raw Java ObjectInputStream.readObject() on untrusted streams.\n"
                "  pattern: |\n"
                "    ObjectInputStream $OIS = new ObjectInputStream(...);\n"
                "    ...\n"
                "    $OIS.readObject();\n"
            ),
            "fixture": (
                "import java.io.*;\n"
                "public class Loader {\n"
                "  public Object bad(InputStream in) throws Exception {\n"
                "    // ruleid: tenon-java-objectinputstream-read\n"
                "    ObjectInputStream ois = new ObjectInputStream(in);\n"
                "    return ois.readObject();\n"
                "  }\n"
                "  public String good(String s) {\n"
                "    // ok: tenon-java-objectinputstream-read\n"
                "    return s.trim();\n"
                "  }\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-java-cipher-des",
            "lang": "java",
            "cwe": "CWE-327",
            "spec": "Detect Java `Cipher.getInstance` requesting weak DES or ECB modes.",
            "ext": "java",
            "yaml": (
                "rules:\n"
                "- id: tenon-java-cipher-des\n"
                "  languages: [java]\n"
                "  severity: ERROR\n"
                "  message: Use AES/GCM/NoPadding instead of DES or ECB cipher modes.\n"
                "  pattern-either:\n"
                '  - pattern: Cipher.getInstance("DES")\n'
                '  - pattern: Cipher.getInstance("DES/ECB/PKCS5Padding")\n'
                '  - pattern: Cipher.getInstance("AES/ECB/PKCS5Padding")\n'
            ),
            "fixture": (
                "import javax.crypto.Cipher;\n"
                "public class CryptoUtil {\n"
                "  public Cipher bad() throws Exception {\n"
                "    // ruleid: tenon-java-cipher-des\n"
                '    return Cipher.getInstance("AES/ECB/PKCS5Padding");\n'
                "  }\n"
                "  public Cipher good() throws Exception {\n"
                "    // ok: tenon-java-cipher-des\n"
                '    return Cipher.getInstance("AES/GCM/NoPadding");\n'
                "  }\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-java-statement-concat-sql",
            "lang": "java",
            "cwe": "CWE-89",
            "spec": "Detect Java JDBC `executeQuery` with string concatenation (`+`).",
            "ext": "java",
            "yaml": (
                "rules:\n"
                "- id: tenon-java-statement-concat-sql\n"
                "  languages: [java]\n"
                "  severity: ERROR\n"
                "  message: Use PreparedStatement placeholders instead of concatenating SQL.\n"
                '  pattern: $STMT.executeQuery("..." + $VAR)\n'
            ),
            "fixture": (
                "import java.sql.*;\n"
                "public class Repo {\n"
                "  public ResultSet bad(Statement st, String id) throws Exception {\n"
                "    // ruleid: tenon-java-statement-concat-sql\n"
                '    return st.executeQuery("SELECT * FROM t WHERE id=" + id);\n'
                "  }\n"
                "  public ResultSet good(PreparedStatement ps) throws Exception {\n"
                "    // ok: tenon-java-statement-concat-sql\n"
                "    return ps.executeQuery();\n"
                "  }\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-java-md5-messagedigest",
            "lang": "java",
            "cwe": "CWE-328",
            "spec": 'Detect Java `MessageDigest.getInstance("MD5")` or `"SHA-1"` weak digests.',
            "ext": "java",
            "yaml": (
                "rules:\n"
                "- id: tenon-java-md5-messagedigest\n"
                "  languages: [java]\n"
                "  severity: WARNING\n"
                "  message: Prefer SHA-256 over MD5 or SHA-1 in MessageDigest.\n"
                "  pattern-either:\n"
                '  - pattern: MessageDigest.getInstance("MD5")\n'
                '  - pattern: MessageDigest.getInstance("SHA-1")\n'
            ),
            "fixture": (
                "import java.security.MessageDigest;\n"
                "public class HashUtil {\n"
                "  public MessageDigest bad() throws Exception {\n"
                "    // ruleid: tenon-java-md5-messagedigest\n"
                '    return MessageDigest.getInstance("MD5");\n'
                "  }\n"
                "  public MessageDigest good() throws Exception {\n"
                "    // ok: tenon-java-md5-messagedigest\n"
                '    return MessageDigest.getInstance("SHA-256");\n'
                "  }\n"
                "}\n"
            ),
        },
        # --- C (3) ---
        {
            "id": "tenon-c-strcpy-unbounded",
            "lang": "c",
            "cwe": "CWE-120",
            "spec": "Detect unbounded C `strcpy($DST, $SRC)` calls.",
            "ext": "c",
            "yaml": (
                "rules:\n"
                "- id: tenon-c-strcpy-unbounded\n"
                "  languages: [c]\n"
                "  severity: ERROR\n"
                "  message: Replace unbounded strcpy() with bounded snprintf/strlcpy.\n"
                "  pattern: strcpy($DST, $SRC)\n"
            ),
            "fixture": (
                "#include <string.h>\n"
                "void bad_cp(char *dst, const char *src) {\n"
                "  // ruleid: tenon-c-strcpy-unbounded\n"
                "  strcpy(dst, src);\n"
                "}\n"
                "void good_cp(char *dst, const char *src, size_t n) {\n"
                "  // ok: tenon-c-strcpy-unbounded\n"
                "  strncpy(dst, src, n - 1);\n"
                "}\n"
            ),
        },
        {
            "id": "tenon-c-sprintf-unbounded",
            "lang": "c",
            "cwe": "CWE-120",
            "spec": "Detect unbounded C `sprintf($BUF, ...)` calls lacking buffer length.",
            "ext": "c",
            "yaml": (
                "rules:\n"
                "- id: tenon-c-sprintf-unbounded\n"
                "  languages: [c]\n"
                "  severity: ERROR\n"
                "  message: Replace sprintf() with bounded snprintf().\n"
                "  pattern: sprintf($BUF, ...)\n"
            ),
            "fixture": (
                "#include <stdio.h>\n"
                "void bad_fmt(char *buf, const char *s) {\n"
                "  // ruleid: tenon-c-sprintf-unbounded\n"
                '  sprintf(buf, "%s", s);\n'
                "}\n"
                "void good_fmt(char *buf, size_t n, const char *s) {\n"
                "  // ok: tenon-c-sprintf-unbounded\n"
                '  snprintf(buf, n, "%s", s);\n'
                "}\n"
            ),
        },
        {
            "id": "tenon-c-system-nonliteral",
            "lang": "c",
            "cwe": "CWE-78",
            "spec": "Detect C `system($CMD)` calls with non-literal command strings.",
            "ext": "c",
            "yaml": (
                "rules:\n"
                "- id: tenon-c-system-nonliteral\n"
                "  languages: [c]\n"
                "  severity: ERROR\n"
                "  message: Avoid dynamic system() calls; use execve with explicit argv.\n"
                "  patterns:\n"
                "  - pattern: system($CMD)\n"
                '  - pattern-not: system("...")\n'
            ),
            "fixture": (
                "#include <stdlib.h>\n"
                "int bad_sys(const char *cmd) {\n"
                "  // ruleid: tenon-c-system-nonliteral\n"
                "  return system(cmd);\n"
                "}\n"
                "int good_sys(void) {\n"
                "  // ok: tenon-c-system-nonliteral\n"
                '  return system("true");\n'
                "}\n"
            ),
        },
    ]


def _fetch_elttam_mit_train_rules(
    raw_dir: Path,
    verifier: SemgrepRuleVerifier,
    *,
    allowed_langs: frozenset[str] = frozenset(
        {"python", "javascript", "typescript", "go", "java", "c"}
    ),
) -> list[tuple[SemgrepRuleSample, str]]:
    """Fetch & live-verify MIT elttam/semgrep-rules strictly for Track D1 TRAIN split."""
    cache = raw_dir / "elttam_semgrep_rules"
    cache.mkdir(parents=True, exist_ok=True)
    tree_cache = cache / "tree.json"

    if tree_cache.exists():
        tree_data = json.loads(tree_cache.read_text(encoding="utf-8"))
    else:
        try:
            out = subprocess.check_output(
                ["gh", "api", "repos/elttam/semgrep-rules/git/trees/main?recursive=1"],
                text=True,
                timeout=25,
            )
            tree_data = json.loads(out)
            tree_cache.write_text(out, encoding="utf-8")
        except Exception:
            with make_http_client(timeout=25.0) as client:
                txt = fetch_cached_text(
                    "https://api.github.com/repos/elttam/semgrep-rules/git/trees/main?recursive=1",
                    tree_cache,
                    client=client,
                )
                tree_data = json.loads(txt)

    blobs = [x["path"] for x in tree_data.get("tree", []) if x["type"] == "blob"]
    yaml_by_stem: dict[str, str] = {}
    test_by_stem: dict[str, str] = {}
    for p in blobs:
        if p.endswith((".yml", ".yaml")):
            yaml_by_stem[p.rsplit(".", 1)[0]] = p
        elif "." in Path(p).name and not p.endswith((".md", ".txt", ".json")):
            test_by_stem[p.rsplit(".", 1)[0]] = p

    paired_stems = sorted(set(yaml_by_stem) & set(test_by_stem))
    candidates: list[tuple[SemgrepRuleSample, str, str]] = []

    with make_http_client(timeout=25.0) as client:
        for stem in paired_stems:
            ypath = yaml_by_stem[stem]
            tpath = test_by_stem[stem]
            y_local = cache / (stem.replace("/", "__") + ".yaml")
            t_local = cache / (stem.replace("/", "__") + Path(tpath).suffix)
            try:
                y_txt = fetch_cached_text(
                    f"https://raw.githubusercontent.com/elttam/semgrep-rules/main/{ypath}",
                    y_local,
                    client=client,
                )
                t_txt = fetch_cached_text(
                    f"https://raw.githubusercontent.com/elttam/semgrep-rules/main/{tpath}",
                    t_local,
                    client=client,
                )
            except Exception:
                continue
            if "ruleid:" not in t_txt or _HOST_PATH_RE.search(y_txt) or _HOST_PATH_RE.search(t_txt):
                continue
            try:
                parsed = yaml.safe_load(y_txt)
                rules = parsed.get("rules") if isinstance(parsed, dict) else None
                if not rules or not isinstance(rules, list) or len(rules) != 1:
                    continue
                rule0 = rules[0]
                rule_id = str(rule0["id"]).strip()
                langs = [str(lg).lower() for lg in (rule0.get("languages") or [])]
                lang = next((lg for lg in langs if lg in allowed_langs), None)
                if not lang:
                    continue
                msg = str(rule0.get("message") or f"Detect pattern for {rule_id}").strip()
                cwe_raw = (rule0.get("metadata") or {}).get("cwe")
                cwe_id = None
                if isinstance(cwe_raw, list) and cwe_raw:
                    cwe_id = str(cwe_raw[0]).split(":", 1)[0].strip()
                elif isinstance(cwe_raw, str):
                    cwe_id = cwe_raw.split(":", 1)[0].strip()
            except Exception:
                continue

            sample = SemgrepRuleSample(
                sample_id=f"elttam_train_{rule_id}",
                split=SplitName.TRAIN,
                source_dataset="elttam/semgrep-rules",
                language=lang,
                cwe_id=cwe_id,
                rule_spec=f"Author a Semgrep YAML rule for {lang} ({cwe_id or 'security'}): {msg}",
                test_fixture_filename=Path(tpath).name,
                test_fixture_content=t_txt,
                hard_negative_fixtures=_HARD_NEGATIVE_BY_LANG.get(lang, {}),
                rule_license="MIT",
                redacted_upstream=False,
                leakage=LeakageKeys(
                    repo_slug=f"elttam-rules/{rule_id}",
                    project_name=f"elttam_{rule_id}",
                    source_license="MIT",
                    content_sha256=sha256_text(y_txt + t_txt),
                ),
                metadata={"upstream_rule_path": ypath, "external_fixed_benchmark": True},
            )
            candidates.append((sample, y_txt, rule_id))

    def _verify_one(
        item: tuple[SemgrepRuleSample, str, str],
    ) -> tuple[SemgrepRuleSample, str] | None:
        sample, y_txt, rule_id = item
        res = verifier.verify(sample, SemgrepRulePred(rule_yaml=y_txt, rule_id=rule_id))
        return (sample, y_txt) if res.passed else None

    verified: list[tuple[SemgrepRuleSample, str]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for out_item in pool.map(_verify_one, candidates):
            if out_item is not None:
                verified.append(out_item)
    return verified


def expand_track_d1_train(
    raw_dir: Path,
    *,
    existing_train: list[SemgrepRuleSample],
    existing_refs: dict[str, str],
    frozen_ids_and_slugs: set[str],
) -> tuple[list[SemgrepRuleSample], dict[str, str]]:
    """Expand ONLY Track D1 train split to ~95-115 live-verified MIT/Apache-2.0 rules."""
    verifier = SemgrepRuleVerifier(timeout_s=30)
    samples: list[SemgrepRuleSample] = list(existing_train)
    refs: dict[str, str] = dict(existing_refs)
    seen_ids: set[str] = {s.sample_id for s in samples}
    seen_slugs: set[str] = set(frozen_ids_and_slugs) | {
        str(s.leakage.repo_slug) for s in samples if s.leakage.repo_slug
    }

    # 1. Verify & add expanded original Apache-2.0 multi-language rules.
    orig_items = _expanded_original_apache_train_rules()

    def _verify_orig(item: dict[str, Any]) -> tuple[SemgrepRuleSample, str]:
        lang = item["lang"]
        sample = SemgrepRuleSample(
            sample_id=f"tenon_rule_{item['id']}",
            split=SplitName.TRAIN,
            source_dataset="tenon/Apache-2.0-Semgrep-Rules",
            language=lang,
            cwe_id=item["cwe"],
            rule_spec=item["spec"],
            test_fixture_filename=f"{item['id']}.{item['ext']}",
            test_fixture_content=item["fixture"],
            hard_negative_fixtures=_HARD_NEGATIVE_BY_LANG.get(lang, {}),
            rule_license="Apache-2.0",
            redacted_upstream=False,
            leakage=LeakageKeys(
                repo_slug=f"tenon-rules/{item['id']}",
                project_name=item["id"],
                source_license="Apache-2.0",
                content_sha256=sha256_text(item["yaml"] + item["fixture"]),
            ),
            metadata={"external_fixed_benchmark": True},
        )
        res = verifier.verify(sample, SemgrepRulePred(rule_yaml=item["yaml"], rule_id=item["id"]))
        if not res.passed:
            raise RuntimeError(f"Expanded Apache rule failed verification for {item['id']}: {res}")
        return sample, item["yaml"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        for sample, ref_yaml in pool.map(_verify_orig, orig_items):
            if sample.sample_id not in seen_ids and str(sample.leakage.repo_slug) not in seen_slugs:
                samples.append(sample)
                refs[sample.sample_id] = ref_yaml
                seen_ids.add(sample.sample_id)
                seen_slugs.add(str(sample.leakage.repo_slug))

    # 2. Add remaining verified MIT 0xdea rules (strictly disjoint from frozen calib/heldout).
    all_0xdea, _ = _fetch_0xdea_mit_rules(raw_dir, verifier, max_rules=50)
    for sample, ref_yaml in all_0xdea:
        slug = str(sample.leakage.repo_slug or "")
        if slug in seen_slugs or sample.sample_id in seen_ids:
            continue
        # Re-tag extra unused 0xdea rules beyond the original 36 strictly into TRAIN.
        train_sample = sample.model_copy(
            update={
                "sample_id": f"0xdea_train_{sample.sample_id.split('_', 2)[-1]}",
                "split": SplitName.TRAIN,
            }
        )
        if train_sample.sample_id not in seen_ids:
            samples.append(train_sample)
            refs[train_sample.sample_id] = ref_yaml
            seen_ids.add(train_sample.sample_id)
            seen_slugs.add(slug)

    # 3. Fetch & live-verify MIT elttam/semgrep-rules strictly for TRAIN.
    for sample, ref_yaml in _fetch_elttam_mit_train_rules(raw_dir, verifier):
        slug = str(sample.leakage.repo_slug or "")
        if sample.sample_id not in seen_ids and slug not in seen_slugs:
            samples.append(sample)
            refs[sample.sample_id] = ref_yaml
            seen_ids.add(sample.sample_id)
            seen_slugs.add(slug)

    return samples, refs
