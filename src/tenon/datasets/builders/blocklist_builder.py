from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from tenon.core.io_utils import atomic_write_json
from tenon.core.time_utils import now_cst_iso
from tenon.datasets.audit_splits import (
    GENERIC_PROJECT_SLUGS,
    normalize_project_name,
    normalize_repo_slug,
    normalize_vuln_id,
)
from tenon.datasets.builders.http_utils import fetch_cached_text, make_http_client

VEX_BENCH_JSONL_URL = (
    "https://raw.githubusercontent.com/steven1518/vex-bench/main/benchmark/tasks/vex_bench.jsonl"
)
SASTBENCH_JSON_URL = (
    "https://raw.githubusercontent.com/RivalSecurity/sastbench/main/"
    "data/sastbench-v0.1-original.json"
)
CWE_BENCH_JAVA_CSV_URL = (
    "https://raw.githubusercontent.com/iris-sast/cwe-bench-java/master/data/project_info.csv"
)
PATCHEVAL_VERIFIED_URL = (
    "https://huggingface.co/datasets/ByteDance/PatchEval/raw/main/patcheval_verified.json"
)


def build_global_blocklist(
    raw_dir: Path,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Fetch canonical repo/CVE inventories from all external held-out benchmarks."""
    cache = raw_dir / "blocklist_sources"
    cache.mkdir(parents=True, exist_ok=True)

    repos_by_bench: dict[str, set[str]] = {}
    cves_by_bench: dict[str, set[str]] = {}

    with make_http_client(timeout=45.0) as client:
        # 1. steven1518/vex-bench (MIT, 75 tasks)
        vex_raw = fetch_cached_text(VEX_BENCH_JSONL_URL, cache / "vex_bench.jsonl", client=client)
        vex_rows = [json.loads(line) for line in vex_raw.splitlines() if line.strip()]
        repos_by_bench["vex_bench"] = {
            r for x in vex_rows if (r := normalize_repo_slug(x.get("repo_url")))
        }
        cves_by_bench["vex_bench"] = {
            v for x in vex_rows if (v := normalize_vuln_id(x.get("cve_id")))
        }

        # 2. RivalSecurity/sastbench (Apache-2.0, 2,737 findings)
        sb_raw = fetch_cached_text(
            SASTBENCH_JSON_URL, cache / "sastbench-v0.1-original.json", client=client
        )
        sb_rows = json.loads(sb_raw)
        repos_by_bench["sastbench_v01"] = {
            r for x in sb_rows if (r := normalize_repo_slug(x.get("repo_url")))
        }
        sb_cves: set[str] = set()
        for x in sb_rows:
            for c in (x.get("metadata") or {}).get("cve_ids") or []:
                nv = normalize_vuln_id(str(c))
                if nv:
                    sb_cves.add(nv)
        cves_by_bench["sastbench_v01"] = sb_cves

        # 3. iris-sast/cwe-bench-java (MIT, 120 Java CVEs)
        cb_raw = fetch_cached_text(
            CWE_BENCH_JAVA_CSV_URL, cache / "cwe_bench_java_project_info.csv", client=client
        )
        cb_rows = list(csv.DictReader(io.StringIO(cb_raw)))
        repos_by_bench["cwe_bench_java"] = {
            r
            for row in cb_rows
            if (
                r := normalize_repo_slug(
                    f"{row.get('github_username', '')}/{row.get('github_repository_name', '')}"
                )
            )
        }
        cves_by_bench["cwe_bench_java"] = {
            v for row in cb_rows if (v := normalize_vuln_id(row.get("cve_id")))
        }

        # 4. ByteDance/PatchEval (Apache-2.0, 230 CVEs; tracked to prevent future contamination)
        pe_raw = fetch_cached_text(
            PATCHEVAL_VERIFIED_URL, cache / "patcheval_verified.json", client=client
        )
        pe_rows = json.loads(pe_raw)
        repos_by_bench["patcheval_verified"] = {
            r for x in pe_rows if (r := normalize_repo_slug(x.get("repo")))
        }
        cves_by_bench["patcheval_verified"] = {
            v for x in pe_rows if (v := normalize_vuln_id(x.get("cve_id")))
        }

    all_repos = sorted(set().union(*repos_by_bench.values()))
    all_projects = sorted({p for r in all_repos if (p := normalize_project_name(r))})
    all_cves = sorted(set().union(*cves_by_bench.values()))
    generic_warnings = sorted(p for p in all_projects if p in GENERIC_PROJECT_SLUGS)

    payload: dict[str, Any] = {
        "generated_at_cst": now_cst_iso(),
        "per_benchmark_counts": {
            name: {"repos": len(repos_by_bench[name]), "cves": len(cves_by_bench[name])}
            for name in sorted(repos_by_bench)
        },
        "blocked_repo_slugs": all_repos,
        "blocked_project_names": all_projects,
        "blocked_cve_ids": all_cves,
        "generic_slug_warnings": generic_warnings,
    }
    if out_path is not None:
        atomic_write_json(out_path, payload)
    return payload
