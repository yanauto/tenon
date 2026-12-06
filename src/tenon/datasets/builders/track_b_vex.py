from __future__ import annotations

import json
import os
import re
import subprocess
import tarfile
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

from tenon.core.io_utils import atomic_write_json, sha256_text
from tenon.core.schemas import (
    CallChainNode,
    LeakageKeys,
    SplitName,
    VexCategory,
    VexReachabilitySample,
)
from tenon.datasets.audit_splits import (
    _HOST_PATH_RE,
    extract_date_prefix,
    normalize_project_name,
    normalize_repo_slug,
    normalize_vuln_id,
)
from tenon.datasets.builders.http_utils import fetch_cached_text, make_http_client

VEX_BENCH_JSONL_URL = (
    "https://raw.githubusercontent.com/steven1518/vex-bench/main/benchmark/tasks/vex_bench.jsonl"
)
GO_VULNDB_INDEX_URL = "https://vuln.go.dev/index/vulns.json"
OSV_API_VULN_URL = "https://api.osv.dev/v1/vulns/{vuln_id}"
GH_ADVISORY_API_URL = "https://api.github.com/advisories?cve_id={cve_id}"
NVD_API_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0?cveId={cve_id}"
CODELOAD_TARBALL_URL = "https://codeload.github.com/{repo_slug}/tar.gz/{commit_sha}"

_LANG_EXTS: dict[str, tuple[str, ...]] = {
    "go": (".go",),
    "java": (".java",),
    "python": (".py",),
}

_MANIFEST_BASENAMES: dict[str, frozenset[str]] = {
    "go": frozenset({"go.mod"}),
    "java": frozenset({"pom.xml", "build.gradle", "build.gradle.kts"}),
    "python": frozenset({"pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", "Pipfile"}),
}

_PREFERRED_ECOSYSTEMS: dict[str, frozenset[str]] = {
    "go": frozenset({"go"}),
    "java": frozenset({"maven"}),
    "python": frozenset({"pip", "pypi"}),
}

# Well-known PyPI package -> Python import root aliases when they differ.
_PYPI_TO_IMPORT: dict[str, tuple[str, ...]] = {
    "pillow": ("PIL",),
    "pyyaml": ("yaml",),
    "python-multipart": ("multipart", "python_multipart"),
    "beautifulsoup4": ("bs4",),
    "pycryptodome": ("Crypto",),
    "pycryptodomex": ("Cryptodome",),
    "pyopenssl": ("OpenSSL",),
    "scikit-learn": ("sklearn",),
    "protobuf": ("google.protobuf",),
    "brotlicffi": ("brotli", "brotlicffi"),
    "python-jose": ("jose",),
    "pyjwt": ("jwt",),
    "fonttools": ("fontTools",),
    "opensearch-py": ("opensearchpy",),
    "pyarrow": ("pyarrow",),
    "pymysql": ("pymysql",),
    "ecdsa": ("ecdsa",),
    "starlette": ("starlette",),
    "werkzeug": ("werkzeug",),
    "aiohttp": ("aiohttp",),
    "cryptography": ("cryptography",),
    "urllib3": ("urllib3",),
    "requests": ("requests",),
    "h11": ("h11",),
    "idna": ("idna",),
    "brotli": ("brotli",),
    "black": ("black",),
    "jinja2": ("jinja2",),
    "nltk": ("nltk",),
    "gradio": ("gradio",),
    "tornado": ("tornado",),
    "lxml": ("lxml",),
    "pypdf": ("pypdf", "PyPDF2"),
}

# Well-known Maven groupId/artifactId -> Java package prefixes when groupId != Java package.
_MAVEN_TO_JAVA_PREFIX: dict[str, tuple[str, ...]] = {
    "com.google.guava": ("com.google.common",),
    "org.apache.tomcat": ("org.apache.catalina", "org.apache.coyote", "org.apache.tomcat"),
    "org.apache.tomcat.embed": ("org.apache.catalina", "org.apache.coyote", "org.apache.tomcat"),
    "org.lz4": ("net.jpountz.lz4", "org.lz4"),
    "at.yawk.lz4": ("net.jpountz.lz4", "at.yawk.lz4"),
    "org.yaml": ("org.yaml.snakeyaml",),
    "com.fasterxml.jackson.core": ("com.fasterxml.jackson",),
    "org.apache.logging.log4j": ("org.apache.logging.log4j", "log4j2"),
    "ch.qos.logback": ("ch.qos.logback",),
    "io.netty": ("io.netty",),
    "org.postgresql": ("org.postgresql",),
    "org.hibernate": ("org.hibernate",),
    "org.hibernate.orm": ("org.hibernate",),
    "com.google.protobuf": ("com.google.protobuf",),
    "org.apache.commons": ("org.apache.commons",),
    "org.xerial.snappy": ("org.xerial.snappy",),
    "io.undertow": ("io.undertow",),
    "io.vertx": ("io.vertx",),
    "org.apache.zookeeper": ("org.apache.zookeeper",),
    "org.bouncycastle": ("org.bouncycastle",),
    "log4j": ("org.apache.log4j",),
}

_SKIP_DIR_SEGMENTS: frozenset[str] = frozenset(
    {
        ".git",
        ".github",
        "vendor",
        "third_party",
        "node_modules",
        "testdata",
        "docs",
        "docs_src",
        "doc",
        "site",
        "testmocks",
        "benchmarks",
        "benchmark",
        "__pycache__",
        "target",
        "build",
        "dist",
    }
)

_CODE_IDENT_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_./:-]{2,64})`")
_JAVA_QUAL_RE = re.compile(r"\b([a-z][a-z0-9_]*(?:\.[a-z0-9_]+){2,}\.[A-Z][A-Za-z0-9_]*)\b")
_CAMEL_IDENT_RE = re.compile(r"\b([A-Z][a-z]+[A-Z][A-Za-z0-9_]{2,40})\b")
_STOP_HINTS: frozenset[str] = frozenset(
    {
        "GitHub",
        "Apache",
        "JavaScript",
        "TypeScript",
        "Python",
        "Linux",
        "Windows",
        "MacOS",
        "OpenSSL",
        "DenialOfService",
    }
)

_MAX_TASK_CHARS = 28_000
_MAX_FILE_BYTES = 280_000


def _resolve_github_headers() -> dict[str, str]:
    """Build GitHub API headers strictly for api.github.com (never sent to third-party hosts)."""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        try:
            proc = subprocess.run(
                ["gh", "auth", "token"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                token = proc.stdout.strip()
        except Exception:
            token = None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _fetch_public_advisory(
    cve_id: str,
    adv_cache: Path,
    client: Any,
    gh_headers: dict[str, str],
) -> dict[str, Any]:
    """Resolve public advisory via GitHub Advisory API + OSV + vuln.go.dev + NVD (no PR links)."""
    cpath = adv_cache / f"{cve_id}.json"
    if cpath.exists():
        return json.loads(cpath.read_text(encoding="utf-8"))

    merged: dict[str, Any] = {
        "cve_id": cve_id,
        "ghsa_id": None,
        "summary": "",
        "details": "",
        "published": None,
        "aliases": [cve_id],
        "packages": [],
        "import_paths": [],
        "symbols": [],
        "sources": [],
    }
    alias_set: set[str] = {cve_id}
    pkg_entries: list[dict[str, str | None]] = []
    import_paths: list[str] = []
    symbols: list[str] = []

    def _add_alias(val: str | None) -> None:
        nv = normalize_vuln_id(val)
        if nv:
            alias_set.add(nv)

    def _add_pkg(eco: str | None, name: str | None, vrange: str | None) -> None:
        if not name:
            return
        entry = {
            "ecosystem": (eco or "").strip().lower(),
            "name": str(name).strip(),
            "range": vrange.strip() if isinstance(vrange, str) and vrange.strip() else None,
        }
        if entry not in pkg_entries:
            pkg_entries.append(entry)

    def _ingest_osv(od: dict[str, Any]) -> None:
        _add_alias(od.get("id"))
        for al in od.get("aliases") or []:
            _add_alias(str(al))
        if not merged["summary"] and od.get("summary"):
            merged["summary"] = str(od["summary"]).strip()
        if not merged["details"] and od.get("details"):
            merged["details"] = str(od["details"]).strip()
        if not merged["published"] and od.get("published"):
            merged["published"] = str(od["published"])
        for aff in od.get("affected") or []:
            pkg_obj = aff.get("package") or {}
            vrange: str | None = None
            for rng in aff.get("ranges") or []:
                events = rng.get("events") or []
                if events:
                    parts = [f"{k}:{v}" for ev in events for k, v in ev.items()]
                    vrange = ", ".join(parts[:4])
                    break
            _add_pkg(pkg_obj.get("ecosystem"), pkg_obj.get("name"), vrange)
            eco = aff.get("ecosystem_specific") or {}
            for imp in eco.get("imports") or []:
                ipath = imp.get("path")
                if isinstance(ipath, str) and ipath.strip() and ipath not in import_paths:
                    import_paths.append(ipath.strip())
                for sym in imp.get("symbols") or []:
                    s = str(sym).strip()
                    if s and s not in symbols:
                        symbols.append(s)

    # 1. GitHub Advisory Database API (authoritative CVE -> GHSA + ecosystem packages).
    ghsa_id: str | None = None
    try:
        resp = client.get(GH_ADVISORY_API_URL.format(cve_id=cve_id), headers=gh_headers)
        if resp.status_code == 200:
            advs = resp.json()
            if isinstance(advs, list) and advs:
                merged["sources"].append("github_advisory")
                # Prefer reviewed advisories with vulnerability package metadata.
                advs_sorted = sorted(
                    advs,
                    key=lambda a: (
                        bool(a.get("vulnerabilities")),
                        a.get("type") == "reviewed",
                    ),
                    reverse=True,
                )
                primary = advs_sorted[0]
                ghsa_id = primary.get("ghsa_id")
                merged["ghsa_id"] = ghsa_id
                _add_alias(ghsa_id)
                merged["summary"] = str(primary.get("summary") or "").strip()
                merged["details"] = str(primary.get("description") or "").strip()
                merged["published"] = primary.get("published_at")
                for ident in primary.get("identifiers") or []:
                    _add_alias(ident.get("value"))
                for adv_item in advs_sorted[:3]:
                    _add_alias(adv_item.get("ghsa_id"))
                    for vuln_entry in adv_item.get("vulnerabilities") or []:
                        pobj = vuln_entry.get("package") or {}
                        _add_pkg(
                            pobj.get("ecosystem"),
                            pobj.get("name"),
                            vuln_entry.get("vulnerable_version_range"),
                        )
    except Exception:
        pass

    # 2. OSV.dev lookup by GHSA (or direct CVE) to pull GO-*/PYSEC-* aliases and symbol lists.
    osv_targets = [t for t in (ghsa_id, cve_id) if t]
    for target_id in osv_targets:
        try:
            resp = client.get(OSV_API_VULN_URL.format(vuln_id=target_id))
            if resp.status_code == 200:
                merged["sources"].append(f"osv:{target_id}")
                _ingest_osv(resp.json())
                break
        except Exception:
            continue

    # 3. Enrich Go/Python structured import paths & symbols from vuln.go.dev and OSV PYSEC entries.
    for al in sorted(alias_set):
        if al.startswith("GO-"):
            try:
                gr = client.get(f"https://vuln.go.dev/ID/{al}.json")
                if gr.status_code == 200:
                    merged["sources"].append(f"govulndb:{al}")
                    _ingest_osv(gr.json())
            except Exception:
                pass
        elif al.startswith("PYSEC-"):
            try:
                pr = client.get(OSV_API_VULN_URL.format(vuln_id=al))
                if pr.status_code == 200:
                    merged["sources"].append(f"osv:{al}")
                    _ingest_osv(pr.json())
            except Exception:
                pass

    # 4. NVD API v2 fallback when GHSA + OSV lacked description/package details.
    if not merged["summary"] and not merged["details"]:
        try:
            nr = client.get(NVD_API_URL.format(cve_id=cve_id))
            if nr.status_code == 200:
                vulns = (nr.json() or {}).get("vulnerabilities") or []
                if vulns:
                    cve_obj = vulns[0].get("cve") or {}
                    merged["sources"].append("nvd_v2")
                    merged["published"] = merged["published"] or cve_obj.get("published")
                    for desc in cve_obj.get("descriptions") or []:
                        if desc.get("lang") == "en" and desc.get("value"):
                            merged["details"] = str(desc["value"]).strip()
                            break
        except Exception:
            pass

    merged["aliases"] = sorted(alias_set)
    merged["packages"] = pkg_entries
    merged["import_paths"] = import_paths
    merged["symbols"] = symbols[:16]
    atomic_write_json(cpath, merged)
    return merged


def _extract_advisory_fields(
    adv: dict[str, Any], cve_id: str, language: str
) -> tuple[str, str, str | None, list[str], list[str], list[str]]:
    """Extract language-matched advisory metadata, package, range, symbols, imports, and aliases."""
    summary = str(adv.get("summary") or "").strip()
    details = str(adv.get("details") or "").strip()
    advisory_text = (
        "\n\n".join(p for p in (summary, details[:1800]) if p)
        or f"Public vulnerability advisory {cve_id}."
    )

    preferred_ecos = _PREFERRED_ECOSYSTEMS.get(language, frozenset())
    pkgs: list[dict[str, Any]] = list(adv.get("packages") or [])
    import_paths: list[str] = list(adv.get("import_paths") or [])
    symbols: list[str] = list(adv.get("symbols") or [])
    aliases: list[str] = [v for a in (adv.get("aliases") or []) if (v := normalize_vuln_id(str(a)))]
    if cve_id not in aliases:
        aliases.append(cve_id)

    chosen: dict[str, Any] | None = None
    for p in pkgs:
        if str(p.get("ecosystem") or "").lower() in preferred_ecos:
            chosen = p
            break
    if chosen is None and pkgs:
        chosen = pkgs[0]

    pkg_name = str(chosen["name"]) if chosen and chosen.get("name") else ""
    ver_range = str(chosen["range"]) if chosen and chosen.get("range") else None

    if pkg_name == "stdlib" and import_paths:
        pkg_name = f"stdlib ({import_paths[0]})"

    if not pkg_name:
        if import_paths:
            pkg_name = import_paths[0]
        else:
            # Text fallback for advisories lacking a structured package field (e.g. runc).
            low = advisory_text.lower()
            if "runc" in low:
                pkg_name = "github.com/opencontainers/runc"
            elif "net/http" in low:
                pkg_name = "stdlib (net/http)"
                import_paths.append("net/http")
            else:
                pkg_name = cve_id

    return advisory_text, pkg_name, ver_range, symbols[:12], import_paths, sorted(set(aliases))


def _derive_search_needles(
    language: str,
    pkg_name: str,
    import_paths: list[str],
    symbols: list[str],
    advisory_text: str,
) -> dict[str, list[str]]:
    """Derive deterministic import, manifest, symbol, and advisory-hint needles for repo scan."""
    imp_needles: list[str] = []
    man_needles: list[str] = []
    sym_needles: list[str] = []
    hint_needles: list[str] = []

    def _add(dst: list[str], val: str, min_len: int = 3) -> None:
        v = val.strip()
        if len(v) >= min_len and v not in dst:
            dst.append(v)

    clean_pkg = pkg_name.strip()
    if clean_pkg.startswith("stdlib (") and clean_pkg.endswith(")"):
        inner = clean_pkg[len("stdlib (") : -1].strip()
        _add(imp_needles, inner, min_len=2)
        _add(man_needles, inner, min_len=2)
    else:
        _add(man_needles, clean_pkg)

    for ip in import_paths:
        _add(imp_needles, ip, min_len=2)
        if "/" in ip:
            _add(hint_needles, ip.rsplit("/", 1)[-1], min_len=3)

    if language == "go":
        if "/" in clean_pkg and not clean_pkg.startswith("stdlib"):
            _add(imp_needles, clean_pkg)
            base_mod = re.sub(r"/v\d+$", "", clean_pkg)
            _add(imp_needles, base_mod)
            _add(man_needles, base_mod)
            short = base_mod.rsplit("/", 1)[-1]
            _add(hint_needles, short, min_len=3)
    elif language == "java":
        if ":" in clean_pkg:
            gid, aid = clean_pkg.split(":", 1)
            _add(man_needles, aid)
            _add(man_needles, gid)
            for mapped in _MAVEN_TO_JAVA_PREFIX.get(gid, ()):
                _add(imp_needles, mapped)
            if not imp_needles:
                _add(imp_needles, gid)
            for part in re.split(r"[-._]", aid):
                if len(part) >= 4 and part.lower() not in {
                    "core",
                    "java",
                    "common",
                    "embed",
                    "api",
                }:
                    _add(hint_needles, part)
        else:
            _add(imp_needles, clean_pkg)
        for m in _JAVA_QUAL_RE.findall(advisory_text):
            pkg_prefix = m.rsplit(".", 1)[0]
            cls_name = m.rsplit(".", 1)[-1]
            _add(imp_needles, pkg_prefix)
            _add(hint_needles, cls_name)
    elif language == "python":
        low_pkg = clean_pkg.lower()
        norm_mod = low_pkg.replace("-", "_")
        for mapped in _PYPI_TO_IMPORT.get(low_pkg, (norm_mod,)):
            _add(imp_needles, mapped, min_len=2)
        _add(imp_needles, norm_mod, min_len=2)
        _add(man_needles, low_pkg, min_len=2)
        _add(man_needles, norm_mod, min_len=2)

    for s in symbols:
        short = s.split(".")[-1].strip()
        if len(short) >= 3:
            _add(sym_needles, short)

    for tok in _CODE_IDENT_RE.findall(advisory_text):
        short = tok.split(".")[-1].split("/")[-1].strip("()")
        if len(short) >= 4 and short not in _STOP_HINTS and not short.startswith("CVE-"):
            _add(hint_needles, short)
    for tok in _CAMEL_IDENT_RE.findall(advisory_text):
        if tok not in _STOP_HINTS:
            _add(hint_needles, tok)

    return {
        "imports": imp_needles[:10],
        "manifests": man_needles[:8],
        "symbols": sym_needles[:12],
        "hints": hint_needles[:12],
    }


def _is_test_or_ignored_path(relpath: str, language: str) -> bool:
    parts = [p.lower() for p in Path(relpath).parts]
    if any(seg in _SKIP_DIR_SEGMENTS for seg in parts[:-1]):
        return True
    if any(
        seg in {"test", "tests", "testing", "it", "e2e", "examples", "example"}
        for seg in parts[:-1]
    ):
        return True
    name = parts[-1]
    if language == "go" and (name.endswith("_test.go") or name.endswith(".pb.go")):
        return True
    if language == "python" and (
        name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
    ):
        return True
    if language == "java" and (
        name.endswith(("test.java", "tests.java", "it.java", "testbase.java", "benchmark.java"))
        or name.startswith("test")
    ):
        return True
    return False


def _slice_source_preserving_callsites(
    text: str,
    needles: list[str],
    *,
    symbol_needles: list[str] | None = None,
    max_chars: int,
    max_lines_contiguous: int = 260,
) -> str:
    """Keep lines 1..N when match is early; otherwise keep header plus match context window."""
    lines = text.splitlines()
    if len(text) <= max_chars and len(lines) <= max_lines_contiguous:
        return text

    # Prefer actual symbol call sites over top-of-file import statements when choosing slice window.
    sym_low = [s.lower() for s in (symbol_needles or []) if len(s) >= 3]
    sym_lines: list[int] = []
    if sym_low:
        for idx, ln in enumerate(lines):
            if any(re.search(rf"\b{re.escape(s)}\b", ln, re.IGNORECASE) for s in sym_low):
                sym_lines.append(idx)

    low_needles = [n.lower() for n in needles if len(n) >= 3]
    match_lines: list[int] = []
    for idx, ln in enumerate(lines):
        lln = ln.lower()
        if any(nd in lln for nd in low_needles):
            match_lines.append(idx)

    focus_lines = sym_lines or match_lines

    # Prefer contiguous 1..N slice so original 1-based line numbers stay intact whenever possible.
    if not focus_lines or focus_lines[0] < max_lines_contiguous - 30:
        out_lines: list[str] = []
        used = 0
        for ln in lines[:max_lines_contiguous]:
            if used + len(ln) + 1 > max_chars:
                break
            out_lines.append(ln)
            used += len(ln) + 1
        return "\n".join(out_lines)

    # Deep match in a large file: keep imports header + focused window around earliest hits.
    chosen_indices: set[int] = set(range(min(45, len(lines))))
    for m_idx in focus_lines[:3]:
        for j in range(max(0, m_idx - 25), min(len(lines), m_idx + 35)):
            chosen_indices.add(j)

    ordered = sorted(chosen_indices)
    out: list[str] = []
    used = 0
    prev = -1
    for i in ordered:
        if prev >= 0 and i > prev + 1:
            sep = f"// ... (omitted lines {prev + 2}..{i}) ..."
            out.append(sep)
            used += len(sep) + 1
        ln = lines[i]
        if used + len(ln) + 1 > max_chars:
            break
        out.append(ln)
        used += len(ln) + 1
        prev = i
    return "\n".join(out)


def _slice_manifest(text: str, manifest_needles: list[str], *, max_chars: int = 4200) -> str:
    """Keep manifest header plus all lines around vulnerable package entries."""
    lines = text.splitlines()
    if len(text) <= max_chars:
        return text
    low_needles = [n.lower() for n in manifest_needles if len(n) >= 2]
    chosen: set[int] = set(range(min(45, len(lines))))
    for idx, ln in enumerate(lines):
        lln = ln.lower()
        if any(nd in lln for nd in low_needles):
            for j in range(max(0, idx - 8), min(len(lines), idx + 12)):
                chosen.add(j)
    ordered = sorted(chosen)
    out: list[str] = []
    used = 0
    prev = -1
    for i in ordered:
        if prev >= 0 and i > prev + 1:
            sep = "# ... (omitted manifest lines) ..."
            out.append(sep)
            used += len(sep) + 1
        ln = lines[i]
        if used + len(ln) + 1 > max_chars:
            break
        out.append(ln)
        used += len(ln) + 1
        prev = i
    return "\n".join(out)


def _score_source_file(
    relpath: str,
    text: str,
    language: str,
    needles: dict[str, list[str]],
) -> float:
    """Deterministically rank real repo source files by import/symbol/advisory relevance."""
    score = 0.0
    low = text.lower()
    path_low = relpath.lower()

    # Extract import block / top lines to detect explicit library imports cleanly.
    head_lines = text.splitlines()[:120]
    import_text = "\n".join(
        ln
        for ln in head_lines
        if (
            language == "go"
            or ln.lstrip().startswith(("import ", "from "))
            or "require" in ln.lower()
        )
    )
    import_low = import_text.lower()

    for imp in needles["imports"]:
        il = imp.lower()
        if language == "go":
            if f'"{il}"' in import_low or f'"{il}/' in import_low:
                score += 26.0
            elif f'"{il}' in low:
                score += 18.0
        elif language == "java":
            if f"import {il}" in import_low or f"import static {il}" in import_low:
                score += 26.0
            elif il in low:
                score += 12.0
        elif language == "python":
            if re.search(
                rf"(?m)^\s*(?:from\s+{re.escape(il)}\b|import\s+{re.escape(il)}\b)",
                import_text,
                re.IGNORECASE,
            ):
                score += 26.0
            elif il in low:
                score += 10.0

    for sym in needles["symbols"]:
        if re.search(rf"\b{re.escape(sym)}\b", text):
            score += 18.0

    hint_hits = 0
    for h in needles["hints"]:
        if re.search(rf"\b{re.escape(h)}\b", text):
            hint_hits += 1
    score += min(hint_hits, 4) * 6.0

    for mn in needles["manifests"]:
        ml = mn.lower()
        if len(ml) >= 4 and ml in low:
            score += 4.0

    if score > 0.0:
        # Mildly prefer concise core/handler/server/client files over giant generated blobs.
        if any(
            k in path_low
            for k in (
                "server",
                "handler",
                "client",
                "router",
                "http",
                "auth",
                "parse",
                "config",
                "main",
                "core",
                "app",
            )
        ):
            score += 2.0
        if len(text) > 80_000:
            score -= 4.0
    return score


def _fallback_entrypoint_score(relpath: str, text: str, language: str) -> float:
    """Rank clean repo entrypoint/core source files when a CVE package is absent or unused."""
    depth = len(Path(relpath).parts)
    name = Path(relpath).name.lower()
    score = max(0.0, 10.0 - depth * 1.5)
    if name in ("main.go", "app.py", "server.py", "cli.py", "__init__.py", "application.java"):
        score += 8.0
    if any(k in relpath.lower() for k in ("cmd/", "pkg/", "src/main/", "server", "app", "core")):
        score += 3.0
    nlines = len(text.splitlines())
    if 15 <= nlines <= 250:
        score += 4.0
    elif nlines < 5:
        score -= 5.0
    return score


def _hydrate_commit_group(
    repo_slug: str,
    commit_sha: str,
    task_specs: list[dict[str, Any]],
    hydrated_dir: Path,
) -> dict[str, dict[str, str]]:
    """Stream exact commit_sha tarball once (zero .git, zero PR access) & extract bounded files."""
    results: dict[str, dict[str, str]] = {}
    pending_specs: list[dict[str, Any]] = []
    for spec in task_specs:
        cpath = hydrated_dir / f"{spec['task_id']}.json"
        if cpath.exists():
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(cached.get("files"), dict) and cached["files"]:
                results[spec["task_id"]] = cached["files"]
                continue
        pending_specs.append(spec)

    if not pending_specs:
        return results

    # Per-task collectors populated in a single streaming pass over the commit tarball.
    root_manifests: dict[str, list[tuple[str, str]]] = defaultdict(list)
    sub_manifests: dict[str, list[tuple[float, str, str]]] = defaultdict(list)
    scored_sources: dict[str, list[tuple[float, str, str]]] = defaultdict(list)
    fallback_sources: dict[str, list[tuple[float, str, str]]] = defaultdict(list)
    scored_configs: dict[str, list[tuple[float, str, str]]] = defaultdict(list)

    url = CODELOAD_TARBALL_URL.format(repo_slug=repo_slug, commit_sha=commit_sha)
    with make_http_client(timeout=120.0) as client:
        with tempfile.SpooledTemporaryFile(max_size=24 * 1024 * 1024) as tmp:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes(65536):
                    tmp.write(chunk)
            tmp.seek(0)

            with tarfile.open(fileobj=tmp, mode="r:gz") as tf:
                for member in tf:
                    if not member.isfile() or member.size == 0 or member.size > _MAX_FILE_BYTES:
                        continue
                    parts = member.name.split("/", 1)
                    if len(parts) != 2 or not parts[1]:
                        continue
                    rel = parts[1]
                    if rel.startswith(".git") or "/.git/" in rel:
                        continue
                    base_name = Path(rel).name
                    ext = Path(rel).suffix.lower()

                    # Check whether any task in this commit cares about this file type.
                    wants_file = False
                    for sp in pending_specs:
                        lang = sp["language"]
                        if base_name in _MANIFEST_BASENAMES.get(lang, frozenset()):
                            wants_file = True
                            break
                        if ext in _LANG_EXTS.get(lang, ()) and not _is_test_or_ignored_path(
                            rel, lang
                        ):
                            wants_file = True
                            break
                        if (
                            member.size <= 40_000
                            and ext in (".properties", ".yml", ".yaml")
                            and not _is_test_or_ignored_path(rel, lang)
                            and any(
                                k in rel.lower()
                                for k in ("config", "resources", "settings", "default")
                            )
                        ):
                            wants_file = True
                            break
                    if not wants_file:
                        continue

                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw_bytes = fobj.read()
                    if b"\x00" in raw_bytes[:1024]:
                        continue
                    text = raw_bytes.decode("utf-8", errors="ignore")
                    if not text.strip():
                        continue
                    # Skip upstream files containing host-path strings so L5 stays spotless.
                    if _HOST_PATH_RE.search(rel) or _HOST_PATH_RE.search(text):
                        continue

                    for sp in pending_specs:
                        tid = sp["task_id"]
                        lang = sp["language"]
                        needles = sp["needles"]

                        if base_name in _MANIFEST_BASENAMES.get(lang, frozenset()):
                            if "/" not in rel:
                                root_manifests[tid].append((rel, text))
                            else:
                                low = text.lower()
                                mhits = sum(
                                    1
                                    for mn in needles["manifests"]
                                    if len(mn) >= 3 and mn.lower() in low
                                )
                                if mhits > 0:
                                    sub_manifests[tid].append((float(mhits), rel, text))
                            continue

                        if ext in _LANG_EXTS.get(lang, ()) and not _is_test_or_ignored_path(
                            rel, lang
                        ):
                            sc = _score_source_file(rel, text, lang, needles)
                            if sc > 0.0:
                                scored_sources[tid].append((sc, rel, text))
                                if len(scored_sources[tid]) > 40:
                                    scored_sources[tid].sort(key=lambda x: (-x[0], x[1]))
                                    scored_sources[tid] = scored_sources[tid][:20]
                            else:
                                fb = _fallback_entrypoint_score(rel, text, lang)
                                fallback_sources[tid].append((fb, rel, text))
                                if len(fallback_sources[tid]) > 24:
                                    fallback_sources[tid].sort(key=lambda x: (-x[0], x[1]))
                                    fallback_sources[tid] = fallback_sources[tid][:8]
                            continue

                        if ext in (".properties", ".yml", ".yaml") and member.size <= 40_000:
                            low = text.lower()
                            chits = sum(
                                1
                                for tok in (*needles["manifests"], *needles["hints"][:6])
                                if len(tok) >= 4 and tok.lower() in low
                            )
                            if chits > 0:
                                scored_configs[tid].append((float(chits), rel, text))

    # Assemble bounded file bundles per task and persist to local hydration cache.
    for sp in pending_specs:
        tid = sp["task_id"]
        needles = sp["needles"]
        all_call_needles = needles["symbols"] + needles["imports"] + needles["hints"]

        files: dict[str, str] = {}
        budget = _MAX_TASK_CHARS

        # 1. Root manifest (if present).
        for rel, txt in sorted(root_manifests[tid])[:1]:
            sliced = _slice_manifest(txt, needles["manifests"], max_chars=min(4200, budget))
            if sliced.strip():
                files[rel] = sliced
                budget -= len(sliced)

        # 2. Best matching submodule manifest (important for multi-module Maven/Go/Python repos).
        sub_cands = sorted(sub_manifests[tid], key=lambda x: (-x[0], len(x[1]), x[1]))
        for _, rel, txt in sub_cands[:1]:
            if rel not in files and budget > 3000:
                sliced = _slice_manifest(txt, needles["manifests"], max_chars=min(3200, budget))
                if sliced.strip():
                    files[rel] = sliced
                    budget -= len(sliced)

        # 3. Top real source files (guaranteed >= 1 real .go/.java/.py source file!).
        src_cands = sorted(scored_sources[tid], key=lambda x: (-x[0], x[1]))
        if not src_cands:
            src_cands = sorted(fallback_sources[tid], key=lambda x: (-x[0], x[1]))

        max_src_files = 6
        for idx, (_, rel, txt) in enumerate(src_cands[:max_src_files]):
            if budget < 1200:
                break
            per_file_cap = 6500 if idx == 0 else 3800
            sliced = _slice_source_preserving_callsites(
                txt,
                all_call_needles,
                symbol_needles=needles["symbols"],
                max_chars=min(per_file_cap, budget),
            )
            if sliced.strip():
                files[rel] = sliced
                budget -= len(sliced)

        # 4. Optional matching config file if budget permits.
        cfg_cands = sorted(scored_configs[tid], key=lambda x: (-x[0], x[1]))
        for _, rel, txt in cfg_cands[:1]:
            if rel not in files and budget > 1500:
                sliced = _slice_manifest(
                    txt, needles["manifests"] + needles["hints"][:6], max_chars=min(2400, budget)
                )
                if sliced.strip():
                    files[rel] = sliced
                    budget -= len(sliced)

        cache_payload = {
            "task_id": tid,
            "repo_slug": repo_slug,
            "commit_sha": commit_sha,
            "matched_source_count": len(scored_sources[tid]),
            "files": files,
        }
        atomic_write_json(hydrated_dir / f"{tid}.json", cache_payload)
        results[tid] = files

    return results


def _fetch_vex_bench_heldout(raw_dir: Path) -> tuple[list[VexReachabilitySample], list[list[str]]]:
    """Hydrate all 75 real steven1518/vex-bench tasks offline & Docker-free with source code."""
    vex_dir = raw_dir / "vex_bench"
    adv_cache = vex_dir / "advisories_v2"
    hydrated_dir = vex_dir / "hydrated"
    adv_cache.mkdir(parents=True, exist_ok=True)
    hydrated_dir.mkdir(parents=True, exist_ok=True)

    gh_headers = _resolve_github_headers()
    alias_groups: list[list[str]] = []

    with make_http_client(timeout=25.0) as client:
        raw = fetch_cached_text(VEX_BENCH_JSONL_URL, vex_dir / "vex_bench.jsonl", client=client)
        tasks = [json.loads(line) for line in raw.splitlines() if line.strip()]

        # Step 1: Resolve real public advisory metadata for all unique CVEs.
        unique_cves = sorted({str(t["cve_id"]).upper() for t in tasks})
        advisories: dict[str, dict[str, Any]] = {}
        for cve_id in unique_cves:
            advisories[cve_id] = _fetch_public_advisory(cve_id, adv_cache, client, gh_headers)

    # Step 2: Prepare per-commit hydration groups and derive language-aware search needles.
    by_commit: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    parsed_meta: dict[str, tuple[str, str, str | None, list[str], list[str], list[str]]] = {}

    for task in tasks:
        tid = str(task["task_id"])
        cve_id = str(task["cve_id"]).upper()
        repo_slug = normalize_repo_slug(str(task["repo_url"])) or ""
        commit_sha = str(task["commit_sha"])
        lang = str((task.get("metadata") or {}).get("language") or "unknown").lower()

        adv = advisories[cve_id]
        adv_text, pkg, ver_range, symbols, import_paths, aliases = _extract_advisory_fields(
            adv, cve_id, lang
        )
        parsed_meta[tid] = (adv_text, pkg, ver_range, symbols, import_paths, aliases)
        if len(aliases) >= 2:
            alias_groups.append(aliases)

        needles = _derive_search_needles(lang, pkg, import_paths, symbols, adv_text)
        by_commit[(repo_slug, commit_sha)].append(
            {
                "task_id": tid,
                "language": lang,
                "needles": needles,
            }
        )

    # Step 3: Hydrate real source + manifest + config files at exact commit_sha (parallel, cached).
    hydrated_files: dict[str, dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            pool.submit(_hydrate_commit_group, rslug, sha, specs, hydrated_dir): (rslug, sha)
            for (rslug, sha), specs in by_commit.items()
            if rslug and sha
        }
        for fut in as_completed(futures):
            rslug, sha = futures[fut]
            group_res = fut.result()
            hydrated_files.update(group_res)

    # Step 4: Construct VexReachabilitySample list in deterministic original task order.
    samples: list[VexReachabilitySample] = []
    for task in tasks:
        tid = str(task["task_id"])
        cve_id = str(task["cve_id"]).upper()
        repo_url = str(task["repo_url"])
        repo_slug = normalize_repo_slug(repo_url)
        commit_sha = str(task["commit_sha"])
        lang = str((task.get("metadata") or {}).get("language") or "unknown").lower()
        cat = VexCategory(str(task["ground_truth_category"]).lower())

        adv = advisories[cve_id]
        adv_text, pkg, ver_range, symbols, _import_paths, aliases = parsed_meta[tid]
        files = hydrated_files.get(tid, {})

        samples.append(
            VexReachabilitySample(
                sample_id=tid,
                split=SplitName.HELDOUT_TEST,
                source_dataset="steven1518/vex-bench",
                language=lang,
                cve_id=cve_id,
                advisory_text=adv_text,
                vulnerable_package=pkg,
                vulnerable_version_range=ver_range,
                vulnerable_symbols=symbols,
                repo_url=repo_url,
                commit_sha=commit_sha,
                files=files,
                gold_category=cat,
                leakage=LeakageKeys(
                    repo_slug=repo_slug,
                    project_name=normalize_project_name(repo_slug),
                    cve_ids=[cve_id],
                    advisory_ids=aliases,
                    published_date=extract_date_prefix(adv.get("published")),
                    source_license="MIT",
                    content_sha256=sha256_text(
                        f"{repo_slug}:{commit_sha}:{cve_id}:" + "|".join(sorted(files))
                    ),
                ),
                metadata={
                    "external_fixed_benchmark": True,
                    "ground_truth_binary": task.get("ground_truth"),
                    "ghsa_id": adv.get("ghsa_id"),
                },
            )
        )

    return samples, alias_groups


def _extract_osv_fields(
    adv: dict[str, Any], cve_id: str
) -> tuple[str, str, str | None, list[str], list[str]]:
    summary = str(adv.get("summary") or "").strip()
    details = str(adv.get("details") or "").strip()
    advisory_text = (
        "\n\n".join(p for p in (summary, details[:1800]) if p) or f"Advisory for {cve_id}."
    )
    pkg = "unknown"
    ver_range: str | None = None
    symbols: list[str] = []
    aliases = [v for a in (adv.get("aliases") or []) if (v := normalize_vuln_id(str(a)))]
    if adv.get("id"):
        aid = normalize_vuln_id(str(adv["id"]))
        if aid and aid not in aliases:
            aliases.append(aid)

    for aff in adv.get("affected") or []:
        p = (aff.get("package") or {}).get("name")
        if p and pkg == "unknown":
            pkg = str(p)
        for rng in aff.get("ranges") or []:
            events = rng.get("events") or []
            if events and ver_range is None:
                parts = []
                for ev in events:
                    for k, v in ev.items():
                        parts.append(f"{k}:{v}")
                ver_range = ", ".join(parts[:4])
        eco = aff.get("ecosystem_specific") or {}
        for imp in eco.get("imports") or []:
            for s in imp.get("symbols") or []:
                if s not in symbols:
                    symbols.append(str(s))
    return advisory_text, pkg, ver_range, symbols[:12], aliases


def _safe_ident(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw)
    return cleaned.strip("_") or "Func"


def _extract_fixed_version(vuln: dict[str, Any]) -> str | None:
    for aff in vuln.get("affected") or []:
        for rng in aff.get("ranges") or []:
            for ev in rng.get("events") or []:
                if isinstance(ev, dict) and ev.get("fixed"):
                    return str(ev["fixed"]).strip()
    return None


def _build_disjoint_go_vex_case(
    *,
    vuln: dict[str, Any],
    idx: int,
    split: SplitName,
    category: VexCategory,
) -> VexReachabilitySample:
    """Build multi-file Go VEX training/calib case from real golang/vulndb OSV entry."""
    go_id = str(vuln["id"])
    aliases = [v for a in (vuln.get("aliases") or []) if (v := normalize_vuln_id(str(a)))]
    cve_id = next((a for a in aliases if a.startswith("CVE-")), go_id)
    adv_text, pkg, ver_range, symbols, all_aliases = _extract_osv_fields(vuln, cve_id)
    target_sym = symbols[0] if symbols else "ParseInput"
    fn_short = target_sym.split(".")[-1]
    service_slug = f"tenon_go_{split.value}_{idx:03d}"
    pub = extract_date_prefix(vuln.get("published")) or (
        "2024-06-15" if split == SplitName.TRAIN else "2025-03-15"
    )
    mod_path = pkg if "/" in pkg else f"example.com/upstream/{_safe_ident(pkg)}"
    dep_alias = _safe_ident(mod_path.split("/")[-1]).lower()

    go_mod = f"module github.com/tenon-vex/{service_slug}\n\ngo 1.22\n" + (
        "" if category == VexCategory.CODE_NOT_PRESENT else f"\nrequire {mod_path} v0.9.0\n"
    )

    call_chain: list[CallChainNode] = []
    if category == VexCategory.VULNERABLE:
        main_go = (
            f"package main\n\n"
            f'import (\n\t"net/http"\n\t{dep_alias} "{mod_path}"\n)\n\n'
            f"func Handle_{service_slug}(w http.ResponseWriter, r *http.Request) {{\n"
            f"\t_ = {dep_alias}.{fn_short}(r.URL.RawQuery)\n"
            f"}}\n"
        )
        files = {"go.mod": go_mod, f"cmd/{service_slug}/main.go": main_go}
        call_chain = [
            CallChainNode(
                file=f"cmd/{service_slug}/main.go",
                line=8,
                symbol=f"Handle_{service_slug}",
            ),
            CallChainNode(
                file=f"cmd/{service_slug}/main.go",
                line=9,
                symbol=fn_short,
            ),
        ]
    elif category == VexCategory.CODE_NOT_REACHABLE:
        main_go = (
            f"package main\n\n"
            f'import (\n\t"fmt"\n\t{dep_alias} "{mod_path}"\n)\n\n'
            f"func HealthCheck_{service_slug}() string {{\n"
            f"\t// Only calls safe metadata version helper; never invokes {fn_short}.\n"
            f'\treturn fmt.Sprintf("ok:%T", {dep_alias}.Version)\n'
            f"}}\n"
        )
        files = {"go.mod": go_mod, f"cmd/{service_slug}/main.go": main_go}
    elif category == VexCategory.CODE_NOT_PRESENT:
        main_go = (
            f"package main\n\n"
            f'import "net/http"\n\n'
            f"func Ping_{service_slug}(w http.ResponseWriter, r *http.Request) {{\n"
            f'\tw.Write([]byte("pong"))\n'
            f"}}\n"
        )
        files = {"go.mod": go_mod, f"cmd/{service_slug}/main.go": main_go}
    elif category == VexCategory.REQUIRES_CONFIGURATION:
        cfg_go = (
            f"package config\n\n"
            f"type Options_{service_slug} struct {{\n"
            f"\tEnableLegacyPath bool // default false in production\n"
            f"}}\n\n"
            f"func DefaultOptions_{service_slug}() Options_{service_slug} {{\n"
            f"\treturn Options_{service_slug}{{EnableLegacyPath: false}}\n"
            f"}}\n"
        )
        main_go = (
            f"package main\n\n"
            f'import (\n\t"github.com/tenon-vex/{service_slug}/config"\n'
            f'\t{dep_alias} "{mod_path}"\n)\n\n'
            f"func Process_{service_slug}(raw string) error {{\n"
            f"\topts := config.DefaultOptions_{service_slug}()\n"
            f"\tif opts.EnableLegacyPath {{\n"
            f"\t\t_ = {dep_alias}.{fn_short}(raw)\n"
            f"\t}}\n"
            f"\treturn nil\n"
            f"}}\n"
        )
        files = {
            "go.mod": go_mod,
            f"config/{service_slug}_cfg.go": cfg_go,
            f"cmd/{service_slug}/main.go": main_go,
        }
    elif category == VexCategory.MITIGATING_CONTROL_PROTECTED:
        main_go = (
            f"package main\n\n"
            f'import (\n\t"errors"\n\t"regexp"\n\t{dep_alias} "{mod_path}"\n)\n\n'
            f"var safeInput_{service_slug} = regexp.MustCompile(`^[a-zA-Z0-9._-]{{1,64}}$`)\n\n"
            f"func HandleValidated_{service_slug}(raw string) error {{\n"
            f"\t// Inline mitigating control: strict allowlist + length bound before {fn_short}.\n"
            f"\tif !safeInput_{service_slug}.MatchString(raw) {{\n"
            f'\t\treturn errors.New("rejected untrusted input")\n'
            f"\t}}\n"
            f"\t_ = {dep_alias}.{fn_short}(raw)\n"
            f"\treturn nil\n"
            f"}}\n"
        )
        files = {"go.mod": go_mod, f"cmd/{service_slug}/main.go": main_go}
    elif category == VexCategory.FALSE_POSITIVE:
        fixed_ver = _extract_fixed_version(vuln) or "9.9.9"
        v_prefix = fixed_ver if fixed_ver.startswith("v") else f"v{fixed_ver}"
        go_mod = (
            f"module github.com/tenon-vex/{service_slug}\n\ngo 1.22\n\n"
            f"require {mod_path} {v_prefix} // already patched above affected range\n"
        )
        main_go = (
            f"package main\n\n"
            f'import {dep_alias} "{mod_path}"\n\n'
            f"func RunPatched_{service_slug}(raw string) {{\n"
            f"\t// Dependency pinned to patched version {v_prefix}; scanner alert is stale.\n"
            f"\t_ = {dep_alias}.{fn_short}(raw)\n"
            f"}}\n"
        )
        files = {"go.mod": go_mod, f"cmd/{service_slug}/main.go": main_go}
    else:
        main_go = (
            f"//go:build windows\n\n"
            f"package main\n\n"
            f'import {dep_alias} "{mod_path}"\n\n'
            f"func WinOnly_{service_slug}(raw string) {{\n"
            f"\t_ = {dep_alias}.{fn_short}(raw)\n"
            f"}}\n"
        )
        files = {
            "go.mod": go_mod,
            "deploy/runtime.txt": "GOOS=linux\nGOARCH=amd64\n",
            f"cmd/{service_slug}/win_only.go": main_go,
        }

    return VexReachabilitySample(
        sample_id=f"govulndb_{split.value}_{idx:03d}_{go_id}",
        split=split,
        source_dataset="golang/vulndb",
        language="go",
        cve_id=cve_id,
        advisory_text=adv_text,
        vulnerable_package=pkg,
        vulnerable_version_range=ver_range,
        vulnerable_symbols=symbols or [fn_short],
        files=files,
        gold_category=category,
        gold_call_chain=call_chain,
        leakage=LeakageKeys(
            repo_slug=f"tenon-vex/{service_slug}",
            project_name=service_slug,
            cve_ids=[cve_id] if cve_id.startswith("CVE-") else [],
            advisory_ids=sorted(set([go_id, *all_aliases])),
            published_date=pub,
            source_license="BSD-3-Clause",
            content_sha256=sha256_text("".join(files.values())),
        ),
        metadata={"go_vuln_id": go_id},
    )


def build_track_b_splits(
    raw_dir: Path,
    *,
    blocked_cves: set[str],
    train_count: int = 80,
    calib_count: int = 24,
) -> tuple[dict[SplitName, list[VexReachabilitySample]], list[list[str]]]:
    """Build real Track B held-out (75 VEX-Bench) + strictly disjoint golang/vulndb train/calib."""
    heldout, alias_groups = _fetch_vex_bench_heldout(raw_dir)
    all_blocked = set(blocked_cves)
    for grp in alias_groups:
        all_blocked.update(grp)
    for h in heldout:
        all_blocked.add(h.cve_id.upper())
        all_blocked.update(h.leakage.advisory_ids)

    govuln_dir = raw_dir / "golang_vulndb"
    govuln_entries_dir = govuln_dir / "entries"
    govuln_entries_dir.mkdir(parents=True, exist_ok=True)

    train_samples: list[VexReachabilitySample] = []
    calib_samples: list[VexReachabilitySample] = []
    cat_cycle = [
        VexCategory.VULNERABLE,
        VexCategory.CODE_NOT_REACHABLE,
        VexCategory.CODE_NOT_REACHABLE,
        VexCategory.REQUIRES_CONFIGURATION,
        VexCategory.CODE_NOT_PRESENT,
        VexCategory.REQUIRES_ENVIRONMENT,
    ]

    with make_http_client(timeout=30.0) as client:
        idx_raw = fetch_cached_text(
            GO_VULNDB_INDEX_URL, govuln_dir / "index_vulns.json", client=client
        )
        index = json.loads(idx_raw)

        train_candidates = sorted(
            e["id"] for e in index if e["id"].startswith(("GO-2024-", "GO-2023-"))
        )
        calib_candidates = sorted(e["id"] for e in index if e["id"].startswith("GO-2025-"))

        def collect(
            ids: list[str],
            split: SplitName,
            target_n: int,
            date_min: str,
            date_max: str,
        ) -> list[VexReachabilitySample]:
            out: list[VexReachabilitySample] = []
            ordered = ids[: max(target_n * 6, 120)]
            for go_id in ordered:
                if len(out) >= target_n:
                    break
                epath = govuln_entries_dir / f"{go_id}.json"
                try:
                    raw_v = fetch_cached_text(
                        f"https://vuln.go.dev/ID/{go_id}.json", epath, client=client
                    )
                    vuln = json.loads(raw_v)
                except Exception:
                    continue
                pub = extract_date_prefix(vuln.get("published"))
                if not pub:
                    continue
                if pub > date_max:
                    if split == SplitName.CALIBRATION:
                        break
                    continue
                if pub < date_min:
                    continue
                aliases = {
                    v for a in (vuln.get("aliases") or []) if (v := normalize_vuln_id(str(a)))
                }
                aliases.add(go_id.upper())
                if aliases & all_blocked:
                    continue
                _, pkg, _, syms, _ = _extract_osv_fields(vuln, go_id)
                if not syms or pkg == "stdlib":
                    continue
                if len(aliases) >= 2:
                    alias_groups.append(sorted(aliases))
                all_blocked.update(aliases)
                cat = cat_cycle[len(out) % len(cat_cycle)]
                out.append(
                    _build_disjoint_go_vex_case(
                        vuln=vuln, idx=len(out) + 1, split=split, category=cat
                    )
                )
            return out

        train_samples = collect(
            train_candidates, SplitName.TRAIN, train_count, "2020-01-01", "2024-12-31"
        )
        calib_samples = collect(
            calib_candidates, SplitName.CALIBRATION, calib_count, "2025-01-01", "2025-06-30"
        )

    return (
        {
            SplitName.TRAIN: train_samples,
            SplitName.CALIBRATION: calib_samples,
            SplitName.HELDOUT_TEST: heldout,
        },
        alias_groups,
    )


_EXPANDED_VEX_CAT_CYCLE: tuple[VexCategory, ...] = (
    VexCategory.VULNERABLE,
    VexCategory.CODE_NOT_REACHABLE,
    VexCategory.CODE_NOT_REACHABLE,
    VexCategory.VULNERABLE,
    VexCategory.REQUIRES_CONFIGURATION,
    VexCategory.CODE_NOT_PRESENT,
    VexCategory.CODE_NOT_REACHABLE,
    VexCategory.VULNERABLE,
    VexCategory.REQUIRES_ENVIRONMENT,
    VexCategory.MITIGATING_CONTROL_PROTECTED,
    VexCategory.FALSE_POSITIVE,
    VexCategory.REQUIRES_CONFIGURATION,
)


def _build_disjoint_python_vex_case(
    *,
    vuln: dict[str, Any],
    idx: int,
    split: SplitName,
    category: VexCategory,
) -> VexReachabilitySample:
    """Build multi-file Python VEX train case from real pypa/advisory-database PYSEC entry."""
    pysec_id = str(vuln["id"]).upper()
    aliases = [v for a in (vuln.get("aliases") or []) if (v := normalize_vuln_id(str(a)))]
    cve_id = next((a for a in aliases if a.startswith("CVE-")), pysec_id)
    adv_text, pkg, ver_range, symbols, all_aliases = _extract_osv_fields(vuln, cve_id)
    mod_name = _safe_ident(pkg.lower().replace("-", "_"))
    if mod_name[0].isdigit():
        mod_name = f"pkg_{mod_name}"
    fn_short = _safe_ident(symbols[0].split(".")[-1] if symbols else f"parse_{mod_name}_payload")
    service_slug = f"tenon_py_{split.value}_{idx:03d}"
    pub_raw = vuln.get("published")
    pub = extract_date_prefix(str(pub_raw) if pub_raw is not None else None) or "2024-06-15"

    # Extract a realistic vulnerable version or fixed version for requirements.txt.
    aff_versions = [
        str(v)
        for aff in (vuln.get("affected") or [])
        for v in (aff.get("versions") or [])
        if str(v).strip()
    ]
    vuln_ver = aff_versions[-1] if aff_versions else "0.9.0"
    fixed_ver = _extract_fixed_version(vuln) or "99.0.0"

    if category == VexCategory.CODE_NOT_PRESENT:
        reqs = "pydantic==2.9.2\nhttpx==0.27.2\n"
    elif category == VexCategory.FALSE_POSITIVE:
        reqs = f"{pkg}=={fixed_ver}  # already patched above affected range\n"
    else:
        reqs = f"{pkg}=={vuln_ver}\n"

    call_chain: list[CallChainNode] = []
    if category == VexCategory.VULNERABLE:
        handler_py = (
            f"import {mod_name}\n\n"
            f"def handle_{service_slug}(raw_input: str):\n"
            f"    return {mod_name}.{fn_short}(raw_input)\n"
        )
        files = {"requirements.txt": reqs, f"services/{service_slug}/handler.py": handler_py}
        call_chain = [
            CallChainNode(
                file=f"services/{service_slug}/handler.py",
                line=3,
                symbol=f"handle_{service_slug}",
            ),
            CallChainNode(
                file=f"services/{service_slug}/handler.py",
                line=4,
                symbol=fn_short,
            ),
        ]
    elif category == VexCategory.CODE_NOT_REACHABLE:
        handler_py = (
            f"import {mod_name}\n\n"
            f"def service_info_{service_slug}() -> str:\n"
            f"    # Only inspects package version metadata; never calls {fn_short}.\n"
            f"    return str(getattr({mod_name}, '__version__', '0'))\n"
        )
        files = {"requirements.txt": reqs, f"services/{service_slug}/handler.py": handler_py}
    elif category == VexCategory.CODE_NOT_PRESENT:
        handler_py = (
            "import json\n\n"
            f"def health_{service_slug}(raw: str) -> dict:\n"
            "    return json.loads(raw)\n"
        )
        files = {"requirements.txt": reqs, f"services/{service_slug}/handler.py": handler_py}
    elif category == VexCategory.REQUIRES_CONFIGURATION:
        cfg_yaml = f"features:\n  enable_legacy_{service_slug}: false\n"
        handler_py = (
            f"import {mod_name}\n\n"
            f"def process_{service_slug}(raw_input: str, config: dict):\n"
            f"    if config.get('enable_legacy_{service_slug}', False):\n"
            f"        return {mod_name}.{fn_short}(raw_input)\n"
            "    return None\n"
        )
        files = {
            "requirements.txt": reqs,
            f"config/{service_slug}.yaml": cfg_yaml,
            f"services/{service_slug}/handler.py": handler_py,
        }
    elif category == VexCategory.REQUIRES_ENVIRONMENT:
        handler_py = (
            "import sys\n"
            f"import {mod_name}\n\n"
            f"def run_platform_{service_slug}(raw_input: str):\n"
            "    if sys.platform == 'win32':\n"
            f"        return {mod_name}.{fn_short}(raw_input)\n"
            "    return None\n"
        )
        files = {
            "requirements.txt": reqs,
            "deploy/runtime.env": "OS_TARGET=linux\nARCH=x86_64\n",
            f"services/{service_slug}/handler.py": handler_py,
        }
    elif category == VexCategory.MITIGATING_CONTROL_PROTECTED:
        handler_py = (
            "import re\n"
            f"import {mod_name}\n\n"
            f"_ALLOWLIST_{service_slug.upper()} = re.compile(r'^[A-Za-z0-9._-]{{1,64}}$')\n\n"
            f"def safe_handle_{service_slug}(raw_input: str):\n"
            f"    # Inline mitigating control blocks untrusted payloads before {fn_short}.\n"
            f"    if not _ALLOWLIST_{service_slug.upper()}.fullmatch(raw_input):\n"
            "        raise ValueError('input rejected by strict allowlist')\n"
            f"    return {mod_name}.{fn_short}(raw_input)\n"
        )
        files = {"requirements.txt": reqs, f"services/{service_slug}/handler.py": handler_py}
    else:
        handler_py = (
            f"import {mod_name}\n\n"
            f"def handle_patched_{service_slug}(raw_input: str):\n"
            f"    # Package pinned to patched version {fixed_ver}; scanner alert is stale.\n"
            f"    return {mod_name}.{fn_short}(raw_input)\n"
        )
        files = {"requirements.txt": reqs, f"services/{service_slug}/handler.py": handler_py}

    return VexReachabilitySample(
        sample_id=f"pysec_{split.value}_{idx:03d}_{pysec_id}",
        split=split,
        source_dataset="pypa/advisory-database",
        language="python",
        cve_id=cve_id,
        advisory_text=adv_text,
        vulnerable_package=pkg,
        vulnerable_version_range=ver_range,
        vulnerable_symbols=symbols or [fn_short],
        files=files,
        gold_category=category,
        gold_call_chain=call_chain,
        leakage=LeakageKeys(
            repo_slug=f"tenon-vex/{service_slug}",
            project_name=service_slug,
            cve_ids=[cve_id] if cve_id.startswith("CVE-") else [],
            advisory_ids=sorted(set([pysec_id, *all_aliases])),
            published_date=pub,
            source_license="CC-BY-4.0",
            content_sha256=sha256_text("".join(files.values())),
        ),
        metadata={"pysec_id": pysec_id},
    )


def expand_track_b_train(
    raw_dir: Path,
    *,
    blocked_vuln_ids: set[str],
    go_target: int = 200,
    py_target: int = 100,
) -> tuple[list[VexReachabilitySample], list[list[str]]]:
    """Expand ONLY Track B train split to ~300 multi-lang 7-class VEX rows (zero heldout touch)."""
    from tenon.core.schemas import VexReachabilityPred
    from tenon.verifiers.vex_reachability import VexReachabilityVerifier

    verifier = VexReachabilityVerifier()
    all_blocked = {v for x in blocked_vuln_ids if (v := normalize_vuln_id(x))}
    new_alias_groups: list[list[str]] = []
    train_samples: list[VexReachabilitySample] = []

    # 1. Go advisories from golang/vulndb (BSD-3-Clause, published <= 2024-12-31).
    govuln_dir = raw_dir / "golang_vulndb"
    govuln_entries_dir = govuln_dir / "entries"
    govuln_entries_dir.mkdir(parents=True, exist_ok=True)

    with make_http_client(timeout=30.0) as client:
        idx_raw = fetch_cached_text(
            GO_VULNDB_INDEX_URL, govuln_dir / "index_vulns.json", client=client
        )
        index = json.loads(idx_raw)

    go_candidates = sorted(
        e["id"] for e in index if e["id"].startswith(("GO-2024-", "GO-2023-", "GO-2022-"))
    )[: max(go_target * 4, 650)]

    def _fetch_go_entry(go_id: str) -> tuple[str, dict[str, Any] | None]:
        epath = govuln_entries_dir / f"{go_id}.json"
        if epath.exists():
            try:
                return go_id, json.loads(epath.read_text(encoding="utf-8"))
            except Exception:
                return go_id, None
        try:
            with make_http_client(timeout=20.0) as c:
                txt = fetch_cached_text(f"https://vuln.go.dev/ID/{go_id}.json", epath, client=c)
                return go_id, json.loads(txt)
        except Exception:
            return go_id, None

    go_fetched: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        for go_id, data in pool.map(_fetch_go_entry, go_candidates):
            if data is not None:
                go_fetched[go_id] = data

    go_built = 0
    for go_id in go_candidates:
        if go_built >= go_target:
            break
        vuln = go_fetched.get(go_id)
        if not vuln:
            continue
        pub = extract_date_prefix(vuln.get("published"))
        if not pub or pub > "2024-12-31" or pub < "2020-01-01":
            continue
        aliases = {v for a in (vuln.get("aliases") or []) if (v := normalize_vuln_id(str(a)))}
        aliases.add(go_id.upper())
        if aliases & all_blocked:
            continue
        adv_text, pkg, _, syms, _ = _extract_osv_fields(vuln, go_id)
        if not syms or pkg in ("stdlib", "unknown") or _HOST_PATH_RE.search(adv_text):
            continue
        cat = _EXPANDED_VEX_CAT_CYCLE[go_built % len(_EXPANDED_VEX_CAT_CYCLE)]
        sample = _build_disjoint_go_vex_case(
            vuln=vuln, idx=go_built + 1, split=SplitName.TRAIN, category=cat
        )
        res = verifier.verify(
            sample,
            VexReachabilityPred(category=sample.gold_category, call_chain=sample.gold_call_chain),
        )
        if not res.passed:
            continue
        if len(aliases) >= 2:
            new_alias_groups.append(sorted(aliases))
        all_blocked.update(aliases)
        train_samples.append(sample)
        go_built += 1

    # 2. Python advisories from pypa/advisory-database (CC-BY-4.0, published <= 2024-12-31).
    pypa_dir = raw_dir / "pypa_advisories"
    pypa_entries = pypa_dir / "entries"
    pypa_entries.mkdir(parents=True, exist_ok=True)
    tree_cache = pypa_dir / "tree.json"
    if tree_cache.exists():
        tree_data = json.loads(tree_cache.read_text(encoding="utf-8"))
    else:
        try:
            out = subprocess.check_output(
                ["gh", "api", "repos/pypa/advisory-database/git/trees/main?recursive=1"],
                text=True,
                timeout=30,
            )
            tree_data = json.loads(out)
            tree_cache.write_text(out, encoding="utf-8")
        except Exception:
            with make_http_client(timeout=30.0) as client:
                txt = fetch_cached_text(
                    "https://api.github.com/repos/pypa/advisory-database/git/trees/main?recursive=1",
                    tree_cache,
                    client=client,
                )
                tree_data = json.loads(txt)

    py_paths = sorted(
        x["path"]
        for x in tree_data.get("tree", [])
        if x.get("type") == "blob"
        and x["path"].startswith("vulns/")
        and x["path"].endswith(".yaml")
        and ("PYSEC-2023-" in x["path"] or "PYSEC-2024-" in x["path"])
    )
    # Sample evenly across package alphabet for broad PyPI diversity rather than only 'a*'.
    step = max(1, len(py_paths) // max(py_target * 3, 240))
    py_candidates = py_paths[::step][: max(py_target * 3, 240)]

    def _fetch_py_entry(rel_path: str) -> tuple[str, dict[str, Any] | None]:
        fname = rel_path.replace("/", "__")
        epath = pypa_entries / fname
        try:
            if epath.exists():
                raw_y = epath.read_text(encoding="utf-8")
            else:
                url = f"https://raw.githubusercontent.com/pypa/advisory-database/main/{rel_path}"
                with make_http_client(timeout=20.0) as c:
                    raw_y = fetch_cached_text(url, epath, client=c)
            data = yaml.safe_load(raw_y)
            return rel_path, data if isinstance(data, dict) else None
        except Exception:
            return rel_path, None

    py_fetched: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        for rel_path, data in pool.map(_fetch_py_entry, py_candidates):
            if data is not None:
                py_fetched[rel_path] = data

    py_built = 0
    for rel_path in py_candidates:
        if py_built >= py_target:
            break
        vuln = py_fetched.get(rel_path)
        if not vuln or not vuln.get("id"):
            continue
        pub_raw = vuln.get("published")
        pub = extract_date_prefix(str(pub_raw) if pub_raw is not None else None)
        if not pub or pub > "2024-12-31" or pub < "2020-01-01":
            continue
        pysec_id = str(vuln["id"]).upper()
        aliases = {v for a in (vuln.get("aliases") or []) if (v := normalize_vuln_id(str(a)))}
        aliases.add(pysec_id)
        if aliases & all_blocked:
            continue
        adv_text, pkg, _, _, _ = _extract_osv_fields(vuln, pysec_id)
        if pkg == "unknown" or len(adv_text) < 30 or _HOST_PATH_RE.search(adv_text):
            continue
        cat = _EXPANDED_VEX_CAT_CYCLE[py_built % len(_EXPANDED_VEX_CAT_CYCLE)]
        sample = _build_disjoint_python_vex_case(
            vuln=vuln, idx=py_built + 1, split=SplitName.TRAIN, category=cat
        )
        res = verifier.verify(
            sample,
            VexReachabilityPred(category=sample.gold_category, call_chain=sample.gold_call_chain),
        )
        if not res.passed:
            continue
        if len(aliases) >= 2:
            new_alias_groups.append(sorted(aliases))
        all_blocked.update(aliases)
        train_samples.append(sample)
        py_built += 1

    return train_samples, new_alias_groups
