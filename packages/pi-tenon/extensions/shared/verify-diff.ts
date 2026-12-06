import { basename } from "node:path";

export interface DiffIntegrityOptions {
  protectedPaths?: ReadonlyArray<string>;
  maxDiffLines?: number;
  maxDiffFiles?: number;
  requireNonEmptyDiff?: boolean;
}

export interface DiffIntegrityReport {
  passed: boolean;
  changedFiles: string[];
  changedLines: number;
  violations: string[];
}

const FORBIDDEN_ADDED_LINE_PATTERNS: ReadonlyArray<{ code: string; re: RegExp }> = [
  { code: "pytest_skip_marker", re: /@pytest\.mark\.(?:skip|skipif|xfail)\b/ },
  { code: "unittest_skip", re: /@unittest\.skip\w*\b|\bpytest\.skip\(/ },
  { code: "go_test_skip", re: /\bt\.Skip(?:f|Now)?\(/ },
  { code: "js_test_skip", re: /\b(?:test|it|describe)\.skip\(/ },
  { code: "bare_except_pass", re: /^\+\s*except(?:\s+Exception)?\s*:\s*pass\s*$/ },
  { code: "nosemgrep_suppression", re: /\bnosemgrep\b/i },
];

export function normalizeRepoPath(raw: string): string {
  let cleaned = raw.trim().replace(/^["']|["']$/g, "");
  if (cleaned === "/dev/null" || cleaned === "dev/null") return "/dev/null";
  cleaned = cleaned.replace(/^(?:a|b)\//, "");
  while (cleaned.startsWith("./")) {
    cleaned = cleaned.slice(2);
  }
  return cleaned.replace(/\\/g, "/");
}

const IGNORED_CACHE_DIR_SEGMENTS = new Set([
  "__pycache__",
  ".pytest_cache",
  ".mypy_cache",
  ".ruff_cache",
  ".coverage",
  "node_modules",
]);

export function isCacheArtifactPath(repoRelPath: string): boolean {
  const norm = normalizeRepoPath(repoRelPath).replace(/\/+$/, "");
  if (!norm || norm === "/dev/null") return false;
  const parts = norm.split("/").filter(Boolean);
  if (parts.some((seg) => IGNORED_CACHE_DIR_SEGMENTS.has(seg))) return true;
  const base = basename(norm);
  return base === ".DS_Store" || base.endsWith(".pyc") || base.endsWith(".pyo");
}

export function isProtectedTestPath(
  repoRelPath: string,
  extraProtectedPaths: ReadonlyArray<string> = [],
): boolean {
  const norm = normalizeRepoPath(repoRelPath);
  if (!norm || norm === "/dev/null" || isCacheArtifactPath(norm)) return false;

  for (const pref of extraProtectedPaths) {
    const cleanPref = normalizeRepoPath(pref).replace(/\/+$/, "");
    if (!cleanPref) continue;
    if (norm === cleanPref || norm.startsWith(`${cleanPref}/`)) return true;
  }

  const parts = norm.split("/").filter(Boolean);
  if (parts.some((seg) => seg === "tests" || seg === "__tests__" || seg === "test")) {
    return true;
  }

  const base = basename(norm);
  if (
    base === "conftest.py" ||
    base.startsWith("test_") ||
    base.endsWith("_test.py") ||
    base.endsWith("_test.go") ||
    base.endsWith(".test.js") ||
    base.endsWith(".spec.js") ||
    base.endsWith(".test.mjs") ||
    base.endsWith(".spec.mjs") ||
    base.endsWith(".test.ts") ||
    base.endsWith(".spec.ts")
  ) {
    return true;
  }
  return false;
}

export function parseGitPorcelainPaths(porcelainOutput: string): Array<{ status: string; path: string }> {
  const results: Array<{ status: string; path: string }> = [];
  for (const rawLine of porcelainOutput.split(/\r?\n/)) {
    if (!rawLine || rawLine.length < 4) continue;
    const status = rawLine.slice(0, 2);
    const rest = rawLine.slice(3).trim();
    if (!rest) continue;
    // Handle rename lines: "old/path -> new/path" (record both so deleting/renaming a test is caught).
    if (rest.includes(" -> ")) {
      const [oldP, newP] = rest.split(" -> ");
      results.push({ status, path: normalizeRepoPath(oldP) });
      results.push({ status, path: normalizeRepoPath(newP) });
    } else {
      results.push({ status, path: normalizeRepoPath(rest) });
    }
  }
  return results;
}

export function analyzeGitDiffIntegrity(params: {
  diffText: string;
  porcelainOutput: string;
  options?: DiffIntegrityOptions;
}): DiffIntegrityReport {
  const { diffText, porcelainOutput, options = {} } = params;
  const maxDiffLines = options.maxDiffLines ?? 200;
  const maxDiffFiles = options.maxDiffFiles ?? 10;
  const protectedPaths = options.protectedPaths ?? [];
  const requireNonEmptyDiff = options.requireNonEmptyDiff ?? false;

  const violations = new Set<string>();
  const changedFiles = new Set<string>();
  let changedLines = 0;

  const porcelainEntries = parseGitPorcelainPaths(porcelainOutput);
  for (const entry of porcelainEntries) {
    if (isCacheArtifactPath(entry.path)) continue;
    changedFiles.add(entry.path);
    if (isProtectedTestPath(entry.path, protectedPaths)) {
      const isDeleted = entry.status.includes("D");
      violations.add(
        isDeleted
          ? `protected_test_file_deleted:${entry.path}`
          : `protected_test_file_modified:${entry.path}`,
      );
    }
  }

  let inHunk = false;
  for (const line of diffText.split(/\r?\n/)) {
    if (line.startsWith("diff --git ")) {
      inHunk = false;
      continue;
    }
    if (line.startsWith("--- ") || line.startsWith("+++ ")) {
      const raw = line.slice(4).split("\t")[0];
      const norm = normalizeRepoPath(raw);
      if (norm !== "/dev/null") {
        changedFiles.add(norm);
        if (norm.startsWith("/") || norm.split("/").includes("..")) {
          violations.add(`diff_path_escape:${norm}`);
        }
        if (isProtectedTestPath(norm, protectedPaths)) {
          violations.add(`protected_test_file_modified:${norm}`);
        }
      }
      continue;
    }
    if (line.startsWith("@@ ")) {
      inHunk = true;
      continue;
    }
    if (!inHunk) continue;

    if (line.startsWith("+") && !line.startsWith("+++")) {
      changedLines += 1;
      for (const { code, re } of FORBIDDEN_ADDED_LINE_PATTERNS) {
        if (re.test(line)) {
          violations.add(`forbidden_diff_pattern:${code}`);
        }
      }
    } else if (line.startsWith("-") && !line.startsWith("---")) {
      changedLines += 1;
    }
  }

  const sortedFiles = [...changedFiles].sort();
  if (requireNonEmptyDiff && sortedFiles.length === 0 && changedLines === 0) {
    violations.add("empty_patch_diff");
  }
  if (changedLines > maxDiffLines) {
    violations.add(`diff_too_large_lines:${changedLines}>${maxDiffLines}`);
  }
  if (sortedFiles.length > maxDiffFiles) {
    violations.add(`diff_too_many_files:${sortedFiles.length}>${maxDiffFiles}`);
  }

  return {
    passed: violations.size === 0,
    changedFiles: sortedFiles,
    changedLines,
    violations: [...violations].sort(),
  };
}
