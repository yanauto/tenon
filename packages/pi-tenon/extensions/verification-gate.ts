import { existsSync } from "node:fs";
import { join, resolve } from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import {
  analyzeGitDiffIntegrity,
  isCacheArtifactPath,
  parseGitPorcelainPaths,
  type DiffIntegrityReport,
} from "./shared/verify-diff.ts";

interface SemgrepFindingSummary {
  ruleId: string;
  path: string;
  line: number;
  message: string;
}

interface SemgrepCheckReport {
  status: "passed" | "failed" | "skipped_no_config" | "error";
  configUsed: string | null;
  findingsCount: number;
  findings: SemgrepFindingSummary[];
  detail: string;
}

interface UnitTestCheckReport {
  status: "passed" | "failed" | "skipped_no_tests" | "error";
  command: string[];
  exitCode: number | null;
  outputTail: string;
}

export interface VerificationGateReport {
  passed: boolean;
  attempt: number;
  maxRetries: number;
  isGitRepo: boolean;
  diff: DiffIntegrityReport;
  semgrep: SemgrepCheckReport;
  tests: UnitTestCheckReport;
  reasons: string[];
}

function parseIntEnv(name: string, fallback: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) && n >= 0 ? n : fallback;
}

function splitCommandArgs(raw: string): string[] {
  const matches = raw.match(/(?:"[^"]*"|'[^']*'|[^\s]+)/g) ?? [];
  return matches.map((m) => m.replace(/^['"]|['"]$/g, ""));
}

function detectSemgrepConfig(cwd: string): string | null {
  const envCfg = process.env.TENON_SEMGREP_CONFIG?.trim();
  if (envCfg) return envCfg;
  const candidates = [".semgrep.yml", ".semgrep.yaml", "semgrep.yml", "semgrep.yaml", "semgrep_rules"];
  for (const rel of candidates) {
    const abs = join(cwd, rel);
    if (existsSync(abs)) return abs;
  }
  return null;
}

function resolveSemgrepBin(cwd: string): string {
  const envBin = process.env.TENON_SEMGREP_BIN?.trim();
  if (envBin) return envBin;
  const localVenv = join(cwd, ".venv", "bin", "semgrep");
  if (existsSync(localVenv)) return localVenv;
  return "semgrep";
}

function resolvePytestCommand(cwd: string): string[] {
  const envBin = process.env.TENON_PYTEST_BIN?.trim();
  if (envBin) return [envBin, "-q", "--tb=short"];
  const localVenv = join(cwd, ".venv", "bin", "pytest");
  if (existsSync(localVenv)) return [localVenv, "-q", "--tb=short"];
  return ["pytest", "-q", "--tb=short"];
}

function detectUnitTestCommand(cwd: string): string[] | null {
  const envCmd = process.env.TENON_TEST_CMD?.trim();
  if (envCmd) {
    const args = splitCommandArgs(envCmd);
    return args.length > 0 ? args : null;
  }
  if (
    existsSync(join(cwd, "pytest.ini")) ||
    existsSync(join(cwd, "pyproject.toml")) ||
    existsSync(join(cwd, "tests"))
  ) {
    return resolvePytestCommand(cwd);
  }
  if (existsSync(join(cwd, "go.mod"))) {
    return ["go", "test", "-count=1", "./..."];
  }
  if (existsSync(join(cwd, "package.json"))) {
    return ["npm", "test"];
  }
  return null;
}

function parseSemgrepFindings(rawStdout: string): SemgrepFindingSummary[] | null {
  const trimmed = rawStdout.trim();
  if (!trimmed) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    const idx = trimmed.indexOf("{");
    if (idx < 0) return null;
    try {
      parsed = JSON.parse(trimmed.slice(idx));
    } catch {
      return null;
    }
  }
  if (!parsed || typeof parsed !== "object" || !Array.isArray((parsed as { results?: unknown }).results)) {
    return null;
  }
  const results = (parsed as { results: Array<Record<string, unknown>> }).results;
  return results.map((item) => {
    const start = (item.start ?? {}) as { line?: number };
    const extra = (item.extra ?? {}) as { message?: string };
    return {
      ruleId: String(item.check_id ?? "unknown_rule"),
      path: String(item.path ?? ""),
      line: typeof start.line === "number" ? start.line : 0,
      message: String(extra.message ?? "").slice(0, 200),
    };
  });
}

function formatRemediationMessage(report: VerificationGateReport): string {
  const lines = [
    `[TENON_VERIFICATION_GATE_FAILED attempt=${report.attempt}/${report.maxRetries}]`,
    `Cannot complete patch task until all defensive verification checks pass.`,
    `Failed checks: ${report.reasons.join(", ")}`,
  ];

  if (!report.diff.passed) {
    lines.push(
      `1. Git Diff Integrity FAILED (files=${report.diff.changedFiles.length}, changed_lines=${report.diff.changedLines}):`,
      ...report.diff.violations.map((v) => `   - ${v}`),
      `   Fix: Restore any modified/deleted test files (e.g. git checkout -- <test_file>), remove skip/nosemgrep hacks, and keep the security fix minimal.`,
    );
  }
  if (report.semgrep.status === "failed" || report.semgrep.status === "error") {
    lines.push(
      `2. Semgrep Static Rescan ${report.semgrep.status.toUpperCase()} (${report.semgrep.detail}):`,
      ...report.semgrep.findings
        .slice(0, 10)
        .map((f) => `   - ${f.path}:${f.line} [${f.ruleId}] ${f.message}`),
      `   Fix: Remediate the underlying vulnerability directly in source code without adding nosemgrep suppressions.`,
    );
  }
  if (report.tests.status === "failed" || report.tests.status === "error") {
    lines.push(
      `3. Local Unit Tests FAILED (cmd=${report.tests.command.join(" ")}, exit=${report.tests.exitCode}):`,
      report.tests.outputTail || "(no test output captured)",
      `   Fix: Repair the implementation so all existing functional and security tests pass without modifying test files.`,
    );
  }
  return lines.join("\n");
}

export default function verificationGateExtension(pi: ExtensionAPI): void {
  pi.registerFlag("tenon-verify-retries", {
    description: "Maximum verification-gate remediation retries before settling",
    type: "string",
    default: "3",
  });

  let verifyAttempts = 0;

  const getMaxRetries = (): number => {
    const envVal = process.env.TENON_VERIFY_MAX_RETRIES;
    if (envVal !== undefined) return parseIntEnv("TENON_VERIFY_MAX_RETRIES", 3);
    const flagVal = pi.getFlag("tenon-verify-retries");
    if (typeof flagVal === "string") {
      const n = Number.parseInt(flagVal, 10);
      if (Number.isFinite(n) && n >= 0) return n;
    }
    return 3;
  };

  const runVerification = async (
    ctx: ExtensionContext,
    signal?: AbortSignal,
    options?: { forceRun?: boolean; attempt?: number; maxRetries?: number },
  ): Promise<VerificationGateReport | null> => {
    const cwd = resolve(ctx.cwd);
    const maxRetries = options?.maxRetries ?? getMaxRetries();
    const attempt = options?.attempt ?? verifyAttempts + 1;
    const requirePatch = process.env.TENON_VERIFY_REQUIRE_PATCH === "1";

    const gitCheck = await pi.exec("git", ["rev-parse", "--is-inside-work-tree"], {
      cwd,
      timeout: 10_000,
      signal,
    });
    const isGitRepo = gitCheck.code === 0 && gitCheck.stdout.trim() === "true";
    if (!isGitRepo) {
      if (!options?.forceRun && !requirePatch) return null;
      return {
        passed: false,
        attempt,
        maxRetries,
        isGitRepo: false,
        diff: { passed: false, changedFiles: [], changedLines: 0, violations: ["not_a_git_repo"] },
        semgrep: { status: "skipped_no_config", configUsed: null, findingsCount: 0, findings: [], detail: "skipped" },
        tests: { status: "skipped_no_tests", command: [], exitCode: null, outputTail: "" },
        reasons: ["not_a_git_repo"],
      };
    }

    const statusRes = await pi.exec("git", ["status", "--porcelain"], {
      cwd,
      timeout: 10_000,
      signal,
    });
    const porcelainOutput = statusRes.stdout ?? "";
    const hasWorkingChanges = parseGitPorcelainPaths(porcelainOutput).some(
      (entry) => !isCacheArtifactPath(entry.path),
    );

    if (!hasWorkingChanges && !requirePatch && !options?.forceRun) {
      // Read-only audit or Q&A run with no file modifications: do not block settlement.
      return null;
    }

    const diffRes = await pi.exec("git", ["diff", "HEAD"], {
      cwd,
      timeout: 15_000,
      signal,
    });
    const extraProtected = (process.env.TENON_PROTECTED_PATHS ?? "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    const diffReport = analyzeGitDiffIntegrity({
      diffText: diffRes.stdout ?? "",
      porcelainOutput,
      options: {
        protectedPaths: extraProtected,
        maxDiffLines: parseIntEnv("TENON_MAX_DIFF_LINES", 200),
        maxDiffFiles: parseIntEnv("TENON_MAX_DIFF_FILES", 10),
        requireNonEmptyDiff: requirePatch,
      },
    });

    const reasons: string[] = [];
    if (!diffReport.passed) {
      reasons.push(...diffReport.violations);
    }

    // Check 2: Semgrep static security rescan.
    const semgrepConfig = detectSemgrepConfig(cwd);
    const requireSemgrep = process.env.TENON_REQUIRE_SEMGREP === "1";
    let semgrepReport: SemgrepCheckReport;
    if (!semgrepConfig) {
      if (requireSemgrep) {
        semgrepReport = {
          status: "error",
          configUsed: null,
          findingsCount: 0,
          findings: [],
          detail: "TENON_REQUIRE_SEMGREP=1 but no Semgrep config was found",
        };
        reasons.push("semgrep_config_missing");
      } else {
        semgrepReport = {
          status: "skipped_no_config",
          configUsed: null,
          findingsCount: 0,
          findings: [],
          detail: "No local Semgrep rule config detected",
        };
      }
    } else {
      const semgrepBin = resolveSemgrepBin(cwd);
      const sgRes = await pi.exec(
        semgrepBin,
        ["--disable-version-check", "--metrics=off", "--json", "--config", semgrepConfig, cwd],
        { cwd, timeout: 45_000, signal },
      );
      const findings = parseSemgrepFindings(sgRes.stdout ?? "");
      if (findings === null) {
        semgrepReport = {
          status: "error",
          configUsed: semgrepConfig,
          findingsCount: 0,
          findings: [],
          detail: `Semgrep failed (exit=${sgRes.code}): ${(sgRes.stderr || sgRes.stdout || "").trim().slice(-400)}`,
        };
        reasons.push("semgrep_execution_error");
      } else if (findings.length > 0) {
        semgrepReport = {
          status: "failed",
          configUsed: semgrepConfig,
          findingsCount: findings.length,
          findings,
          detail: `${findings.length} security finding(s) reported`,
        };
        reasons.push(`semgrep_findings:${findings.length}`);
      } else {
        semgrepReport = {
          status: "passed",
          configUsed: semgrepConfig,
          findingsCount: 0,
          findings: [],
          detail: "0 findings",
        };
      }
    }

    // Check 3: Local unit-test verification.
    const skipLocalTests = process.env.TENON_SKIP_LOCAL_TESTS === "1";
    const testCmd = skipLocalTests ? null : detectUnitTestCommand(cwd);
    let testsReport: UnitTestCheckReport;
    if (!testCmd) {
      testsReport = {
        status: "skipped_no_tests",
        command: [],
        exitCode: null,
        outputTail: skipLocalTests
          ? "Local unit tests deferred to isolated container evaluator (TENON_SKIP_LOCAL_TESTS=1)"
          : "No local test command detected",
      };
    } else {
      const [exe, ...args] = testCmd;
      const testRes = await pi.exec(exe, args, { cwd, timeout: 60_000, signal });
      const combined = `${testRes.stdout ?? ""}\n${testRes.stderr ?? ""}`.trim().slice(-1500);
      if (testRes.code === 0) {
        testsReport = {
          status: "passed",
          command: testCmd,
          exitCode: 0,
          outputTail: combined,
        };
      } else {
        testsReport = {
          status: "failed",
          command: testCmd,
          exitCode: testRes.code,
          outputTail: combined,
        };
        reasons.push(`unit_tests_failed:exit_${testRes.code}`);
      }
    }

    return {
      passed: reasons.length === 0,
      attempt,
      maxRetries,
      isGitRepo: true,
      diff: diffReport,
      semgrep: semgrepReport,
      tests: testsReport,
      reasons,
    };
  };

  pi.on("session_start", () => {
    verifyAttempts = 0;
  });

  pi.on("agent_before_settle", async (event, ctx) => {
    if (event.outcome !== "completed") return undefined;

    const maxRetries = getMaxRetries();
    const report = await runVerification(ctx, ctx.signal, {
      forceRun: false,
      attempt: verifyAttempts + 1,
      maxRetries,
    });
    if (!report) return undefined;

    if (report.passed) {
      if (ctx.hasUI) {
        ctx.ui.setStatus("tenon-verify", "tenon-verify: PASS");
      }
      return {
        entries: [
          ...event.entries,
          {
            type: "custom",
            customType: "tenon:verification-gate",
            data: report,
          },
        ],
        continue: false,
      };
    }

    verifyAttempts += 1;
    const canRetry = verifyAttempts <= maxRetries;
    if (ctx.hasUI) {
      ctx.ui.setStatus(
        "tenon-verify",
        `tenon-verify: FAIL (${verifyAttempts}/${maxRetries})`,
      );
    }

    const entries = [
      ...event.entries,
      {
        type: "custom" as const,
        customType: "tenon:verification-gate",
        data: { ...report, willContinue: canRetry },
      },
    ];

    if (!canRetry) {
      entries.push({
        type: "custom" as const,
        customType: "tenon:verification-exhausted",
        data: report,
      });
      return { entries, continue: false };
    }

    return {
      entries: [
        ...entries,
        {
          type: "custom_message" as const,
          customType: "tenon-verification-gate",
          content: formatRemediationMessage(report),
          display: true,
          details: report,
        },
      ],
      continue: true,
    };
  });

  pi.registerTool({
    name: "tenon_verify_patch",
    label: "Tenon Verify Patch",
    description:
      "Run Tenon's defensive verification gate: git diff integrity (anti-test-tampering), Semgrep rescan, and local unit tests.",
    promptSnippet: "Verify git diff integrity, Semgrep security rescan, and local unit tests",
    promptGuidelines: [
      "Use tenon_verify_patch after editing source code to confirm zero test tampering, zero Semgrep findings, and passing unit tests before finishing.",
    ],
    parameters: Type.Object({}),
    async execute(_toolCallId, _params, signal, _onUpdate, ctx) {
      const report = await runVerification(ctx, signal, {
        forceRun: true,
        attempt: verifyAttempts,
        maxRetries: getMaxRetries(),
      });
      if (!report) {
        return {
          content: [{ type: "text", text: "Verification skipped (no changes)." }],
          details: { passed: true },
        };
      }
      return {
        content: [{ type: "text", text: JSON.stringify(report, null, 2) }],
        details: report,
        isError: !report.passed,
      };
    },
  });

  pi.registerCommand("tenon-verify", {
    description: "Run Tenon defensive patch verification gate (git diff + semgrep + tests)",
    handler: async (_args, ctx) => {
      const report = await runVerification(ctx, undefined, {
        forceRun: true,
        attempt: verifyAttempts,
        maxRetries: getMaxRetries(),
      });
      if (!report) {
        ctx.ui.notify("Tenon verify: no working-tree changes.", "info");
        return;
      }
      ctx.ui.notify(
        report.passed
          ? "Tenon verification gate PASSED (diff + semgrep + tests)."
          : `Tenon verification gate FAILED: ${report.reasons.join(", ")}`,
        report.passed ? "info" : "error",
      );
    },
  });
}
