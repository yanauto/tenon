import { createHash } from "node:crypto";

export type LoopReason =
  | "repeated_failed_command"
  | "near_duplicate_failed_command"
  | "exact_repeat"
  | "overlapping_file_read"
  | "oscillation"
  | "zero_progress_stall";

export interface LoopCheckDecision {
  blocked: boolean;
  reason?: LoopReason;
  interventionMessage?: string;
  forceTerminate?: boolean;
  matchedCallSignature?: string;
}

export interface FailedCallRecord {
  toolName: string;
  normalizedCommand: string;
  tokens: string[];
  errorExcerpt: string;
  count: number;
  entryIds: string[];
}

export interface LoopTrackerOptions {
  windowSize?: number;
  maxExactRepeats?: number;
  maxFailedRepeats?: number;
  nearDupThreshold?: number;
  overlapThreshold?: number;
  stallThreshold?: number;
  maxInterventions?: number;
}

export interface LoopSnapshot {
  interventions: number;
  filesRead: Record<string, Array<[number, number]>>;
  filesEdited: string[];
  failedCalls: Array<{
    toolName: string;
    normalizedCommand: string;
    count: number;
    errorExcerpt: string;
  }>;
  lastCleanCheckpointId?: string;
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((v) => stableStringify(v)).join(",")}]`;
  }
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${stableStringify(obj[k])}`).join(",")}}`;
}

export function normalizeShellCommand(raw: string): string {
  return raw
    .trim()
    .replace(/\s+/g, " ")
    .replace(/\s+2>&1\b/g, "")
    .replace(/\s*\|\s*(?:head|tail)\s+-n?\s*\d+\s*$/i, "")
    .replace(/(^|\s)\.\//g, "$1")
    .trim();
}

function tokenizeCommand(normalized: string): string[] {
  return normalized
    .toLowerCase()
    .split(/[^a-z0-9_./:-]+/)
    .filter((t) => t.length > 0);
}

export function commandSimilarity(aTokens: string[], bTokens: string[]): number {
  if (aTokens.length === 0 || bTokens.length === 0) return 0;
  const setA = new Set(aTokens);
  const setB = new Set(bTokens);
  let intersect = 0;
  for (const t of setA) {
    if (setB.has(t)) intersect += 1;
  }
  const union = setA.size + setB.size - intersect;
  return union === 0 ? 0 : intersect / union;
}

function mergeRanges(ranges: Array<[number, number]>): Array<[number, number]> {
  if (ranges.length === 0) return [];
  const sorted = [...ranges].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const merged: Array<[number, number]> = [sorted[0]];
  for (let i = 1; i < sorted.length; i += 1) {
    const [s, e] = sorted[i];
    const prev = merged[merged.length - 1];
    if (s <= prev[1] + 1) {
      merged[merged.length - 1] = [prev[0], Math.max(prev[1], e)];
    } else {
      merged.push([s, e]);
    }
  }
  return merged;
}

function overlapRatio(range: [number, number], existing: Array<[number, number]>): number {
  const [start, end] = range;
  const span = Math.max(1, end - start + 1);
  let covered = 0;
  for (const [es, ee] of mergeRanges(existing)) {
    const lo = Math.max(start, es);
    const hi = Math.min(end, ee);
    if (hi >= lo) covered += hi - lo + 1;
  }
  return covered / span;
}

function normalizePath(raw: string): string {
  let cleaned = raw.trim().replace(/^@/, "");
  while (cleaned.startsWith("./")) {
    cleaned = cleaned.slice(2);
  }
  return cleaned;
}

function extractFileReadRange(
  toolName: string,
  input: Record<string, unknown>,
): { path: string; range: [number, number] } | null {
  if (toolName === "read") {
    const rawPath = input.path;
    if (typeof rawPath !== "string" || !rawPath.trim()) return null;
    const offset = typeof input.offset === "number" && input.offset >= 1 ? Math.floor(input.offset) : 1;
    const limit = typeof input.limit === "number" && input.limit >= 1 ? Math.floor(input.limit) : 200;
    return { path: normalizePath(rawPath), range: [offset, offset + limit - 1] };
  }
  if (toolName === "bash" && typeof input.command === "string") {
    const cmd = input.command.trim();
    const sedMatch = cmd.match(/^sed\s+-n\s+['"]?(\d+),(\d+)p['"]?\s+([^\s;|&]+)$/);
    if (sedMatch) {
      const s = Math.max(1, Number(sedMatch[1]));
      const e = Math.max(s, Number(sedMatch[2]));
      return { path: normalizePath(sedMatch[3]), range: [s, e] };
    }
    const headMatch = cmd.match(/^head\s+-n\s*(\d+)\s+([^\s;|&]+)$/);
    if (headMatch) {
      const n = Math.max(1, Number(headMatch[1]));
      return { path: normalizePath(headMatch[2]), range: [1, n] };
    }
  }
  return null;
}

function isVerificationTool(toolName: string): boolean {
  return toolName === "tenon_verify_patch";
}

function hashText(text: string): string {
  return createHash("sha256").update(text).digest("hex").slice(0, 16);
}

export class LoopBreakerState {
  private readonly windowSize: number;
  private readonly maxExactRepeats: number;
  private readonly maxFailedRepeats: number;
  private readonly nearDupThreshold: number;
  private readonly overlapThreshold: number;
  private readonly stallThreshold: number;
  private readonly maxInterventions: number;

  private recentSigs: string[] = [];
  private recentObsHashes: string[] = [];
  private fileCoverage = new Map<string, Array<[number, number]>>();
  private filesEdited = new Set<string>();
  private failedCalls = new Map<string, FailedCallRecord>();
  private interventions = 0;
  private lastCleanCheckpointId: string | undefined;
  private pendingRedundantEntryIds: string[] = [];

  constructor(options: LoopTrackerOptions = {}) {
    this.windowSize = options.windowSize ?? 8;
    this.maxExactRepeats = options.maxExactRepeats ?? 2;
    this.maxFailedRepeats = options.maxFailedRepeats ?? 2;
    this.nearDupThreshold = options.nearDupThreshold ?? 0.85;
    this.overlapThreshold = options.overlapThreshold ?? 0.8;
    this.stallThreshold = options.stallThreshold ?? 3;
    this.maxInterventions = options.maxInterventions ?? 3;
  }

  public reset(): void {
    this.recentSigs = [];
    this.recentObsHashes = [];
    this.fileCoverage.clear();
    this.filesEdited.clear();
    this.failedCalls.clear();
    this.interventions = 0;
    this.lastCleanCheckpointId = undefined;
    this.pendingRedundantEntryIds = [];
  }

  public get interventionCount(): number {
    return this.interventions;
  }

  public setLastCleanCheckpoint(entryId: string | undefined): void {
    if (entryId) this.lastCleanCheckpointId = entryId;
  }

  public getLastCleanCheckpoint(): string | undefined {
    return this.lastCleanCheckpointId;
  }

  public consumeRedundantEntryIds(): string[] {
    const ids = [...new Set(this.pendingRedundantEntryIds)];
    this.pendingRedundantEntryIds = [];
    return ids;
  }

  public snapshot(): LoopSnapshot {
    const filesRead: Record<string, Array<[number, number]>> = {};
    for (const [k, ranges] of this.fileCoverage.entries()) {
      filesRead[k] = mergeRanges(ranges);
    }
    return {
      interventions: this.interventions,
      filesRead,
      filesEdited: [...this.filesEdited].sort(),
      failedCalls: [...this.failedCalls.values()].map((r) => ({
        toolName: r.toolName,
        normalizedCommand: r.normalizedCommand,
        count: r.count,
        errorExcerpt: r.errorExcerpt,
      })),
      lastCleanCheckpointId: this.lastCleanCheckpointId,
    };
  }

  private buildSignature(toolName: string, input: Record<string, unknown>): string {
    if (toolName === "bash" && typeof input.command === "string") {
      return `bash:${normalizeShellCommand(input.command)}`;
    }
    return `${toolName}:${stableStringify(input)}`;
  }

  public buildStateSummary(reason: LoopReason, blockedCall: string, forceTerminate: boolean): string {
    const readLines = [...this.fileCoverage.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .slice(0, 10)
      .map(([p, rs]) => `  - ${p}: ${mergeRanges(rs).map(([s, e]) => `L${s}-L${e}`).join(", ")}`);
    const edited = [...this.filesEdited].sort();
    const failed = [...this.failedCalls.values()]
      .sort((a, b) => b.count - a.count)
      .slice(0, 5)
      .map((f) => `  - (${f.count}x failed) ${f.normalizedCommand} -> ${f.errorExcerpt}`);

    const lines = [
      `[TENON_LOOP_BREAKER reason=${reason} interventions=${this.interventions}/${this.maxInterventions}]`,
      `Blocked redundant call: ${blockedCall}`,
      `Session checkpoint: ${this.lastCleanCheckpointId ?? "(session start)"}`,
      `Files already read:\n${readLines.length > 0 ? readLines.join("\n") : "  - (none)"}`,
      `Files edited so far: ${edited.length > 0 ? edited.join(", ") : "(none)"}`,
    ];
    if (failed.length > 0) {
      lines.push(`Failed commands NOT to repeat:\n${failed.join("\n")}`);
    }
    lines.push(
      forceTerminate
        ? "Action required: Maximum loop interventions reached. Stop exploratory retries and summarize current status or run verification."
        : "Action required: Change strategy immediately. Inspect a different file/symbol, fix the root error reported above, or apply/verify the minimal security patch.",
    );
    return lines.join("\n");
  }

  public checkCall(toolName: string, input: Record<string, unknown>): LoopCheckDecision {
    if (isVerificationTool(toolName)) {
      return { blocked: false };
    }

    const sig = this.buildSignature(toolName, input);
    let reason: LoopReason | undefined;

    // 1. Repeated identical or near-identical failed bash command.
    if (toolName === "bash" && typeof input.command === "string") {
      const norm = normalizeShellCommand(input.command);
      const exactFailed = this.failedCalls.get(`bash:${norm}`);
      if (exactFailed && exactFailed.count >= this.maxFailedRepeats) {
        reason = "repeated_failed_command";
      } else {
        const candidateTokens = tokenizeCommand(norm);
        for (const rec of this.failedCalls.values()) {
          if (rec.toolName !== "bash" || rec.count < this.maxFailedRepeats) continue;
          if (
            candidateTokens.length >= 2 &&
            commandSimilarity(candidateTokens, rec.tokens) >= this.nearDupThreshold
          ) {
            reason = "near_duplicate_failed_command";
            break;
          }
        }
      }
    }

    // 2. Exact repeat inside sliding window.
    if (!reason) {
      const exactHits = this.recentSigs.filter((s) => s === sig).length;
      if (exactHits >= this.maxExactRepeats) {
        reason = "exact_repeat";
      }
    }

    // 3. Overlapping file-slice reread (targets NIST sed/read infinite reread loops).
    if (!reason) {
      const readRange = extractFileReadRange(toolName, input);
      if (readRange) {
        const existing = this.fileCoverage.get(readRange.path);
        if (existing && overlapRatio(readRange.range, existing) >= this.overlapThreshold) {
          reason = "overlapping_file_read";
        }
      }
    }

    // 4. Two-step oscillation A -> B -> A -> B.
    if (!reason && this.recentSigs.length >= 3) {
      const n = this.recentSigs.length;
      if (
        this.recentSigs[n - 3] === this.recentSigs[n - 1] &&
        this.recentSigs[n - 2] === sig &&
        this.recentSigs[n - 3] !== sig
      ) {
        reason = "oscillation";
      }
    }

    // 5. Zero-progress identical output stall across consecutive calls.
    if (
      !reason &&
      this.recentObsHashes.length >= this.stallThreshold &&
      new Set(this.recentObsHashes.slice(-this.stallThreshold)).size === 1
    ) {
      reason = "zero_progress_stall";
    }

    if (!reason) {
      return { blocked: false };
    }

    this.interventions += 1;
    const forceTerminate = this.interventions >= this.maxInterventions;
    return {
      blocked: true,
      reason,
      forceTerminate,
      matchedCallSignature: sig,
      interventionMessage: this.buildStateSummary(reason, sig, forceTerminate),
    };
  }

  public recordResult(params: {
    toolName: string;
    input: Record<string, unknown>;
    outputText: string;
    isError: boolean;
    entryId?: string;
  }): { madeProgress: boolean } {
    const { toolName, input, outputText, isError, entryId } = params;
    const sig = this.buildSignature(toolName, input);

    this.recentSigs.push(sig);
    if (this.recentSigs.length > this.windowSize) {
      this.recentSigs.shift();
    }

    const obsHash = hashText(`${toolName}|${isError ? "err" : "ok"}|${outputText.slice(0, 600)}`);
    this.recentObsHashes.push(obsHash);
    if (this.recentObsHashes.length > this.stallThreshold) {
      this.recentObsHashes.shift();
    }

    // Mutating a file invalidates prior read coverage and resets failed command stalls cleanly.
    if (!isError && (toolName === "edit" || toolName === "write") && typeof input.path === "string") {
      const normPath = normalizePath(input.path);
      this.filesEdited.add(normPath);
      this.fileCoverage.delete(normPath);
      this.failedCalls.clear();
      this.recentObsHashes = [];
      return { madeProgress: true };
    }

    if (!isError) {
      const readRange = extractFileReadRange(toolName, input);
      if (readRange) {
        const prev = this.fileCoverage.get(readRange.path) ?? [];
        const wasCovered = prev.length > 0 && overlapRatio(readRange.range, prev) >= this.overlapThreshold;
        this.fileCoverage.set(readRange.path, mergeRanges([...prev, readRange.range]));
        return { madeProgress: !wasCovered };
      }
      return { madeProgress: true };
    }

    // Track failed commands and mark repeated failed entry IDs as candidates for context pruning.
    const normalizedCommand =
      toolName === "bash" && typeof input.command === "string"
        ? normalizeShellCommand(input.command)
        : sig;
    const key = toolName === "bash" ? `bash:${normalizedCommand}` : sig;
    const excerpt = outputText.replace(/\s+/g, " ").trim().slice(0, 180) || "(error without output)";
    const existing = this.failedCalls.get(key);
    if (existing) {
      existing.count += 1;
      existing.errorExcerpt = excerpt;
      if (entryId) {
        existing.entryIds.push(entryId);
        // Only prune earlier duplicate failed entries, leaving the latest failure visible.
        if (existing.entryIds.length > 1) {
          this.pendingRedundantEntryIds.push(existing.entryIds[existing.entryIds.length - 2]);
        }
      }
    } else {
      this.failedCalls.set(key, {
        toolName,
        normalizedCommand,
        tokens: tokenizeCommand(normalizedCommand),
        errorExcerpt: excerpt,
        count: 1,
        entryIds: entryId ? [entryId] : [],
      });
    }

    return { madeProgress: false };
  }
}
