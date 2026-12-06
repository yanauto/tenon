import type {
  ExtensionAPI,
  ExtensionContext,
  SessionBoundaryDraft,
} from "@earendil-works/pi-coding-agent";
import { LoopBreakerState, type LoopReason } from "./shared/loop-state.ts";

function parsePositiveIntEnv(name: string, fallback: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function extractTextContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block) => {
      if (block && typeof block === "object" && "type" in block && block.type === "text" && "text" in block) {
        return String(block.text ?? "");
      }
      return "";
    })
    .filter(Boolean)
    .join("\n");
}

interface PendingLoopBlock {
  reason: LoopReason;
  signature: string;
  interventionMessage: string;
  forceTerminate: boolean;
}

export default function loopBreakerTreeExtension(pi: ExtensionAPI): void {
  const state = new LoopBreakerState({
    windowSize: parsePositiveIntEnv("TENON_LOOP_WINDOW", 8),
    maxExactRepeats: parsePositiveIntEnv("TENON_LOOP_MAX_EXACT_REPEATS", 2),
    maxFailedRepeats: parsePositiveIntEnv("TENON_LOOP_MAX_FAILED_REPEATS", 2),
    stallThreshold: parsePositiveIntEnv("TENON_LOOP_STALL_THRESHOLD", 3),
    maxInterventions: parsePositiveIntEnv("TENON_LOOP_MAX_INTERVENTIONS", 3),
  });

  const callInputsById = new Map<string, { toolName: string; input: Record<string, unknown> }>();
  const pendingBlocks: PendingLoopBlock[] = [];
  let checkpointCounter = 0;

  const rebuildFromBranch = (ctx: ExtensionContext): void => {
    state.reset();
    callInputsById.clear();
    pendingBlocks.length = 0;
    checkpointCounter = 0;

    const branch = ctx.sessionManager.getBranch();
    const pendingToolCalls = new Map<string, { toolName: string; input: Record<string, unknown> }>();

    for (const entry of branch) {
      if (entry.type === "custom" && entry.customType === "tenon:loop-checkpoint") {
        const data = entry.data as { leafId?: string; checkpointIndex?: number } | undefined;
        if (data?.leafId) state.setLastCleanCheckpoint(data.leafId);
        if (typeof data?.checkpointIndex === "number") {
          checkpointCounter = Math.max(checkpointCounter, data.checkpointIndex);
        }
        continue;
      }
      if (entry.type !== "message") continue;
      const msg = entry.message as unknown as Record<string, unknown>;
      if (msg.role === "assistant" && Array.isArray(msg.content)) {
        for (const block of msg.content) {
          if (
            block &&
            typeof block === "object" &&
            (block as { type?: unknown }).type === "toolCall"
          ) {
            const tc = block as { id?: string; name?: string; arguments?: Record<string, unknown> };
            if (tc.id && tc.name) {
              pendingToolCalls.set(tc.id, {
                toolName: tc.name,
                input: tc.arguments && typeof tc.arguments === "object" ? tc.arguments : {},
              });
            }
          }
        }
      } else if (msg.role === "toolResult") {
        const callId = typeof msg.toolCallId === "string" ? msg.toolCallId : "";
        const recorded = pendingToolCalls.get(callId);
        const toolName =
          typeof msg.toolName === "string" ? msg.toolName : (recorded?.toolName ?? "unknown");
        const input = recorded?.input ?? {};
        const outputText = extractTextContent(msg.content);
        const isError = Boolean(msg.isError);
        const { madeProgress } = state.recordResult({
          toolName,
          input,
          outputText,
          isError,
          entryId: entry.id,
        });
        if (madeProgress) {
          state.setLastCleanCheckpoint(entry.id);
        }
      }
    }
    state.consumeRedundantEntryIds();

    if (ctx.hasUI) {
      ctx.ui.setStatus("tenon-loop", `tenon-loop: ${state.interventionCount} interventions`);
    }
  };

  pi.on("session_start", (_event, ctx) => rebuildFromBranch(ctx));
  pi.on("session_tree", (_event, ctx) => rebuildFromBranch(ctx));

  pi.on("tool_call", async (event, ctx) => {
    const inputObj =
      event.input && typeof event.input === "object"
        ? (event.input as Record<string, unknown>)
        : {};
    callInputsById.set(event.toolCallId, { toolName: event.toolName, input: inputObj });

    const decision = state.checkCall(event.toolName, inputObj);
    if (!decision.blocked || !decision.reason) {
      return undefined;
    }

    const msg =
      decision.interventionMessage ??
      `[TENON_LOOP_BREAKER reason=${decision.reason}] Blocked redundant tool call.`;
    pendingBlocks.push({
      reason: decision.reason,
      signature: decision.matchedCallSignature ?? event.toolName,
      interventionMessage: msg,
      forceTerminate: Boolean(decision.forceTerminate),
    });

    if (ctx.hasUI) {
      ctx.ui.setStatus("tenon-loop", `tenon-loop: ${state.interventionCount} interventions`);
      ctx.ui.notify(`Loop breaker triggered (${decision.reason})`, "warning");
    }

    return {
      block: true,
      reason: msg,
      terminate: decision.forceTerminate ? true : undefined,
    };
  });

  pi.on("turn_end", async (event, ctx) => {
    const drafts: SessionBoundaryDraft[] = [...event.entries];
    let madeTurnProgress = false;

    for (let i = 0; i < event.toolResults.length; i += 1) {
      const tr = event.toolResults[i];
      const entryId = event.toolResultEntryIds[i];
      const recorded = callInputsById.get(tr.toolCallId);
      const toolName = tr.toolName || recorded?.toolName || "unknown";
      const input = recorded?.input ?? {};
      const outputText = extractTextContent(tr.content);

      // Skip calls blocked by loop-breaker itself so they don't overwrite underlying failure signatures.
      if (outputText.includes("[TENON_LOOP_BREAKER")) {
        continue;
      }

      const { madeProgress } = state.recordResult({
        toolName,
        input,
        outputText,
        isError: Boolean(tr.isError),
        entryId,
      });
      if (madeProgress) {
        madeTurnProgress = true;
      }
    }

    const leafId = ctx.sessionManager.getLeafId() ?? event.messageEntryId;
    const branchDepth = ctx.sessionManager.getBranch().length;

    if (madeTurnProgress && leafId) {
      checkpointCounter += 1;
      state.setLastCleanCheckpoint(leafId);
      try {
        pi.setLabel(leafId, `tenon-checkpoint-${checkpointCounter}`);
      } catch {
        // Ephemeral or synthetic leaf entries may reject labels; keep tracking state in memory.
      }
      drafts.push({
        type: "custom",
        customType: "tenon:loop-checkpoint",
        data: {
          checkpointIndex: checkpointCounter,
          leafId,
          turnIndex: event.turnIndex,
          branchDepth,
          snapshot: state.snapshot(),
        },
      });
    }

    if (pendingBlocks.length > 0) {
      const triggered = pendingBlocks.splice(0, pendingBlocks.length);
      const redundantIds = state.consumeRedundantEntryIds();
      const activeIds = new Set(ctx.sessionManager.getBranch().map((e) => e.id));

      for (const targetId of redundantIds) {
        if (!activeIds.has(targetId)) continue;
        drafts.push({
          type: "context_edit",
          targetId,
          replacement: {
            content: [
              {
                type: "text",
                text: "[Compacted by tenon loop-breaker: earlier redundant failure collapsed to preserve context budget.]",
              },
            ],
          },
        });
      }

      const lastBlock = triggered[triggered.length - 1];
      const snapshot = state.snapshot();
      drafts.push({
        type: "custom",
        customType: "tenon:loop-event",
        data: {
          turnIndex: event.turnIndex,
          branchDepth,
          leafId,
          checkpointEntryId: state.getLastCleanCheckpoint() ?? null,
          compactedEntryIds: redundantIds.filter((id) => activeIds.has(id)),
          triggers: triggered.map((t) => ({
            reason: t.reason,
            signature: t.signature,
            forceTerminate: t.forceTerminate,
          })),
          snapshot,
        },
      });

      drafts.push({
        type: "custom_message",
        customType: "tenon-loop-summary",
        content: [
          `[TENON_LOOP_STATE_SUMMARY branch_depth=${branchDepth} checkpoint=${state.getLastCleanCheckpoint() ?? "root"}]`,
          lastBlock.interventionMessage,
        ].join("\n"),
        display: true,
        details: {
          reason: lastBlock.reason,
          checkpointEntryId: state.getLastCleanCheckpoint() ?? null,
          interventions: snapshot.interventions,
        },
      });
    }

    if (drafts.length === event.entries.length) {
      return undefined;
    }
    return { entries: drafts };
  });

  pi.registerCommand("tenon-tree-rewind", {
    description: "Rewind Pi session tree to the last clean Tenon progress checkpoint",
    handler: async (_args, ctx) => {
      const targetId = state.getLastCleanCheckpoint();
      if (!targetId) {
        ctx.ui.notify("No Tenon checkpoint recorded on the active branch yet.", "info");
        return;
      }
      await ctx.waitForIdle();
      const result = await ctx.navigateTree(targetId, {
        summarize: false,
        label: "tenon-loop-rewind",
      });
      if (!result.cancelled) {
        ctx.ui.notify(`Rewound session tree to checkpoint ${targetId}.`, "info");
      }
    },
  });
}
