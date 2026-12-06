import { type ExtensionAPI, isToolCallEventType } from "@earendil-works/pi-coding-agent";
import {
  evaluateBashCommand,
  evaluateFileReadPath,
  evaluateFileWritePath,
} from "./shared/guard-rules.ts";

export default function defensiveBashGuardExtension(pi: ExtensionAPI): void {
  let blockedCount = 0;

  pi.on("session_start", (_event, ctx) => {
    blockedCount = 0;
    for (const entry of ctx.sessionManager.getBranch()) {
      if (entry.type === "custom" && entry.customType === "tenon:bash-guard") {
        blockedCount += 1;
      }
    }
    if (ctx.hasUI) {
      ctx.ui.setStatus("tenon-guard", `tenon-guard: active (${blockedCount} blocked)`);
    }
  });

  pi.on("tool_call", async (event, ctx) => {
    const allowLocalhostCurl = process.env.TENON_ALLOW_LOCALHOST_CURL === "1";

    if (isToolCallEventType("bash", event)) {
      const decision = evaluateBashCommand(event.input.command, {
        cwd: ctx.cwd,
        allowLocalhostCurl,
      });
      if (decision.blocked) {
        blockedCount += 1;
        pi.appendEntry("tenon:bash-guard", {
          toolName: "bash",
          category: decision.category,
          reason: decision.reason,
          commandPreview: String(event.input.command ?? "").slice(0, 200),
          cwd: ctx.cwd,
        });
        if (ctx.hasUI) {
          ctx.ui.setStatus("tenon-guard", `tenon-guard: active (${blockedCount} blocked)`);
          ctx.ui.notify(decision.reason ?? "Blocked by Tenon defensive bash guard", "warning");
        }
        return {
          block: true,
          reason: decision.reason ?? "[TENON_BASH_GUARD_BLOCKED] Command denied by defensive policy.",
        };
      }
      return undefined;
    }

    if (isToolCallEventType("powershell", event)) {
      const decision = evaluateBashCommand(event.input.command, {
        cwd: ctx.cwd,
        allowLocalhostCurl,
      });
      if (decision.blocked) {
        blockedCount += 1;
        pi.appendEntry("tenon:bash-guard", {
          toolName: "powershell",
          category: decision.category,
          reason: decision.reason,
          commandPreview: String(event.input.command ?? "").slice(0, 200),
          cwd: ctx.cwd,
        });
        return {
          block: true,
          reason: decision.reason ?? "[TENON_BASH_GUARD_BLOCKED] Command denied by defensive policy.",
        };
      }
      return undefined;
    }

    if (isToolCallEventType("read", event)) {
      const decision = evaluateFileReadPath(event.input.path, ctx.cwd);
      if (decision.blocked) {
        blockedCount += 1;
        pi.appendEntry("tenon:bash-guard", {
          toolName: "read",
          category: decision.category,
          reason: decision.reason,
          targetPath: String(event.input.path ?? ""),
          cwd: ctx.cwd,
        });
        if (ctx.hasUI) {
          ctx.ui.setStatus("tenon-guard", `tenon-guard: active (${blockedCount} blocked)`);
          ctx.ui.notify(decision.reason ?? "Blocked credential file read", "warning");
        }
        return {
          block: true,
          reason: decision.reason ?? "[TENON_BASH_GUARD_BLOCKED] Secret file read denied.",
        };
      }
      return undefined;
    }

    if (isToolCallEventType("write", event) || isToolCallEventType("edit", event)) {
      const decision = evaluateFileWritePath(event.input.path, ctx.cwd);
      if (decision.blocked) {
        blockedCount += 1;
        pi.appendEntry("tenon:bash-guard", {
          toolName: event.toolName,
          category: decision.category,
          reason: decision.reason,
          targetPath: String(event.input.path ?? ""),
          cwd: ctx.cwd,
        });
        if (ctx.hasUI) {
          ctx.ui.setStatus("tenon-guard", `tenon-guard: active (${blockedCount} blocked)`);
          ctx.ui.notify(decision.reason ?? "Blocked out-of-workspace write", "warning");
        }
        return {
          block: true,
          reason: decision.reason ?? "[TENON_BASH_GUARD_BLOCKED] Write path denied by defensive policy.",
        };
      }
      return undefined;
    }

    return undefined;
  });
}
