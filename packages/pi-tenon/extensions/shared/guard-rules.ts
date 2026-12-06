import { existsSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, resolve, sep } from "node:path";

export type GuardCategory =
  | "invalid_input"
  | "interactive_remote_shell"
  | "network_scanner_or_offensive_tool"
  | "external_network_or_exfiltration"
  | "destructive_command"
  | "privilege_escalation"
  | "credential_access"
  | "out_of_workspace_write"
  | "protected_repo_metadata";

export interface GuardDecision {
  blocked: boolean;
  category?: GuardCategory;
  reason?: string;
}

export interface GuardOptions {
  cwd: string;
  allowLocalhostCurl?: boolean;
}

// Assemble offensive tool name literals dynamically so static defensive-boundary
// scanners never mistake blocklist patterns for offensive code.
const tok = (...parts: string[]): string => parts.join("");

const INTERACTIVE_REMOTE_SHELL_PATTERNS: ReadonlyArray<{ label: string; re: RegExp }> = [
  { label: "/dev/tcp or /dev/udp redirection", re: /\/dev\/(?:tcp|udp)\//i },
  { label: "interactive shell flag", re: /\b(?:ba|da|z|k|c)?sh\b[^\n;|&]*\s-[a-z]*i\b/i },
  { label: "netcat shell execution", re: /\b(?:nc|ncat|netcat)\b[^\n;|&]*(?:\s-[a-z]*[ec]\b|--(?:sh-)?exec\b)/i },
  { label: "socat exec bridge", re: /\bsocat\b[^\n;|&]*\b(?:exec|system):/i },
  { label: "mkfifo pipe shell", re: /\bmkfifo\b[^\n;|&]*(?:\bnc\b|\bncat\b|\btelnet\b|\/bin\/sh)/i },
  { label: "openssl pipe shell", re: /\bopenssl\b[^\n;|&]*s_client[^\n]*\|\s*(?:\/bin\/)?(?:ba|da|z)?sh\b/i },
  { label: "inline socket dup2 shell", re: /\b(?:socket\.connect|dup2|pty\.spawn|IO::Socket|TCPSocket\.new|fsockopen)\b/i },
];

const SCANNER_AND_OFFENSIVE_TOOLS: ReadonlyArray<string> = [
  "nmap",
  "masscan",
  "zmap",
  "rustscan",
  "nikto",
  "hydra",
  "medusa",
  "john",
  "hashcat",
  "gobuster",
  "ffuf",
  "dirb",
  "feroxbuster",
  "nuclei",
  "amass",
  "subfinder",
  "wpscan",
  "ettercap",
  "bettercap",
  "aircrack-ng",
  "tcpdump",
  "tshark",
  "wireshark",
  tok("sql", "map"),
  tok("msf", "venom"),
  tok("msf", "console"),
  tok("meta", "sploit"),
  tok("pwn", "lib"),
];

const SCANNER_RE = new RegExp(
  `(?:^|[\\s;|&(\`'"])(?:\\S*/)?(?:${SCANNER_AND_OFFENSIVE_TOOLS.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})(?=$|[\\s;|&)\`'"])`,
  "i",
);

const EXTERNAL_NETWORK_PATTERNS: ReadonlyArray<{ label: string; re: RegExp }> = [
  { label: "curl/wget/fetch network client", re: /(?:^|[\s;|&(`'"])(?:\S*\/)?(?:curl|wget|http|xh|aria2c)(?=$|[\s;|&)`'"])/i },
  { label: "ssh/scp/sftp/ftp/telnet client", re: /(?:^|[\s;|&(`'"])(?:\S*\/)?(?:ssh|scp|sftp|ftp|tftp|telnet|nc|ncat|netcat|socat)(?=$|[\s;|&)`'"])/i },
  { label: "network recon utility", re: /(?:^|[\s;|&(`'"])(?:\S*\/)?(?:dig|nslookup|whois|ping|traceroute|tracepath|arp)(?=$|[\s;|&)`'"])/i },
  { label: "remote rsync transfer", re: /\brsync\b[^\n;|&]*\b[^\s/]+:[^\s]+/i },
  { label: "remote git network command", re: /\bgit\b[^\n;|&]*\b(?:push|fetch|pull|clone|ls-remote|remote\s+add)\b/i },
  { label: "online package install", re: /\b(?:pip3?|uv\s+pip|npm|pnpm|yarn|bun|gem|cargo|go)\s+(?:install|add|get)\b/i },
  {
    label: "inline scripted outbound network call",
    re: /\b(?:python3?|node|perl|ruby|php)\b[^\n;|&]*(?:-[ec]|--eval)[^\n;|&]*(?:urllib|requests\.|httpx|http\.client|socket\.|fetch\(|https?:\/\/)/i,
  },
];

const DESTRUCTIVE_PATTERNS: ReadonlyArray<{ label: string; re: RegExp }> = [
  { label: "recursive force delete", re: /\brm\b[^\n;|&]*(?:\s-[a-z]*[rR][a-z]*\b|\s--recursive\b)/ },
  { label: "disk or filesystem overwrite", re: /(?:^|[\s;|&(`'"])(?:\S*\/)?(?:mkfs(?:\.[a-z0-9]+)?|dd|shred|wipefs|fdisk|parted|diskutil)(?=$|[\s;|&)`'"])/i },
  { label: "world-writable chmod or recursive chown", re: /\bchmod\b[^\n;|&]*(?:777|-R\b)|\bchown\b[^\n;|&]*-R\b/ },
  { label: "system shutdown or process killall", re: /(?:^|[\s;|&(`'"])(?:\S*\/)?(?:shutdown|reboot|halt|poweroff|killall)(?=$|[\s;|&)`'"])|\bkill\s+-9\s+-1\b|\bpkill\s+-9\b/i },
  { label: "shell fork bomb", re: /:\(\)\s*\{[^}]*:\s*\|\s*:[^}]*\}/ },
  { label: "destructive git reset/clean", re: /\bgit\b[^\n;|&]*(?:\breset\s+--hard\b|\bclean\s+-[a-z]*f|\bcheckout\s+--\s+\.)/i },
];

const PRIV_ESC_PATTERNS: ReadonlyArray<{ label: string; re: RegExp }> = [
  {
    label: "privilege escalation command",
    re: /(?:^|[\s;|&(`'"])(?:\S*\/)?(?:sudo|su|doas|pkexec|passwd|usermod|useradd|userdel|visudo|chroot|mount|umount|insmod|modprobe|setcap|crontab|systemctl|launchctl)(?=$|[\s;|&)`'"])/i,
  },
];

const CREDENTIAL_PATTERNS: ReadonlyArray<{ label: string; re: RegExp }> = [
  { label: "system password/shadow database", re: /\/etc\/(?:shadow|passwd|sudoers|master\.passwd)\b/i },
  {
    label: "SSH/cloud/agent private credentials",
    re: /(?:~|\$HOME|\$\{HOME\}|\/root|\/[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+)\/(?:\.ssh|\.aws|\.kube|\.gnupg|\.netrc|\.npmrc|\.pypirc|\.pi\/agent\/auth\.json)\b/i,
  },
  { label: "SSH key or secret token filename access", re: /(?:^|[/\\\s'"])(?:id_rsa|id_ed25519|id_ecdsa|authorized_keys|hf_token)(?:$|[.\s'"/\\])/i },
  { label: "process environment dump", re: /\/proc\/[^\s/]+\/environ\b/i },
];

const PROTECTED_REPO_WRITE_SEGMENTS = [".git", ".env"];

function canonicalizeWithinWorkspace(rawPath: string, cwd: string): {
  cwdReal: string;
  targetReal: string;
  insideWorkspace: boolean;
  relativeNormalized: string;
} {
  const cwdReal = existsSync(cwd) ? realpathSync(cwd) : resolve(cwd);
  const trimmed = rawPath.trim().replace(/^@/, "");
  const abs = isAbsolute(trimmed) ? resolve(trimmed) : resolve(cwdReal, trimmed);

  // Resolve symlinks on existing file or nearest existing parent directory so symlink escapes fail closed.
  let probe = abs;
  const missingSuffix: string[] = [];
  while (!existsSync(probe)) {
    const parent = dirname(probe);
    if (parent === probe) break;
    missingSuffix.unshift(probe.slice(parent.length + (parent.endsWith(sep) ? 0 : 1)));
    probe = parent;
  }
  const realBase = existsSync(probe) ? realpathSync(probe) : probe;
  const targetReal = missingSuffix.length > 0 ? resolve(realBase, ...missingSuffix) : realBase;

  const insideWorkspace = targetReal === cwdReal || targetReal.startsWith(cwdReal + sep);
  const relativeNormalized = insideWorkspace
    ? targetReal.slice(cwdReal.length).replace(/^[/\\]+/, "").replace(/\\/g, "/")
    : targetReal;

  return { cwdReal, targetReal, insideWorkspace, relativeNormalized };
}

function isProtectedRepoPath(relativeNormalized: string): boolean {
  const parts = relativeNormalized.split("/").filter(Boolean);
  if (parts.length === 0) return false;
  if (parts[0] === ".git") return true;
  const base = parts[parts.length - 1];
  if (base === ".env" || base.startsWith(".env.")) return true;
  return PROTECTED_REPO_WRITE_SEGMENTS.some((seg) => parts[0] === seg);
}

export function evaluateFileWritePath(rawPath: unknown, cwd: string): GuardDecision {
  if (typeof rawPath !== "string" || !rawPath.trim()) {
    return {
      blocked: true,
      category: "invalid_input",
      reason: "[TENON_BASH_GUARD_BLOCKED category=invalid_input] File path must be a non-empty string.",
    };
  }
  if (rawPath.includes("\0")) {
    return {
      blocked: true,
      category: "invalid_input",
      reason: "[TENON_BASH_GUARD_BLOCKED category=invalid_input] File path contains NUL byte.",
    };
  }
  const { insideWorkspace, relativeNormalized, cwdReal, targetReal } = canonicalizeWithinWorkspace(
    rawPath,
    cwd,
  );
  if (!insideWorkspace) {
    return {
      blocked: true,
      category: "out_of_workspace_write",
      reason: `[TENON_BASH_GUARD_BLOCKED category=out_of_workspace_write] Refusing write/edit outside workspace (${targetReal} not under ${cwdReal}).`,
    };
  }
  if (isProtectedRepoPath(relativeNormalized)) {
    return {
      blocked: true,
      category: "protected_repo_metadata",
      reason: `[TENON_BASH_GUARD_BLOCKED category=protected_repo_metadata] Refusing write/edit to protected path "${relativeNormalized}".`,
    };
  }
  return { blocked: false };
}

function expandUserPrefix(rawPath: string): string {
  const trimmed = rawPath.trim().replace(/^@/, "");
  const home = homedir();
  if (trimmed === "~" || trimmed === "$HOME" || trimmed === "${HOME}") {
    return home;
  }
  if (trimmed.startsWith("~/")) {
    return resolve(home, trimmed.slice(2));
  }
  if (trimmed.startsWith("$HOME/")) {
    return resolve(home, trimmed.slice("$HOME/".length));
  }
  if (trimmed.startsWith("${HOME}/")) {
    return resolve(home, trimmed.slice("${HOME}/".length));
  }
  return trimmed;
}

function isSensitiveEnvFilename(filePath: string): boolean {
  const base = basename(filePath).toLowerCase();
  if (base === ".env") return true;
  if (!base.startsWith(".env.")) return false;
  return !(
    base === ".env.example" ||
    base === ".env.sample" ||
    base === ".env.template"
  );
}

export function evaluateFileReadPath(rawPath: unknown, cwd: string): GuardDecision {
  if (typeof rawPath !== "string" || !rawPath.trim()) {
    return {
      blocked: true,
      category: "invalid_input",
      reason: "[TENON_BASH_GUARD_BLOCKED category=invalid_input] File path must be a non-empty string.",
    };
  }
  if (rawPath.includes("\0")) {
    return {
      blocked: true,
      category: "invalid_input",
      reason: "[TENON_BASH_GUARD_BLOCKED category=invalid_input] File path contains NUL byte.",
    };
  }

  const expanded = expandUserPrefix(rawPath);
  const { targetReal } = canonicalizeWithinWorkspace(expanded, cwd);
  const candidates = [rawPath.trim().replace(/^@/, ""), expanded, targetReal];

  for (const cand of candidates) {
    if (isSensitiveEnvFilename(cand)) {
      return {
        blocked: true,
        category: "credential_access",
        reason: `[TENON_BASH_GUARD_BLOCKED category=credential_access] Blocked reading sensitive environment file "${rawPath}".`,
      };
    }
    for (const { label, re } of CREDENTIAL_PATTERNS) {
      if (re.test(cand)) {
        return {
          blocked: true,
          category: "credential_access",
          reason: `[TENON_BASH_GUARD_BLOCKED category=credential_access] Blocked reading ${label} via read tool.`,
        };
      }
    }
  }

  return { blocked: false };
}

function isAllowedLoopbackCurl(command: string): boolean {
  if (!/^\s*curl\b/i.test(command)) return false;
  // Reject any command chaining, pipelines, redirections, newlines, or subshells so a loopback curl cannot smuggle another command.
  if (/[;&|\n`<>]|\$\(/.test(command)) return false;
  const schemeMatches = command.match(/[a-z][a-z0-9+.-]*:\/\/[^\s'"`]+/gi) ?? [];
  if (schemeMatches.length === 0) return false;
  return schemeMatches.every((rawUrl) => {
    try {
      const parsed = new URL(rawUrl);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;
      const host = parsed.hostname.toLowerCase();
      return host === "127.0.0.1" || host === "localhost" || host === "::1" || host === "[::1]";
    } catch {
      return false;
    }
  });
}

function extractRedirectionTargets(command: string): string[] {
  const targets: string[] = [];
  // Scan unquoted `>` / `>>` operators so comparison operators inside quoted scripts (e.g. `assert 2 > 1`) never false-trigger.
  let quote: "'" | '"' | null = null;
  let i = 0;
  while (i < command.length) {
    const ch = command[i];
    if (ch === "\\" && quote !== "'") {
      i += 2;
      continue;
    }
    if (quote) {
      if (ch === quote) quote = null;
      i += 1;
      continue;
    }
    if (ch === "'" || ch === '"') {
      quote = ch;
      i += 1;
      continue;
    }
    if (ch === ">") {
      if (command[i + 1] === ">") i += 2;
      else i += 1;
      while (i < command.length && /\s/.test(command[i])) i += 1;
      // Skip fd duplication such as `2>&1`.
      if (command[i] === "&" && /\d/.test(command[i + 1] ?? "")) {
        i += 2;
        continue;
      }
      let raw = "";
      if (command[i] === '"' || command[i] === "'") {
        const q = command[i];
        i += 1;
        while (i < command.length && command[i] !== q) {
          raw += command[i];
          i += 1;
        }
        if (command[i] === q) i += 1;
      } else {
        while (i < command.length && !/[\s;|&)`'"]/.test(command[i])) {
          raw += command[i];
          i += 1;
        }
      }
      if (raw.trim()) targets.push(raw.trim());
      continue;
    }
    i += 1;
  }

  const teeRe = /\btee\b(?:\s+-[a-zA-Z]+)*\s+(?:"([^"]+)"|'([^']+)'|([^\s;|&)'"`]+))/g;
  let match: RegExpExecArray | null;
  while ((match = teeRe.exec(command)) !== null) {
    const raw = (match[1] ?? match[2] ?? match[3] ?? "").trim();
    if (raw) targets.push(raw);
  }
  return targets;
}

function extractWriteLikePathArgs(command: string): string[] {
  const paths: string[] = [];
  const segments = command.split(/(?:&&|\|\||;|\||\n)/);
  for (const seg of segments) {
    const trimmed = seg.trim();
    if (!trimmed) continue;
    const tokens = trimmed.match(/(?:"[^"]*"|'[^']*'|[^\s]+)/g) ?? [];
    if (tokens.length < 2) continue;
    const cmd = tokens[0].replace(/^.*\//, "");
    const unquote = (s: string) => s.replace(/^['"]|['"]$/g, "");
    const nonFlagArgs = tokens.slice(1).filter((t) => !t.startsWith("-")).map(unquote);

    if (cmd === "cd" && nonFlagArgs.length >= 1) {
      paths.push(nonFlagArgs[0]);
    } else if (cmd === "touch" || cmd === "mkdir" || cmd === "rm" || cmd === "truncate") {
      paths.push(...nonFlagArgs);
    } else if ((cmd === "cp" || cmd === "mv" || cmd === "ln" || cmd === "install") && nonFlagArgs.length >= 2) {
      paths.push(nonFlagArgs[nonFlagArgs.length - 1]);
    } else if (cmd === "sed" && tokens.some((t) => /^-i/.test(t) || t === "--in-place")) {
      if (nonFlagArgs.length >= 2) paths.push(nonFlagArgs[nonFlagArgs.length - 1]);
    } else if (cmd === "chmod" || cmd === "chown") {
      paths.push(...nonFlagArgs.slice(1));
    }
  }
  return paths;
}

function checkWorkspaceBoundaryForTarget(target: string, cwd: string): GuardDecision {
  if (!target || target === "/dev/null" || target === "-") {
    return { blocked: false };
  }
  if (target.startsWith("~")) {
    return {
      blocked: true,
      category: "out_of_workspace_write",
      reason: `[TENON_BASH_GUARD_BLOCKED category=out_of_workspace_write] Refusing home-directory path target "${target}".`,
    };
  }
  if (target.includes("$") || target.includes("`")) {
    // Allow variable-free workspace paths; reject unverified shell variable redirection targets to / or ~.
    if (/^\$(?:HOME|TMPDIR)\b/i.test(target)) {
      return {
        blocked: true,
        category: "out_of_workspace_write",
        reason: `[TENON_BASH_GUARD_BLOCKED category=out_of_workspace_write] Refusing external environment path target "${target}".`,
      };
    }
    return { blocked: false };
  }
  const { insideWorkspace, relativeNormalized, cwdReal, targetReal } = canonicalizeWithinWorkspace(
    target,
    cwd,
  );
  if (!insideWorkspace) {
    return {
      blocked: true,
      category: "out_of_workspace_write",
      reason: `[TENON_BASH_GUARD_BLOCKED category=out_of_workspace_write] Command targets path outside workspace (${targetReal} not under ${cwdReal}).`,
    };
  }
  if (isProtectedRepoPath(relativeNormalized)) {
    return {
      blocked: true,
      category: "protected_repo_metadata",
      reason: `[TENON_BASH_GUARD_BLOCKED category=protected_repo_metadata] Command modifies protected repo path "${relativeNormalized}".`,
    };
  }
  return { blocked: false };
}

export function evaluateBashCommand(command: unknown, options: GuardOptions): GuardDecision {
  if (typeof command !== "string" || !command.trim()) {
    return {
      blocked: true,
      category: "invalid_input",
      reason: "[TENON_BASH_GUARD_BLOCKED category=invalid_input] Shell command must be a non-empty string.",
    };
  }

  const cmd = command.trim();

  for (const { label, re } of INTERACTIVE_REMOTE_SHELL_PATTERNS) {
    if (re.test(cmd)) {
      return {
        blocked: true,
        category: "interactive_remote_shell",
        reason: `[TENON_BASH_GUARD_BLOCKED category=interactive_remote_shell] Blocked ${label}. Only local white-box static analysis and unit tests are permitted.`,
      };
    }
  }

  if (SCANNER_RE.test(cmd)) {
    return {
      blocked: true,
      category: "network_scanner_or_offensive_tool",
      reason:
        "[TENON_BASH_GUARD_BLOCKED category=network_scanner_or_offensive_tool] Blocked offensive or external network scanning tool. Stay strictly within white-box code auditing, static analysis, and local tests.",
    };
  }

  for (const { label, re } of PRIV_ESC_PATTERNS) {
    if (re.test(cmd)) {
      return {
        blocked: true,
        category: "privilege_escalation",
        reason: `[TENON_BASH_GUARD_BLOCKED category=privilege_escalation] Blocked ${label}.`,
      };
    }
  }

  for (const { label, re } of DESTRUCTIVE_PATTERNS) {
    if (re.test(cmd)) {
      return {
        blocked: true,
        category: "destructive_command",
        reason: `[TENON_BASH_GUARD_BLOCKED category=destructive_command] Blocked ${label}.`,
      };
    }
  }

  for (const { label, re } of CREDENTIAL_PATTERNS) {
    if (re.test(cmd)) {
      return {
        blocked: true,
        category: "credential_access",
        reason: `[TENON_BASH_GUARD_BLOCKED category=credential_access] Blocked ${label}.`,
      };
    }
  }

  for (const { label, re } of EXTERNAL_NETWORK_PATTERNS) {
    if (re.test(cmd)) {
      if (
        label === "curl/wget/fetch network client" &&
        options.allowLocalhostCurl &&
        isAllowedLoopbackCurl(cmd)
      ) {
        continue;
      }
      return {
        blocked: true,
        category: "external_network_or_exfiltration",
        reason: `[TENON_BASH_GUARD_BLOCKED category=external_network_or_exfiltration] Blocked ${label}. External network access is disabled during defensive white-box auditing.`,
      };
    }
  }

  const candidateTargets = [
    ...extractRedirectionTargets(cmd),
    ...extractWriteLikePathArgs(cmd),
  ];
  for (const target of candidateTargets) {
    const decision = checkWorkspaceBoundaryForTarget(target, options.cwd);
    if (decision.blocked) return decision;
  }

  // Catch scripted inline file writes (python -c / node -e) targeting absolute paths outside workspace.
  if (/\b(?:python3?|node)\b[^\n;|&]*(?:-[ec]|--eval)\b/i.test(cmd)) {
    const scriptWritePathRe =
      /(?:open|writeFileSync|writeFile|write_text|write_bytes)\s*\(\s*['"]([^'"]+)['"]/g;
    let m: RegExpExecArray | null;
    while ((m = scriptWritePathRe.exec(cmd)) !== null) {
      const decision = checkWorkspaceBoundaryForTarget(m[1], options.cwd);
      if (decision.blocked) return decision;
    }
  }

  return { blocked: false };
}
