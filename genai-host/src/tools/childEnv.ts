// The environment and the systemd scope that genai-host starts tool processes and browsers with.
import { BROWSER_SCOPE_OPTIONS } from "machine-settings/browser-scope";

// Never add provider keys or backend secrets, nor DBUS_SESSION_BUS_ADDRESS: with it Chrome leaves its limited scope.
const CHILD_ENV_NAMES = new Set([
  "HOME",
  "USER",
  "LOGNAME",
  "SHELL",
  "PATH",
  "LANG",
  "LANGUAGE",
  "TERM",
  "COLORTERM",
  "TZ",
  "TMPDIR",
  "EDITOR",
  "VISUAL",
  "SSH_AUTH_SOCK",
  "HTTP_PROXY",
  "HTTPS_PROXY",
  "NO_PROXY",
  "http_proxy",
  "https_proxy",
  "no_proxy",
  "PI_CODING_AGENT_DIR",
  "PI_CODING_AGENT_SESSION_DIR",
  "PI_PACKAGE_DIR",
  "PI_OFFLINE",
  "PI_TELEMETRY",
  "PI_CACHE_RETENTION",
]);
const CHILD_ENV_PREFIXES = ["LC_", "XDG_"];

export function childEnv(extraNames: string[], env: NodeJS.ProcessEnv = process.env): Record<string, string> {
  const allowed = new Set([...CHILD_ENV_NAMES, ...extraNames]);
  const result: Record<string, string> = {};
  for (const [name, value] of Object.entries(env)) {
    if (value === undefined) continue;
    if (allowed.has(name) || CHILD_ENV_PREFIXES.some((prefix) => name.startsWith(prefix))) result[name] = value;
  }
  result.PI_SKIP_VERSION_CHECK = "1";
  return result;
}

export function canUseUserScope(env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): boolean {
  return systemdRun !== null && Boolean(env.XDG_RUNTIME_DIR);
}

/** `command` in a systemd user scope, so that it survives a restart of genai-host; unchanged where no scope can be had. */
export function inUserScope(command: string[], env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): string[] {
  if (!canUseUserScope(env, systemdRun)) return command;
  return [systemdRun!, "--user", "--scope", "--quiet", "--collect", ...command];
}

/** As `inUserScope`, in the slice of all agents' browsers and with the CPU limit of one browser. */
export function inBrowserScope(command: string[], env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): string[] {
  if (!canUseUserScope(env, systemdRun)) return command;
  return inUserScope([...BROWSER_SCOPE_OPTIONS, "--", ...command], env, systemdRun);
}
