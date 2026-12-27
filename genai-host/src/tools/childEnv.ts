/**
 * What a tool process or genai-host's `pi --version` is started with: its environment, an allowlist over genai-host's own,
 * and the systemd scope that lets it outlive genai-host. A browser's scope also lies in the slice that limits all browsers together.
 *
 * - Consumes: genai-host's environment, extra names from the caller
 * - Provides: `childEnv`, `canUseUserScope`, `inUserScope`, `inBrowserScope`
 */

/**
 * Exact variable names a child may inherit. Provider keys and backend secrets are not among them, nor is
 * `DBUS_SESSION_BUS_ADDRESS`: with it Chrome moves itself out of its limited scope (`inBrowserScope`).
 */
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

/** The allowlisted environment a child gets. Pi's own update check is off. */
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

/** Whether a command can get a systemd user scope: a preview's genai-host has no XDG_RUNTIME_DIR to reach the user manager. */
export function canUseUserScope(env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): boolean {
  return systemdRun !== null && Boolean(env.XDG_RUNTIME_DIR);
}

/**
 * `command` in a systemd user scope of its own, so that a restart of genai-host's service leaves it running. The command
 * as it is where none can be had (`canUseUserScope`), as `systemd-run` would fail there instead of running it; genai-host
 * then ends what it started at its own shutdown (host.ts).
 */
export function inUserScope(command: string[], env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): string[] {
  if (!canUseUserScope(env, systemdRun)) return command;
  return [systemdRun!, "--user", "--scope", "--quiet", "--collect", ...command];
}

/**
 * The agent factory limits this slice, all browsers together, by a CPU quota. genai-host imports
 * no factory code: the options must match `BROWSER_SLICE` and `browserScope` in `packages/agent-factory/src/base/`.
 * Without `--expand-environment=no` systemd-run expands `$` in the arguments, altering text an agent types into a page.
 */
const BROWSER_SCOPE_OPTIONS = ["--expand-environment=no", "--slice=factory-browsers.slice", "--property=CPUQuota=200%"];

/** An agent-browser `command` in a user scope as `inUserScope`, limited to 2 cores in the browser slice. */
export function inBrowserScope(command: string[], env: NodeJS.ProcessEnv = process.env, systemdRun = Bun.which("systemd-run")): string[] {
  if (!canUseUserScope(env, systemdRun)) return command;
  return inUserScope([...BROWSER_SCOPE_OPTIONS, "--", ...command], env, systemdRun);
}
