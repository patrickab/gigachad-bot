// The environments and the systemd scopes that genai-host starts commands and browsers with: a command finds the
// variables an agent's shell finds, a browser fewer, and neither a secret.
import { handedOnEnvironment, type Environment } from "harness-bridge/handed-on-environment";
import { BROWSER_SCOPE_OPTIONS } from "machine-settings/browser-scope";

// A dev server started in a terminal would take the address, backend or state of this genai-host for its own,
// or, told by run.sh that its dependencies are synced, skip syncing those of another checkout.
const GENAI_HOST_SETTINGS = new Set([
  "GENAI_HOST_BIND_HOST",
  "GENAI_HOST_PORT",
  "GENAI_HOST_PI_BIN",
  "GENAI_HOST_FOLLOW_COMMITS",
  "GIGACHAD_TOOLS_PORT",
  "GIGACHAD_TOOLS_STATE_DIR",
  "GIGACHAD_BACKEND_URL",
  "GIGACHAD_ENGINE_DIR",
  "GIGACHAD_OWN_THREADS_FILE",
  "GIGACHAD_DEPS_SYNCED",
]);

// Never add provider keys or backend secrets, nor DBUS_SESSION_BUS_ADDRESS: with it Chrome leaves its limited scope.
const BROWSER_ENV_NAMES = new Set([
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
const BROWSER_ENV_PREFIXES = ["LC_", "XDG_"];

/** What a terminal process finds: the variables handed on to agents' shells, without genai-host's own settings. */
export function commandEnvironment(env: Environment = process.env): Environment {
  const handedOn = Object.entries(handedOnEnvironment(env)).filter(([name]) => !GENAI_HOST_SETTINGS.has(name));
  return { ...Object.fromEntries(handedOn), PI_SKIP_VERSION_CHECK: "1" };
}

export function browserEnvironment(env: Environment = process.env): Environment {
  const isForBrowsers = (name: string) =>
    BROWSER_ENV_NAMES.has(name) || BROWSER_ENV_PREFIXES.some((prefix) => name.startsWith(prefix));
  return Object.fromEntries(Object.entries(env).filter(([name]) => isForBrowsers(name)));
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
