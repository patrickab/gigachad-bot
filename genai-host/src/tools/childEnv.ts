/**
 * The environment a tool process or genai-host's `pi --version` inherits: an allowlist over genai-host's own environment.
 *
 * - Consumes: genai-host's environment, extra names from the caller
 * - Provides: `childEnv`
 */

/** Exact variable names a child may inherit. Provider keys and backend secrets are not among them. */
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
