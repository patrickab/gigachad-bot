// The allow-list of environment variables that reach agents' shell commands and the factory's detached runners.
// A variable that is not listed is withheld, so a secret added later is withheld too.

export type Environment = Record<string, string | undefined>;

const HANDED_ON_NAMES = new Set(
  `HOME USER LOGNAME SHELL PATH PWD OLDPWD SHLVL LANG LANGUAGE TERM COLORTERM NO_COLOR FORCE_COLOR CI TZ TMPDIR
  EDITOR VISUAL PAGER DISPLAY WAYLAND_DISPLAY DBUS_SESSION_BUS_ADDRESS SSH_AUTH_SOCK GIT_ASKPASS
  HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy AI_AGENT AGENT_FACTORY_CLI MEMORY_STORE_ROOT ZK_ROOT
  BROWSER_PATH OLLAMA_BASE_URL MINERU_SERVER_URL GENAI_HOST_TOKEN_FILE PI_GATEWAY_TOKEN_FILE GIGACHAD_SECRETS_FILE
  JAVA_HOME ANDROID_HOME ANDROID_SDK_ROOT NDK_HOME LD_LIBRARY_PATH LIBRARY_PATH PKG_CONFIG_PATH VIRTUAL_ENV`.split(/\s+/),
);

const HANDED_ON_PREFIXES =
  `LC_ XDG_ FACTORY_ GIGACHAD_ GENAI_HOST_ PI_ REPO_MAP_ GIT_ MISE_ __MISE_ NODE_ BUN_ PYTHON UV_ CARGO_ RUST CUDA_
  AGENT_BROWSER_`.split(/\s+/);

// Not `AUTH`: `GIT_AUTHOR_NAME` must pass.
const SECRET_LIKE_NAME = /KEY|TOKEN|SECRET|PASS|CREDENTIAL|DATABASE_URL|DSN/i;

// A `GIT_CONFIG_KEY_<n>` names a git setting, and git fails when `GIT_CONFIG_COUNT` arrives without it.
const GIT_CONFIG_KEY_NAME = /^GIT_CONFIG_KEY_\d+$/;

/** Whether a variable of this name reaches agents' commands and the factory's runners. */
export function isHandedOn(name: string): boolean {
  if (HANDED_ON_NAMES.has(name) || GIT_CONFIG_KEY_NAME.test(name)) return true;
  const hasHandedOnPrefix = HANDED_ON_PREFIXES.some((prefix) => name.startsWith(prefix));
  return hasHandedOnPrefix && !SECRET_LIKE_NAME.test(name);
}

/** `environment` with only the variables that are handed on. */
export function handedOnEnvironment(environment: Environment): Environment {
  return Object.fromEntries(Object.entries(environment).filter(([name]) => isHandedOn(name)));
}
