// The allow-list of environment variables that reach agents' shell commands and the factory's detached runners.
// A variable that is not listed is withheld, so a secret added later is withheld too.

import allowList from "./handedOnEnvironment.json" with { type: "json" };

export type Environment = Record<string, string | undefined>;

// The backend's `!` commands read the same file (`src/lib/foundation/process_owner.py`).
const HANDED_ON_NAMES = new Set(allowList.names);
const HANDED_ON_PREFIXES = allowList.prefixes;

// Not `AUTH`: `GIT_AUTHOR_NAME` must pass.
const SECRET_LIKE_NAME = new RegExp(allowList.secretLikeName, "i");

// A `GIT_CONFIG_KEY_<n>` names a git setting, and git fails when `GIT_CONFIG_COUNT` arrives without it.
const GIT_CONFIG_KEY_NAME = new RegExp(allowList.gitConfigKeyName);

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
