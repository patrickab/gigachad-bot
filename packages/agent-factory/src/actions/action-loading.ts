/**
 * The one list of the namespace modules (`action.ts`), each loaded only when needed, and `callAction`, which loads the
 * namespace of the action it runs and no other: a read in a fresh process (`cli.ts --call`) pays for its own modules.
 * The whole table, `ACTIONS`, is built from the same list by `namespaces.ts`.
 * - The list's order (settings, tasks, waves first, then sorted) is the order of the action list, of the `factory`
 *   tool's description and of the notices
 * - An action whose first name segment stands in no entry's `prefixes` is unknown to `callAction`: `core.test.ts` fails
 * - Params are checked once, with the action's pi-schema validator compiled on its first call. A null param counts as
 *   absent; a required `repo` left out is the call's `cwd`; an unknown key is refused with the action's valid fields, so
 *   a caller corrects its call instead of guessing again
 * - help and notices need every namespace: they load `namespaces.ts` when they run
 * - Runners an action starts get the caller's `env` (default `process.env`): the host passes one without its secrets
 */
import { compile, type Validator } from "harness-bridge/schema";
import { MemoryStoreError } from "memory-store";
import type { AnyAction } from "./action.ts";
import { checked, errorText, FACTORY_ERROR_CODES, FactoryError, isRecord, oneLine, type FactoryErrorCode } from "../base/util.ts";
import type { MessageSender } from "../wave/wave-task-steps.ts";

/** `prefixes`: the first name segments of the namespace's actions. */
export const NAMESPACE_LOADERS = [
  { prefixes: ["settings", "models", "repos", "branches", "config"], load: async () => (await import("./actions-settings.ts")).SETTINGS },
  { prefixes: ["tasks"], load: async () => (await import("./actions-tasks.ts")).TASKS },
  { prefixes: ["waves"], load: async () => (await import("./actions-waves.ts")).WAVES },
  { prefixes: ["brainstorm"], load: async () => (await import("./actions-brainstorm.ts")).BRAINSTORM },
  { prefixes: ["contexts"], load: async () => (await import("./actions-contexts.ts")).CONTEXTS },
  { prefixes: ["contracts"], load: async () => (await import("./actions-contracts.ts")).CONTRACTS },
  { prefixes: ["decisions"], load: async () => (await import("./actions-decisions.ts")).DECISIONS },
  { prefixes: ["explainers"], load: async () => (await import("./actions-explainers.ts")).EXPLAINERS },
  { prefixes: ["figures"], load: async () => (await import("./actions-figures.ts")).FIGURES },
  { prefixes: ["gates"], load: async () => (await import("./actions-gates.ts")).GATES },
  { prefixes: ["grants"], load: async () => (await import("./actions-grants.ts")).GRANTS },
  { prefixes: ["graph"], load: async () => (await import("./actions-graph.ts")).GRAPH },
  { prefixes: ["help"], load: async () => (await import("./actions-help.ts")).HELP },
  { prefixes: ["insights"], load: async () => (await import("./actions-insights.ts")).INSIGHTS },
  { prefixes: ["map"], load: async () => (await import("./actions-map.ts")).MAP },
  { prefixes: ["notices"], load: async () => (await import("./actions-notices.ts")).NOTICES },
  { prefixes: ["planner"], load: async () => (await import("./actions-planner.ts")).PLANNER },
  { prefixes: ["plans", "points"], load: async () => (await import("./actions-plans.ts")).PLANS },
  { prefixes: ["release"], load: async () => (await import("./actions-release.ts")).RELEASE },
  { prefixes: ["reviews"], load: async () => (await import("./actions-reviews.ts")).REVIEWS },
  { prefixes: ["scouts"], load: async () => (await import("./actions-scouts.ts")).SCOUTS },
  { prefixes: ["workspaces"], load: async () => (await import("./actions-workspaces.ts")).WORKSPACES },
] as const;

/** The action `name`, loading its namespace only; undefined for a name that is none. */
export async function loadAction(name: string): Promise<AnyAction | undefined> {
  const [prefix] = name.split(".");
  const loader = NAMESPACE_LOADERS.find(({ prefixes }) => (prefixes as readonly string[]).includes(prefix));
  if (loader === undefined) return undefined;
  const actions: Record<string, AnyAction> = (await loader.load()).actions;
  return Object.hasOwn(actions, name) ? actions[name] : undefined;
}

/**
 * `cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the
 * environment of every runner the action starts (default `process.env`). `origin`: the calling Pi session's id
 * (`tasks.start` and `waves.start` record it); the CLI gives none. `sender`: who a message to a task is from, the
 * supervisor unless the orchestrator's `factory` tool calls.
 */
export interface CallOptions {
  cwd?: string;
  signal?: AbortSignal;
  env?: Record<string, string>;
  origin?: string;
  sender?: MessageSender;
}

const validators = new Map<string, Validator>();

/** The params with null keys dropped and the default `repo`, checked by the action's schema. */
function checkParams(name: string, { params: schema }: AnyAction, raw: unknown, cwd: string | undefined): Record<string, unknown> {
  if (raw !== undefined && raw !== null && !isRecord(raw)) throw new FactoryError("invalid", `${name} needs its params as an object`);
  const given = Object.fromEntries(Object.entries(raw ?? {}).filter(([, value]) => value !== undefined && value !== null));
  const unknownKeys = Object.keys(given).filter((key) => !Object.hasOwn(schema.properties, key));
  if (unknownKeys.length > 0) {
    const validFields = Object.keys(schema.properties).join(", ") || "none";
    throw new FactoryError("invalid", `${name}: unknown field ${unknownKeys.join(", ")}; valid fields: ${validFields}`);
  }
  if (given.repo === undefined && schema.required?.includes("repo") && cwd !== undefined) given.repo = cwd;
  let validator = validators.get(name);
  if (validator === undefined) {
    validator = compile(schema);
    validators.set(name, validator);
  }
  return checked(validator, given, name) as Record<string, unknown>;
}

function isFactoryErrorCode(code: string): code is FactoryErrorCode {
  return (FACTORY_ERROR_CODES as readonly string[]).includes(code);
}

/** Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`. */
export async function callAction(name: string, params: unknown, options: CallOptions = {}): Promise<unknown> {
  const { cwd, signal, env, origin, sender = "supervisor" } = options;
  const action = await loadAction(name);
  if (action === undefined) throw new FactoryError("invalid", `unknown action "${name}"`);
  const checkedParams = checkParams(name, action, params, cwd);
  try {
    return await action.run(checkedParams, { cwd, signal, env, origin, sender });
  } catch (error) {
    if (error instanceof FactoryError) throw error;
    if (error instanceof MemoryStoreError) throw new FactoryError(isFactoryErrorCode(error.code) ? error.code : "failed", error.message);
    throw new FactoryError("failed", oneLine(errorText(error)));
  }
}
