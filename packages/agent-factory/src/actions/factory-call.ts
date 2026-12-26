/**
 * The calls behind the `factory` tool, Pi-free: every core action for an agent, one tool call per action.
 * `pi/register-factory-tool.ts` registers the tool in Pi, `agent-tools.ts` offers it to engine threads.
 * - Loads no value of a Pi library and not `cards-tui.ts`: every tool call of an engine thread and every task runner
 *   loads this module (`no-core-import.test.ts`)
 * - It offers the actions the caller's role declares (`toolRole`; the child lists them)
 * - Every call runs in a child, `bun <root>/src/cli.ts <action> - --tool` (`runCliChild` in `base/release-call.ts`), from
 *   the factory root this module was loaded from: a session stays on its release, only a starting action goes on into
 *   the release its start runs on (`startInRelease`). In a checkout the child loads the code as it is on disk
 * - `factoryCall`: the plugin's own action calls through the same spawn (`--call`: no role check, no view), so no
 *   module under `src/pi/` runs an action in process
 * - The end of a session's tool call is announced in this process (`announceFactoryCallEnd`, `onFactoryCallEnd`): the
 *   notifier of a session without work of its own hears by it of the first
 */
import { join } from "node:path";
import { factoryToolError } from "../views/agent-view.ts";
import type { FactoryCard } from "../base/card.ts";
import { TASK_SESSION_ENV } from "../task/session-inbox.ts";
import type { ToolRole } from "../agents/agent-roles.ts";
import { AGENT_ROLE_ENV } from "../agents/agent-roles.ts";
import type { ActionName, ActionResult } from "./namespaces.ts";
import { callCli, CLI_ENTRY, runCliChild } from "../base/release-call.ts";
import { ownFactoryRoot } from "../base/release-roots.ts";
import { FactoryError } from "../base/util.ts";
import { agentChildEnv, agentValue } from "./agent-values.ts";
import { onPath } from "../base/spawn.ts";

/** A Pi tool's text result, and its error form. */
export const toolText = (text: string, details: unknown = undefined) => ({ content: [{ type: "text" as const, text }], details });
export const toolError = (text: string) => ({ ...toolText(text), isError: true });

export const FACTORY_TOOL_NAME = "factory";

const STDERR_TAIL_CHARS = 500;

/** A failed call the child answered; its message is already the agent's line. */
class ToolCallFailure extends Error {}

/** The agent's line for a failure of a factory tool call. */
export const toolFailureLine = (error: unknown) => (error instanceof ToolCallFailure ? error.message : factoryToolError(error));

const callEndListeners = new Set<(origin: string) => void>();

/** Calls `listener` with the session of every factory tool call that ends in this process, failed ones too; answers how to stop it. */
export function onFactoryCallEnd(listener: (origin: string) => void): () => void {
  callEndListeners.add(listener);
  return () => void callEndListeners.delete(listener);
}

/** Tells the listeners that a factory tool call of the session `origin` ended. */
export function announceFactoryCallEnd(origin: string): void {
  for (const listener of callEndListeners) listener(origin);
}

export type FactoryToolCall = { params: Record<string, unknown>; role: ToolRole; cwd: string; origin: string; signal?: AbortSignal };

/** Runs one factory tool call (`{action, ...}`) in the own CLI; its failure throws a `ToolCallFailure`, a CLI that cannot run a `FactoryError`. */
export async function callFactoryToolChild(call: FactoryToolCall): Promise<{ text: string; result: unknown; card: FactoryCard }> {
  const { action, ...params } = call.params;
  const env = { ...agentChildEnv(), PI_SESSION_ID: call.origin, [AGENT_ROLE_ENV]: call.role };
  try {
    const answer = (await runCliChild(ownFactoryRoot, String(action), "--tool", params, { cwd: call.cwd, env, signal: call.signal })) as { text: string; result: unknown; card: FactoryCard } | { error: string };
    if ("error" in answer) throw new ToolCallFailure(answer.error);
    return answer;
  } finally {
    announceFactoryCallEnd(call.origin);
  }
}

/** The card and the agent's text of `action`'s `result`, rendered by the own CLI (`--view`); throws as `callFactoryToolChild`. */
export async function factoryView(action: string, params: unknown, result: unknown, cwd: string): Promise<{ card: FactoryCard; text: string }> {
  const answer = (await runCliChild(ownFactoryRoot, action, "--view", { params, result }, { cwd, env: agentChildEnv() })) as { card: FactoryCard; text: string } | { error: string };
  if ("error" in answer) throw new ToolCallFailure(answer.error);
  return answer;
}

/** Runs the own CLI with `args` once and answers the JSON it prints: the registration-time reads of the actions' specs. */
export function cliJsonSync<Answer extends object>(args: string[], env: Record<string, string | undefined>): Answer {
  const bun = onPath("bun");
  if (bun === null) throw new FactoryError("failed", "bun is not on PATH: the factory tool reads its actions with it");
  const { stdout, stderr, exitCode } = Bun.spawnSync([bun, join(ownFactoryRoot, CLI_ENTRY), ...args], { env });
  if (exitCode !== 0) throw new FactoryError("failed", `the factory CLI exited ${exitCode}: ${stderr.toString().trim().slice(-STDERR_TAIL_CHARS)}`);
  return JSON.parse(stdout.toString());
}

/** Runs one core action in the own CLI (`--call`); throws the core's `FactoryError`. */
export async function factoryCall<N extends ActionName>(action: N, params: Record<string, unknown>, options: { cwd: string; origin?: string; signal?: AbortSignal }): Promise<ActionResult<N>> {
  // Without an origin the child must not inherit this session's id as one.
  const env = { ...agentChildEnv(), PI_SESSION_ID: options.origin };
  return callCli<ActionResult<N>>(ownFactoryRoot, action, params, { cwd: options.cwd, env, signal: options.signal });
}

/** Whether the tool runs in a factory task's session: Pi started by the runner, or a session branch holding a `factory-task` entry. */
export function isTaskSession(branch: Iterable<{ type: string }>): boolean {
  if (agentValue(TASK_SESSION_ENV) === "1") return true;
  for (const entry of branch) if (entry.type === "custom" && (entry as { customType?: unknown }).customType === "factory-task") return true;
  return false;
}

/** The caller's role: the one the agent values assign, else coder in a session holding a task, else the supervisor. */
export function toolRole(branch: Iterable<{ type: string }>): ToolRole {
  const assignedRole = agentValue(AGENT_ROLE_ENV);
  if (assignedRole !== undefined) return assignedRole as ToolRole;
  return isTaskSession(branch) ? "coder" : "supervisor";
}
