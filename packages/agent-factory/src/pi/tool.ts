/**
 * The `factory` tool in Pi: every core action for an agent, one tool call per action. Its name, description, schema
 * and answer come from the CLI child (`--tool-spec`, built by `factory-tool.ts`).
 * - Sequential: one call at a time. Every failure is an `isError` result without details
 * - It offers the actions the caller's role declares (`toolRole`; the child lists them)
 * - A call passes the session's id as `origin`: `tasks.start` and `waves.start` record it, notifications go there
 * - Every call runs in a child, `bun <root>/src/cli.ts <action> - --tool` (`runCliChild` in `base/release-call.ts`), from
 *   the factory root this module was loaded from: a session stays on its release, only a starting action goes on into
 *   the release its start runs on (`startInRelease`). In a checkout the child loads the code as it is on disk
 * - `factoryCall`: the plugin's own action calls through the same spawn (`--call`: no role check, no view), so no
 *   module under `src/pi/` runs an action in process
 */
import type { ExtensionAPI, ToolExposure } from "@earendil-works/pi-coding-agent";
import { join } from "node:path";
import { factoryToolError } from "../views/agent-view.ts";
import type { FactoryCard } from "../base/card.ts";
import { TASK_SESSION_ENV } from "../task/session-inbox.ts";
import type { ToolRole } from "../agents/agent-roles.ts";
import { AGENT_ROLE_ENV } from "../agents/agent-roles.ts";
import type { ActionName, ActionResult } from "../core.ts";
import { callCli, CLI_ENTRY, runCliChild } from "../base/release-call.ts";
import { ownFactoryRoot } from "../base/settings.ts";
import { FactoryError } from "../base/util.ts";
import { agentChildEnv, agentValue } from "./agent-values.ts";
import { onPath } from "../base/spawn.ts";
import type { ScoutTracker } from "./scout-tool.ts";
import { factoryToolRenderers, type CardSwitch } from "./cards-tui.ts";

/** A Pi tool's text result, and its error form. */
export const toolText = (text: string, details: unknown = undefined) => ({ content: [{ type: "text" as const, text }], details });
export const toolError = (text: string) => ({ ...toolText(text), isError: true });

export const FACTORY_TOOL_NAME = "factory";

const STDERR_TAIL_CHARS = 500;

/** A failed call the child answered; its message is already the agent's line. */
class ToolCallFailure extends Error {}

/** The agent's line for a failure of a factory tool call. */
export const toolFailureLine = (error: unknown) => (error instanceof ToolCallFailure ? error.message : factoryToolError(error));

export type FactoryToolCall = { params: Record<string, unknown>; role: ToolRole; cwd: string; origin: string; signal?: AbortSignal };

/** Runs one factory tool call (`{action, ...}`) in the own CLI; its failure throws a `ToolCallFailure`, a CLI that cannot run a `FactoryError`. */
export async function callFactoryToolChild(call: FactoryToolCall): Promise<{ text: string; result: unknown; card: FactoryCard }> {
  const { action, ...params } = call.params;
  const env = { ...agentChildEnv(), PI_SESSION_ID: call.origin, [AGENT_ROLE_ENV]: call.role };
  const answer = (await runCliChild(ownFactoryRoot, String(action), "--tool", params, { cwd: call.cwd, env, signal: call.signal })) as { text: string; result: unknown; card: FactoryCard } | { error: string };
  if ("error" in answer) throw new ToolCallFailure(answer.error);
  return answer;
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

/** The caller's role: the assigned one in a factory pi, else coder in a session holding a task, else the supervisor. */
export function toolRole(branch: Iterable<{ type: string }>): ToolRole {
  const assignedRole = agentValue(AGENT_ROLE_ENV);
  if (assignedRole !== undefined) return assignedRole as ToolRole;
  return isTaskSession(branch) ? "coder" : "supervisor";
}

/** `view`: the session's card switch (`registerCardRenderers`), shared with the notices.
 * `exposure`: a supervisor session passes `hidden` until the user asks for the factory; re-register to change. */
export function registerFactoryTool(
  pi: ExtensionAPI,
  scouts?: ScoutTracker,
  view: CardSwitch = { agentText: false },
  exposure: ToolExposure = "direct",
): void {
  // An assigned role is known at registration (a factory pi registers again at each session start); a session that
  // gets its task later is checked per call.
  const role = toolRole([]);
  const { description, parameters } = cliJsonSync<{ description: string; parameters: object }>(["--tool-spec"], { ...agentChildEnv(), [AGENT_ROLE_ENV]: role });
  pi.registerTool({
    name: FACTORY_TOOL_NAME,
    label: "Factory",
    description,
    promptSnippet: "Look up the factory's tasks and waves, and act on them as far as your role allows (help lists the actions)",
    parameters,
    exposure,
    executionMode: "sequential",
    ...factoryToolRenderers(view),
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      try {
        const { action, ...rest } = params as Record<string, unknown>;
        if (scouts !== undefined && action === "scouts.start" && !isTaskSession(ctx.sessionManager.getBranch())) {
          const { text, result } = await scouts.call(rest, signal, ctx);
          return toolText(text, { result, card: (await factoryView("scouts.start", rest, result, ctx.cwd)).card });
        }
        const { text, result, card } = await callFactoryToolChild({
          params: params as Record<string, unknown>,
          role: toolRole(ctx.sessionManager.getBranch()),
          cwd: ctx.cwd,
          // The declaring session of a wave (`waves.start`): Pi's public session id.
          origin: ctx.sessionManager.getSessionId(),
          signal,
        });
        return toolText(text, { result, card });
      } catch (error) {
        return toolError(toolFailureLine(error));
      }
    },
  });
}
