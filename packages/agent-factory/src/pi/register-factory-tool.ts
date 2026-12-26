/**
 * Registers the `factory` tool in a Pi session: `actions/factory-call.ts` makes its calls, `cards-tui.ts` draws its results.
 * - Its own module, apart from `actions/factory-call.ts`: the card renderer loads Pi's libraries, which every tool call of an engine
 *   thread and every task runner would pay for. Only a module that registers the tool in Pi may import it
 *   (`index.ts`); `no-core-import.test.ts` checks that neither of those processes loads it
 * - Name, description and schema come from the CLI child (`--tool-spec`, built by `factory-tool.ts`)
 * - Sequential: one call at a time. Every failure is an `isError` result without details
 * - A call passes the session's id as `origin`: `tasks.start` and `waves.start` record it, notifications go there
 */
import type { ExtensionAPI, ToolExposure } from "@earendil-works/pi-coding-agent";
import { AGENT_ROLE_ENV } from "../agents/agent-roles.ts";
import { agentChildEnv } from "../actions/agent-values.ts";
import { factoryToolRenderers, type CardSwitch } from "./cards-tui.ts";
import type { ScoutTracker } from "../actions/scout-tool.ts";
import { callFactoryToolChild, cliJsonSync, FACTORY_TOOL_NAME, factoryView, isTaskSession, toolError, toolFailureLine, toolRole, toolText } from "../actions/factory-call.ts";

/** `view`: the session's card switch (`registerCardRenderers`), shared with the notices.
 * `exposure`: a supervisor session passes `hidden` until the user asks for the factory; re-register to change. */
export function registerFactoryTool(
  pi: ExtensionAPI,
  scouts?: ScoutTracker,
  view: CardSwitch = { agentText: false },
  exposure: ToolExposure = "direct",
): void {
  // An assigned role is known at registration (the session registers again once it holds a task); a session that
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
