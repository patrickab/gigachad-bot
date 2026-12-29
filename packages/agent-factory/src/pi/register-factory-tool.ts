/**
 * Registers the `factory` tool in a Pi session: `actions/factory-call.ts` makes its calls, `cards-tui.ts` draws its results.
 * - Its own module, apart from `actions/factory-call.ts`: the card renderer loads Pi's libraries, which every tool call of an engine
 *   thread and every task runner would pay for. Only a module that registers the tool in Pi may import it
 *   (`index.ts`); `no-core-import.test.ts` checks that neither of those processes loads it
 * - Description and schema come from the CLI child (`--tool-spec`, built by `factory-tool.ts`), run only when the tool is
 *   offered: a hidden one, which Pi shows to no model and lets nobody call, is registered for its renderers alone and has
 *   a stand-in for both
 * - Sequential: one call at a time. Every failure is an `isError` result without details
 * - A call passes the session's id as `origin`: `tasks.start` and `waves.start` record it, notifications go there
 */
import type { ExtensionAPI, ToolExposure } from "@earendil-works/pi-coding-agent";
import { factoryToolRenderers, type CardSwitch } from "./cards-tui.ts";
import type { ScoutTracker } from "../actions/spawn-subagent-tool.ts";
import { callFactoryToolChild, cliJsonSync, FACTORY_TOOL_NAME, factoryView, isTaskSession, toolError, toolFailureLine, toolRole, toolText } from "../actions/factory-call.ts";
import { AGENT_VALUE, agentChildEnv } from "../base/agent-values.ts";

type FactoryToolSpec = { description: string; parameters: object };

const HIDDEN_SPEC: FactoryToolSpec = { description: "Joins the session once the user asks for the factory", parameters: { type: "object", properties: {} } };

/** What the `factory` tool offers the session's role. */
function offeredSpec(): FactoryToolSpec {
  // An assigned role is known at registration (the session registers again once it holds a task); a session that
  // gets its task later is checked per call.
  const role = toolRole([]);
  return cliJsonSync<FactoryToolSpec>(["--tool-spec"], { ...agentChildEnv(), [AGENT_VALUE.agentRole]: role });
}

/** `scouts`: the tracker that starts a supervisor's scouts. `view`: the session's card switch (`registerCardRenderers`), shared with the notices.
 * `exposure`: a supervisor session passes `hidden` until the user asks for the factory; re-register to change. */
export function registerFactoryTool(
  pi: ExtensionAPI,
  scouts: Pick<ScoutTracker, "call">,
  view: CardSwitch,
  exposure: ToolExposure = "direct",
): void {
  const { description, parameters } = exposure === "hidden" ? HIDDEN_SPEC : offeredSpec();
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
        if (action === "scouts.start" && !isTaskSession(ctx.sessionManager.getBranch())) {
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
