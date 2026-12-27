/** Registers the `scout` tool (`actions/scout-tool.ts`) in a supervisor's Pi session. */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { obj } from "harness-bridge/schema";
import { toolError, toolFailureLine, toolText } from "../actions/factory-call.ts";
import type { ScoutTracker } from "../actions/scout-tool.ts";
import { SPAWN_SUBAGENT_TOOL_DESCRIPTION, SUBAGENT_START_PARAMS } from "../agents/subagents.ts";

export function registerScoutTool(pi: ExtensionAPI, tracker: Pick<ScoutTracker, "call">): void {
  pi.registerTool({
    name: "scout",
    label: "Scout",
    description: SPAWN_SUBAGENT_TOOL_DESCRIPTION,
    promptSnippet: "Ask a read-only scout about the code; wait for its report or let it follow",
    parameters: obj(SUBAGENT_START_PARAMS),
    async execute(_toolCallId, params: unknown, signal, _onUpdate, ctx) {
      try {
        const { text, result } = await tracker.call(params, signal, ctx);
        return toolText(text, result);
      } catch (error) {
        return toolError(toolFailureLine(error));
      }
    },
  });
}
