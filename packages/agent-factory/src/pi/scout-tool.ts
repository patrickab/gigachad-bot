/** Registers the `scout` tool (`actions/scout-tool.ts`) in a supervisor's Pi session. */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { toolError, toolFailureLine, toolText } from "../actions/factory-call.ts";
import type { ScoutTracker } from "../actions/scout-tool.ts";
import { SCOUT_START_SCHEMA, SCOUT_TOOL_DESCRIPTION, SCOUT_TOOL_NAME } from "../agents/scout-params.ts";

export function registerScoutTool(pi: ExtensionAPI, tracker: Pick<ScoutTracker, "call">): void {
  pi.registerTool({
    name: SCOUT_TOOL_NAME,
    label: "Scout",
    description: SCOUT_TOOL_DESCRIPTION,
    promptSnippet: "Ask a read-only scout about the code; wait for its report or let it follow",
    parameters: SCOUT_START_SCHEMA,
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
