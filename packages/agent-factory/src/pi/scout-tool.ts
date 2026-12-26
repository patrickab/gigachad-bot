/** Registers the `scout` tool (`actions/scout-tool.ts`) in a supervisor's Pi session. */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { toolError, toolFailureLine, toolText } from "../actions/factory-call.ts";
import { SCOUT_TOOL_DESCRIPTION, SCOUT_TOOL_NAME, scoutStartSchema, type ScoutTracker } from "../actions/scout-tool.ts";

export function registerScoutTool(pi: ExtensionAPI, tracker: ScoutTracker): void {
  pi.registerTool({
    name: SCOUT_TOOL_NAME,
    label: "Scout",
    description: SCOUT_TOOL_DESCRIPTION,
    promptSnippet: "Ask a read-only scout about the code; wait for its report or let it follow",
    parameters: scoutStartSchema(),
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
