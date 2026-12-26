/** Records the failed tool calls of a Pi session in the factory's failure log (`agents/tool-failures.ts`). */
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { recordToolFailure } from "../agents/tool-failures.ts";

/** Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is recorded). */
export function recordToolFailures(
  pi: ExtensionAPI,
  attribute: (ctx: ExtensionContext) => Promise<{ role: string; plan: string | null } | null>,
): void {
  const argsByCall = new Map<string, unknown>();
  pi.on("tool_execution_start", (event) => {
    argsByCall.set(event.toolCallId, event.args);
  });
  pi.on("tool_execution_end", async (event, ctx) => {
    const args = argsByCall.get(event.toolCallId);
    argsByCall.delete(event.toolCallId);
    if (!event.isError) return;
    await recordToolFailure({ tool: event.toolName, args, result: event.result, agent: ctx.sessionManager.getSessionId() }, () => attribute(ctx));
  });
}
