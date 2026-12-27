// Operation group of context usage: `contextUsage` and `contextBreakdown` of a session (capability `contextUsage`).
// - Used tokens are the session's conversation's (`Conversation.contextTokens`: the last counting assistant usage,
//   0 before any turn and after a compaction), live while its Pi process runs, else read from its file; the window is
//   the `contextWindow` Pi lists for the session's current model, `null` for a model Pi does not list
// - `context.usage` is announced from each live session's Pi events whenever its used tokens differ from those last
//   announced for that process (the value at its start counts as announced)
// - Breakdown: the mapping both adapters share (`src/contextBreakdown.ts`) over the session's stored `AgentDefinition`
//   (never the resolved launch definition, which keeps no context file paths or skill names; each context file read
//   now as its `<project_instructions>` block, `definition.ts`), the latest context-usage widget and the transcript
// - Context-usage widget: Pi's context-usage extension sends it as a fire-and-forget `extension_ui_request`
//   `setWidget` with key `context_usage`; it is never in the session file. The service keeps the latest one per
//   session (a cleared or malformed one reads as no report) together with the turn the conversation was in when it
//   arrived; its conversation numbers count only while that turn is still the conversation's latest, so a new turn (by
//   the service or a terminal Pi) or a rewind that removes the turn drops them until the extension reports again. What it
//   says of the prompt (system prompt, context files, tools, skills) holds on for as long as the session's setup is the one
//   it was measured with. Kept in the service's memory only: a service restart forgets it, and the breakdown is estimated until the next widget
// - A session without a stored setup (started in a terminal) has its parts named by the widget alone; with no widget
//   either, all its tokens are `conversation`
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `CONTEXT_USAGE_METHODS`.
import type { AgentDefinition, ContextBreakdown, ContextUsage, Json, SessionId, TurnId } from "harness-bridge";

import {
  breakdownOf,
  withoutConversation,
  CONTEXT_USAGE_WIDGET_KEY,
  readPiContextUsage,
  type PiContextReport,
  type SizedDefinition,
} from "../../contextBreakdown";
import { isAllowedByLimit, labelledContextBlock } from "../definition";
import type { PiRecord } from "../piProcess";
import { CONTEXT_USAGE_METHODS, OPERATIONS } from "../wire/operations";
import type { LiveSession } from "./liveSession";
import type { GroupContext, OperationGroup } from "./sessionMethods";

/** A widget's report, the conversation's latest turn (`undefined` before any) and the session's setup when it arrived. */
type ReceivedReport = { report: PiContextReport | null; turn: TurnId | undefined; setup: Promise<string | null> };

const NO_DEFINITION: SizedDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

const contextUsageGroup: OperationGroup = {
  ...OPERATIONS.contextUsage,
  register: (context) => {
    const { service, sessions } = context;
    const receivedReports = new Map<SessionId, ReceivedReport>();
    service.registerMethod(CONTEXT_USAGE_METHODS.contextUsage, (input) => contextUsageOf(context, input.id));
    service.registerMethod(CONTEXT_USAGE_METHODS.contextBreakdown, (input) =>
      contextBreakdownOf(context, input.id, receivedReports.get(input.id)),
    );
    sessions.onSessionDeleted((id) => receivedReports.delete(id));
    sessions.onLiveSessionStarted((live) => {
      let announcedTokens = live.conversation.contextTokens();
      live.observe(async (event) => {
        if (isContextUsageWidget(event)) {
          const { report, turn } = reportOf(live, event);
          const setup = sessions.setupOf(live.id).then(setupKey, () => null);
          receivedReports.set(live.id, { report, turn, setup });
        }
        const usedTokens = live.conversation.contextTokens();
        if (usedTokens === announcedTokens) return;
        announcedTokens = usedTokens;
        const usage = { usedTokens, windowTokens: await windowTokensOf(context, live.id) };
        service.appendEvent({ type: "context.usage", session: live.id, at: new Date().toISOString(), usage });
      });
    });
  },
};

export default contextUsageGroup;

async function contextUsageOf(context: GroupContext, id: SessionId): Promise<ContextUsage> {
  const conversation = await context.sessions.conversationOf(id);
  return { usedTokens: conversation.contextTokens(), windowTokens: await windowTokensOf(context, id) };
}

async function contextBreakdownOf(
  context: GroupContext,
  id: SessionId,
  received: ReceivedReport | undefined,
): Promise<ContextBreakdown> {
  const conversation = await context.sessions.conversationOf(id);
  const usage = { usedTokens: conversation.contextTokens(), windowTokens: await windowTokensOf(context, id) };
  const setup = await context.sessions.setupOf(id);
  const report = received === undefined ? null : await countingReport(received, conversation.turnInProgress(), setupKey(setup));
  const definition = setup === undefined ? undefined : await sizedDefinitionOf(setup);
  return (
    breakdownOf(usage, definition, report, conversation.items) ??
    breakdownOf(usage, NO_DEFINITION, null, conversation.items)
  );
}

/** What of a report still holds in the conversation's latest `turn` under the session's `setup`. */
async function countingReport(
  { report, ...measured }: ReceivedReport,
  turn: TurnId | undefined,
  setup: string,
): Promise<PiContextReport | null> {
  if (report === null || measured.turn === turn) return report;
  return (await measured.setup) === setup ? withoutConversation(report) : null;
}

function setupKey(setup: AgentDefinition | undefined): string {
  return JSON.stringify(setup ?? null);
}

/** The context window of the session's current model as Pi lists it; `null` when Pi lists no such model. */
async function windowTokensOf(context: GroupContext, id: SessionId): Promise<number | null> {
  const [{ model }, models] = await Promise.all([context.sessions.getSession(id), context.models.list()]);
  return models.find((candidate) => candidate.id === model)?.contextWindow ?? null;
}

async function sizedDefinitionOf(agent: AgentDefinition): Promise<SizedDefinition> {
  const blocks = await Promise.all(agent.contextFiles.map((file) => labelledContextBlock(file.path)));
  const contextFiles = agent.contextFiles.map((file, index) => ({ path: file.path, block: blocks[index]! }));
  const tools = agent.tools.filter((tool) => isAllowedByLimit(tool, agent.toolLimit));
  return { ...agent, tools, contextFiles };
}

function isContextUsageWidget(event: PiRecord): boolean {
  const isSetWidget = event.type === "extension_ui_request" && event.method === "setWidget";
  return isSetWidget && event.widgetKey === CONTEXT_USAGE_WIDGET_KEY;
}

function reportOf(live: LiveSession, widget: PiRecord): Omit<ReceivedReport, "setup"> {
  const lines = (widget.widgetLines ?? null) as Json;
  return { report: readPiContextUsage({ lines }), turn: live.conversation.turnInProgress() };
}
