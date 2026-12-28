// Answers how full a session's context window is and what fills it, and announces every change of its used tokens. The
// breakdown uses what Pi's context-usage extension reported since the service started, and estimates the rest.
import type { AgentDefinition, ContextBreakdown, ContextUsage, SessionId, TurnId } from "harness-bridge";

import {
  breakdownOf,
  withoutConversation,
  CONTEXT_USAGE_WIDGET_KEY,
  readPiContextUsage,
  type PiContextReport,
  type SizedDefinition,
} from "../contextBreakdown";
import { isAllowedByLimit, labelledContextBlock } from "../definition";
import type { PiRecord } from "../piProcess";
import { CONTEXT_USAGE_METHODS, OPERATIONS } from "../wire/operations";
import type { LiveSession } from "./liveSession";
import type { GroupContext, OperationGroup } from "./sessionMethods";

/** A report with the conversation's latest turn and the session's setup when it arrived. */
type ReceivedReport = { report: PiContextReport | null; turn: TurnId | undefined; setup: Promise<string | null> };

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
  return breakdownOf(usage, definition, report, conversation.items);
}

/** What still holds of a report in the latest `turn`: all in its own turn, later its prompt parts while the `setup` is the same. */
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
  return { report: readPiContextUsage(widget.widgetLines), turn: live.conversation.turnInProgress() };
}
