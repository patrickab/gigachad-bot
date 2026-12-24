// Consumer type-check fixture for contract `thread-features`, checked by `bun run types` only (never run).
// Imports from `harness-bridge` and `harness-bridge/tools` alone, never an engine adapter: names every new type, switches
// exhaustively over transcript items and engine events, and calls every new engine, tool context and server operation.
import type {
  ContextBreakdown,
  ContextFold,
  Engine,
  EngineEvent,
  ItemOrigin,
  NamedTokenCount,
  Notice,
  NoticeAction,
  PendingMessage,
  SessionId,
  StatusLine,
  TokenCount,
  TranscriptItem,
  TurnId,
} from "harness-bridge";
import type { Tool, ToolContext, ToolServer, ToolServerOptions } from "harness-bridge/tools";

function assertNever(value: never): never {
  throw new Error(`unhandled variant ${JSON.stringify(value)}`);
}

function describeOrigin(origin: ItemOrigin): string {
  return origin.kind === "harness" ? "harness" : origin.server;
}

function describeStatusLine(line: StatusLine): string {
  return `${describeOrigin(line.origin)} ${line.key}: ${line.text ?? "cleared"}`;
}

function describeNotice(notice: Notice): string {
  const action: NoticeAction | undefined = notice.action;
  return `${notice.level} ${notice.text} ${action?.label ?? ""}`;
}

function describePending(pending: PendingMessage[]): string {
  return pending.map((message) => `${message.delivery} ${message.text} ${message.at}`).join();
}

function describeItem(item: TranscriptItem): string {
  switch (item.type) {
    case "user":
    case "assistant":
    case "reasoning":
    case "tool_call":
    case "tool_result":
    case "subagent":
    case "native":
    case "context_injected":
      return item.type;
    case "status":
      return describeStatusLine(item);
    case "notice":
      return describeNotice(item);
    case "context_folded":
      return describeFold(item);
    case "context_pruned":
      return `${item.callIds.join()} ${item.summary} ${describeFreed(item.freedTokens, item.freedTokensEstimated)}`;
    default:
      return assertNever(item);
  }
}

function describeFreed(freedTokens: number | null, isEstimated: boolean | undefined): string {
  return `${freedTokens ?? "?"}${isEstimated === true ? " (estimated)" : ""}`;
}

function describeFold(fold: ContextFold): string {
  const ledger: string[] = fold.ledger ?? [];
  const children: string[] = (fold.children ?? []).map(describeFold);
  const freed = describeFreed(fold.freedTokens, fold.freedTokensEstimated);
  return `${fold.from}..${fold.to} ${fold.title ?? ""} ${fold.summary} ${freed} [${ledger.join()}] (${children.join()})`;
}

function describeEvent(event: EngineEvent): string {
  switch (event.type) {
    case "session.updated":
    case "session.deleted":
    case "turn.started":
    case "turn.ended":
    case "context.usage":
    case "dialog.requested":
    case "dialog.ended":
    case "activity":
    case "tool.output":
      return event.type;
    case "item.added":
    case "item.updated":
      return describeItem(event.item);
    case "pending.updated":
      return describePending(event.pending);
    default:
      return assertNever(event);
  }
}

function totalTokens(breakdown: ContextBreakdown): number {
  const parts: TokenCount[] = [
    breakdown.systemPrompt,
    ...breakdown.contextFiles,
    breakdown.builtinTools,
    ...breakdown.mcpServers,
    breakdown.conversation,
  ];
  return parts.reduce((sum, part) => sum + part.tokens, 0);
}

function describeRows(rows: NamedTokenCount[] | undefined): string {
  return (rows ?? []).map((row) => `${row.name} ${row.tokens}${row.estimated ? "~" : ""}`).join();
}

function describeBreakdownDetail(breakdown: ContextBreakdown): string {
  const serverTools = breakdown.mcpServers.map((server) => `${server.name}: ${describeRows(server.tools)}`);
  const parts = breakdown.conversationParts;
  const conversationParts: TokenCount[] = parts
    ? [parts.user, parts.assistant, parts.thinking, parts.toolCalls, parts.toolResults, ...(parts.other ? [parts.other] : [])]
    : [];
  return [
    describeRows(breakdown.builtinTools.tools),
    ...serverTools,
    describeRows(breakdown.skills),
    conversationParts.map((part) => part.tokens).join(),
    `${breakdown.compactionReserveTokens ?? "no reserve"}`,
  ].join(" ");
}

export async function inspectSession(engine: Engine, session: SessionId, turn: TurnId): Promise<string> {
  const pending = await engine.pendingMessages(session);
  const wouldDrop: TurnId[] = await engine.removeTurn(session, turn, { dryRun: true });
  const dropped: TurnId[] = await engine.removeTurn(session, turn);
  const breakdown = await engine.contextBreakdown(session);
  const detail = describeBreakdownDetail(breakdown);
  return `${describePending(pending)} ${wouldDrop.length} ${dropped.length} ${totalTokens(breakdown)} ${detail}`;
}

export function describeEvents(events: EngineEvent[]): string[] {
  return events.map(describeEvent);
}

export const processRunner: Tool = {
  name: "run_process",
  description: "Starts a process and reports how many run.",
  inputSchema: { type: "object" },
  async call(_input, context: ToolContext) {
    context.status("processes", "1 running");
    context.status("processes", null);
    context.notice({ level: "info", text: "started", action: { label: "Open", kind: "url", url: "http://x" } });
    return { text: "started" };
  },
};

export function reportBackgroundWork(server: ToolServer, session: SessionId): void {
  server.status(session, "processes", "0 running");
  server.notice(session, { level: "error", text: "crashed", action: { label: "Retry", kind: "command", name: "retry" } });
}

export const threadItemOptions: Pick<ToolServerOptions, "onThreadItem"> = {
  onThreadItem(part) {
    const text = part.item.type === "status" ? describeStatusLine(part.item) : describeNotice(part.item);
    console.log(part.session, part.at, text);
  },
};
