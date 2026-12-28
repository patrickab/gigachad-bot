// Consumer type-check fixture, checked by `bun run types` only (never run).
// Imports from the package names `harness-bridge`, `harness-bridge/pi` and `harness-bridge/tools` alone, the way
// agent-factory does, and proves that `connectPi` answers an Engine, that every Engine method is callable with the
// contract's arguments, that the unions narrow exhaustively, that ids are branded, and the shapes of run hooks and tool
// contexts that genai-host and agent-factory do not use themselves.
import {
  EngineError,
  type AgentDefinition,
  type Awaitable,
  type CheckpointId,
  type Engine,
  type EngineEvent,
  type ErrorCode,
  type Capability,
  type ConflictReason,
  type ContextBreakdown,
  type ContextFold,
  type Cursor,
  type DialogAnswer,
  type DialogRequest,
  type HarnessCommand,
  type HarnessId,
  type ImageId,
  type InjectedContext,
  type InjectionOutcome,
  type InjectionSource,
  type InjectResult,
  type ItemOrigin,
  type Json,
  type ModelId,
  type NamedTokenCount,
  type Notice,
  type NoticeAction,
  type PendingMessage,
  type PiExtras,
  type RunEndDecision,
  type RunHooks,
  type SessionId,
  type SessionSummary,
  type StatusLine,
  type ThinkingLevel,
  type TokenCount,
  type ToolCallRequest,
  type ToolDecision,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type UsageDecision,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import type { ThreadItemPart, Tool } from "harness-bridge/tools";

function assertNever(value: never): never {
  throw new Error(`unhandled variant ${JSON.stringify(value)}`);
}

function describeTurnResult(result: TurnResult): string {
  switch (result.status) {
    case "completed":
      return `completed ${JSON.stringify(result.output ?? null)} ${result.usage?.costUsd ?? "no cost"}`;
    case "interrupted":
      return "interrupted";
    case "failed":
      return `${result.reason}: ${result.message}`;
    default:
      return assertNever(result);
  }
}

function describeToolCallRequest(call: ToolCallRequest): string {
  const session: SessionId = call.session;
  const turn: TurnId = call.turn;
  const input: Json = call.input;
  const parentCallId: string | undefined = call.parentCallId;
  const writes = call.writes === "unknown" ? "unknown targets" : call.writes.join();
  return `${session} ${turn} ${call.callId} ${call.name} ${JSON.stringify(input)} ${writes} ${parentCallId ?? "agent"}`;
}

function describeToolDecision(decision: ToolDecision): string {
  switch (decision.allow) {
    case true:
      return "allowed";
    case false:
      return `denied: ${decision.reason}`;
    default:
      return assertNever(decision);
  }
}

function describeRunEndDecision(decision: RunEndDecision): string {
  switch (decision.action) {
    case "done":
    case "stop":
      return decision.action;
    case "continue":
      return `continue with ${decision.message}`;
    default:
      return assertNever(decision);
  }
}

const runHooks: RunHooks = {
  beforeTool: {
    alsoTools: ["read"],
    decide(call): Awaitable<ToolDecision> {
      const decision: ToolDecision =
        call.writes === "unknown" ? { allow: false, reason: describeToolCallRequest(call) } : { allow: true };
      describeToolDecision(decision);
      return decision;
    },
  },
  onRunEnd(run): RunEndDecision {
    describeTurnResult(run.result);
    const decision: RunEndDecision = run.finalText === null ? { action: "stop" } : { action: "done" };
    describeRunEndDecision(decision);
    return decision;
  },
  onUsage({ run, context }): UsageDecision {
    const isOverWindow = context.windowTokens !== null && run.outputTokens > context.windowTokens;
    return isOverWindow ? "stop" : "continue";
  },
};

function describeItem(item: TranscriptItem): string {
  switch (item.type) {
    case "user":
      return item.content.map((part) => (part.type === "text" ? part.text : part.image.id)).join();
    case "assistant":
    case "reasoning":
      return item.text;
    case "tool_call":
      return `${item.callId} ${item.name} ${JSON.stringify(item.input)} ${item.parentCallId ?? "agent"}`;
    case "tool_result":
      return `${item.callId} ${item.output} ${item.isError} ${item.images?.length ?? 0} ${item.parentCallId ?? "agent"}`;
    case "subagent":
      return `${item.session} ${item.title}`;
    case "native":
      return `${item.harness} ${item.kind} ${JSON.stringify(item.data)}`;
    case "status":
      return describeStatusLine(item);
    case "notice":
      return describeNotice(item);
    case "context_folded":
      return describeFold(item);
    case "context_pruned":
      return `${item.callIds.join()} ${item.summary} ${describeFreedTokens(item)}`;
    case "context_injected":
      return describeInjectedContext(item);
    default:
      return assertNever(item);
  }
}

function describeFreedTokens(edit: Pick<ContextFold, "freedTokens" | "freedTokensEstimated">): string {
  const isEstimated: boolean | undefined = edit.freedTokensEstimated;
  return `${edit.freedTokens ?? "unknown"}${isEstimated ? "~" : ""}`;
}

function describeFold(fold: ContextFold): string {
  const ledger: string[] = fold.ledger ?? [];
  const children: string[] = (fold.children ?? []).map(describeFold);
  return `${fold.from}..${fold.to} ${fold.title ?? ""} ${fold.summary} ${describeFreedTokens(fold)} ${ledger.join()} ${children.join()}`;
}

function describeInjectionSource(source: InjectionSource): string {
  switch (source.kind) {
    case "process":
    case "consumer":
      return `${source.kind} ${source.name}`;
    case "toolServer":
      return `toolServer ${source.server}`;
    default:
      return assertNever(source);
  }
}

function describeInjectedContext(context: InjectedContext): string {
  const outcome: InjectionOutcome = context.outcome;
  return `${describeInjectionSource(context.source)} ${outcome} ${context.summary} ${context.react} ${context.text}`;
}

function describeInjectResult(result: InjectResult): string {
  switch (result.into) {
    case "running":
    case "started":
      return `${result.into} ${result.turn}`;
    case "idle":
    case "held":
      return result.into;
    default:
      return assertNever(result);
  }
}

function describeEvent(event: EngineEvent): string {
  const prefix = `${event.cursor} ${event.session} ${event.at}`;
  switch (event.type) {
    case "session.updated":
      return `${prefix} ${event.summary.status}`;
    case "item.added":
    case "item.updated":
      return `${prefix} ${describeItem(event.item)}`;
    case "turn.started":
      return `${prefix} ${event.turn}`;
    case "turn.ended":
      return `${prefix} ${event.turn} ${describeTurnResult(event.result)}`;
    case "context.usage":
      return `${prefix} ${event.usage.usedTokens}/${event.usage.windowTokens}`;
    case "session.deleted":
      return `${prefix} deleted`;
    case "dialog.requested":
      return `${prefix} ${describeDialog(event.request)}`;
    case "dialog.ended":
      return `${prefix} ${event.requestId} ${event.outcome}`;
    case "pending.updated":
      return `${prefix} ${event.pending.map(describePendingMessage).join()}`;
    case "activity":
      return `${prefix} ${event.activity?.kind ?? "none"}`;
    case "tool.output":
      return `${prefix} ${event.callId} ${event.output ?? "none"}`;
    case "model.request":
      return `${prefix} ${event.request.turn} ${event.request.outcome}`;
    default:
      return assertNever(event);
  }
}

function describeOrigin(origin: ItemOrigin): string {
  switch (origin.kind) {
    case "harness":
      return "harness";
    case "toolServer":
      return origin.server;
    default:
      return assertNever(origin);
  }
}

function describeStatusLine(line: StatusLine): string {
  return `${describeOrigin(line.origin)} ${line.key} ${line.text ?? "cleared"}`;
}

function describeNoticeAction(action: NoticeAction): string {
  switch (action.kind) {
    case "command":
      return `${action.label} /${action.name} ${action.args ?? ""}`;
    case "url":
      return `${action.label} ${action.url}`;
    default:
      return assertNever(action);
  }
}

function describeNotice(notice: Notice): string {
  const level: "info" | "warning" | "error" = notice.level;
  const action = notice.action === undefined ? "" : describeNoticeAction(notice.action);
  return `${describeOrigin(notice.origin)} ${level} ${notice.text} ${action}`;
}

function describeThreadItem({ session, at, item }: ThreadItemPart): string {
  return `${session} ${at} ${item.type === "status" ? describeStatusLine(item) : describeNotice(item)}`;
}

export const reportingTool: Tool = {
  name: "run_process",
  description: "Starts a process and reports on it.",
  inputSchema: { type: "object" },
  async call(_input, context) {
    context.status("processes", "1 running");
    context.status("processes", null);
    context.notice({ level: "info", text: "started", action: { label: "Open", kind: "url", url: "http://x" } });
    context.notice({ level: "error", text: "crashed", action: { label: "Retry", kind: "command", name: "retry" } });
    await context.wake("the process ended");
    return { text: "started" };
  },
};

function describePendingMessage(message: PendingMessage): string {
  const delivery: "steer" | "queue" = message.delivery;
  return `${message.id} ${delivery} ${message.text} ${message.at}`;
}

function describeTokenCount(count: TokenCount): string {
  return `${count.tokens}${count.estimated ? "~" : ""}`;
}

function describeRows(rows: NamedTokenCount[] | undefined): string {
  return (rows ?? []).map((row) => `${row.name} ${describeTokenCount(row)}`).join();
}

function describeConversationParts(parts: NonNullable<ContextBreakdown["conversationParts"]>): string {
  const { user, assistant, thinking, toolCalls, toolResults, other } = parts;
  const counts: TokenCount[] = [user, assistant, thinking, toolCalls, toolResults, ...(other ? [other] : [])];
  return counts.map(describeTokenCount).join();
}

function describeBreakdown(breakdown: ContextBreakdown): string {
  const contextFiles = breakdown.contextFiles.map((file) => `${file.path} ${describeTokenCount(file)}`);
  const mcpServers = breakdown.mcpServers.map((server) => `${server.name} ${describeTokenCount(server)} ${describeRows(server.tools)}`);
  const reserveTokens: number | undefined = breakdown.compactionReserveTokens;
  return [
    `${breakdown.usedTokens}/${breakdown.windowTokens}`,
    describeTokenCount(breakdown.systemPrompt),
    ...contextFiles,
    describeTokenCount(breakdown.builtinTools),
    describeRows(breakdown.builtinTools.tools),
    ...mcpServers,
    describeRows(breakdown.skills),
    describeTokenCount(breakdown.conversation),
    breakdown.conversationParts ? describeConversationParts(breakdown.conversationParts) : "no parts",
    `${reserveTokens ?? "no reserve"}`,
  ].join(" ");
}

function describeDialog(request: DialogRequest): string {
  const prefix = `${request.requestId} ${request.session} ${request.title} ${request.message} ${request.timeoutMs}`;
  switch (request.kind) {
    case "select":
      return `${prefix} ${request.options.join()}`;
    case "confirm":
      return prefix;
    case "input":
      return `${prefix} ${request.placeholder} ${request.prefill} ${request.multiline}`;
    default:
      return assertNever(request);
  }
}

/** The answer a consumer gives a dialog: the first option, a confirmation, the prefill, or a cancellation. */
function answerFor(request: DialogRequest): DialogAnswer {
  switch (request.kind) {
    case "select":
      return request.options[0] === undefined ? { cancelled: true } : { value: request.options[0] };
    case "confirm":
      return { confirmed: true };
    case "input":
      return { value: request.prefill ?? "" };
    default:
      return assertNever(request);
  }
}

function describeCommand(command: HarnessCommand): string {
  const source: "builtin" | "extension" | "skill" | "prompt" = command.source;
  return `/${command.name} ${command.description ?? ""} ${source}`;
}

function thinkingOf(summary: SessionSummary): ThinkingLevel | null {
  return summary.thinking;
}

function describeError(
  error: unknown,
): { code: ErrorCode; capability?: Capability; field?: string; harness?: HarnessId; conflict?: ConflictReason } | null {
  if (!(error instanceof EngineError)) return null;
  const { code, capability, field, harness, conflict } = error;
  return { code, capability, field, harness, conflict };
}

function isHeldByTerminal(error: unknown): boolean {
  return error instanceof EngineError && error.code === "conflict" && error.conflict === "open_elsewhere";
}

export async function useEveryMethod(engine: Engine, workspace: string): Promise<void> {
  const piExtras: PiExtras = {
    extensions: ["/abs/ext.ts"],
    idleCommand: "idle",
    agentDirEntries: ["prompts"],
    agentDirFiles: { "context-prune/settings.json": "{}" },
    settingsKeys: ["theme"],
    codemode: true,
  };
  const piAgent: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [], extras: piExtras };
  const agent: AgentDefinition = {
    systemPrompt: "You are a coder.",
    tools: ["read", "bash", "browser"],
    mcpServers: [
      { name: "local", command: "server", args: [], env: { KEY: "value" } },
      { name: "remote", url: "https://example.invalid/mcp", headers: { Authorization: "Bearer x" } },
    ],
    skills: [{ name: "skill", path: "/abs/skill" }],
    contextFiles: [{ path: "/abs/AGENTS.md" }],
    extras: { anything: [1, "two", null] },
  };

  const supportsSteer: boolean = engine.capabilities.has("steer");
  const [harness] = await engine.harnesses();
  if (!harness) return;
  const model = harness.models[0];
  if (!model) return;
  const session = await engine.createSession({
    agent,
    harness: harness.id,
    model: model.id,
    thinking: "high",
    workspace,
    title: "title",
    hooks: runHooks,
  });
  await engine.attachHooks(session.id, runHooks);
  await engine.getSession(session.id);
  const page = await engine.list({ workspace, archived: false, pinned: true, limit: 10 });
  if (page.nextCursor) await engine.list({ cursor: page.nextCursor });
  await engine.list();
  const matches = await engine.search("query", { workspace, limit: 5 });
  await engine.archive(session.id, true);
  await engine.pin(session.id, false);
  await engine.setVisibility(session.id, "hidden");

  const turn = await engine.send(session.id, {
    message: [
      { type: "text", text: "hello" },
      { type: "image", mimeType: "image/png", data: new Uint8Array() },
    ],
    delivery: supportsSteer ? "steer" : "queue",
    outputSchema: { type: "object", required: ["answer"] },
  });
  await engine.send(session.id, { message: [{ type: "text", text: "again" }] });
  await engine.interrupt(session.id);
  describeTurnResult(await engine.awaitTurn(turn));

  let resumeFrom: Cursor | undefined;
  for await (const event of engine.events({ session: session.id })) {
    describeEvent(event);
    resumeFrom = event.cursor;
    break;
  }
  for await (const event of engine.events({ all: true }, resumeFrom)) describeEvent(event);

  const transcript = await engine.transcript(session.id, { limit: 50 });
  if (transcript.nextCursor) await engine.transcript(session.id, { cursor: transcript.nextCursor });
  transcript.items.forEach(describeItem);
  for (const item of transcript.items) {
    if (item.type === "tool_result") for (const image of item.images ?? []) await engine.image(image.id);
  }

  await engine.contextUsage(session.id);
  const checkpoints = await engine.checkpoints(session.id);
  const first = checkpoints[0];
  if (first) {
    await engine.rewind(session.id, first.id);
    await engine.rewind(session.id, first.id, { restoreFiles: false });
    await engine.rewind(session.id, first.id, {});
    await engine.fork(session.id, first.id);
  }
  await engine.fork(session.id);
  await engine.fork(session.id, undefined, { visibility: "hidden" });

  const newCapabilities: Capability[] = ["modelSwitch", "commands", "dialogs", "delete", "toolHooks"];
  const supportsNewOperations = newCapabilities.every((capability) => harness.capabilities.has(capability));
  thinkingOf(await engine.setModel(session.id, { model: model.id }));
  thinkingOf(await engine.setModel(session.id, { thinking: "off" }));
  thinkingOf(await engine.setModel(session.id, { model: model.id, thinking: model.thinkingLevels[0] }));
  const commands = await engine.commands(session.id);
  commands.forEach(describeCommand);
  const commandTurn = await engine.runCommand(session.id, { name: "compact" });
  if (commandTurn !== null) describeTurnResult(await engine.awaitTurn(commandTurn));
  await engine.runCommand(session.id, { name: "btw", args: "note" });
  for (const request of await engine.pendingDialogs(session.id)) {
    describeDialog(request);
    await engine.answerDialog(request.requestId, answerFor(request));
  }
  await engine.answerDialog("request", { cancelled: true });

  (await engine.pendingMessages(session.id)).forEach(describePendingMessage);
  const droppedTurns: TurnId[] = await engine.removeTurn(session.id, turn, { dryRun: true });
  await engine.removeTurn(session.id, turn);
  await engine.removeTurn(session.id, turn, { restoreFiles: false });
  describeBreakdown(await engine.contextBreakdown(session.id));
  await engine.setAgent(session.id, piAgent);
  const injection: InjectedContext = {
    text: "The build finished.",
    summary: "Build finished",
    outcome: "success",
    source: { kind: "process", name: "build" },
    react: !harness.capabilities.has("idleContext"),
  };
  if (harness.capabilities.has("injectContext")) describeInjectResult(await engine.injectContext(session.id, injection));
  await engine.requireDeletable(session.id);
  await engine.deleteSession(session.id);
  await engine.close();

  try {
    await engine.getSession(session.id);
  } catch (error) {
    describeError(error);
    isHeldByTerminal(error);
  }
  void [matches, session.parent, supportsNewOperations, droppedTurns];
}

export async function connectsToPi(agentDir: string, workspace: string): Promise<void> {
  const engine: Engine = await connectPi({ agentDir });
  await useEveryMethod(engine, workspace);
}

export async function rejectsPlainStrings(engine: Engine): Promise<void> {
  // @ts-expect-error a plain string is no SessionId
  await engine.getSession("session");
  // @ts-expect-error a plain string is no TurnId
  await engine.awaitTurn("turn");
  // @ts-expect-error a plain string is no ImageId
  await engine.image("image");
  // @ts-expect-error a plain string is no CheckpointId
  await engine.rewind("session" as SessionId, "checkpoint");
  // @ts-expect-error one brand is not another
  await engine.getSession("harness" as HarnessId);
  // A cast is the one way to make an id from a string.
  const ids = ["m" as ModelId, "c" as CheckpointId, "i" as ImageId];
  void ids;
}
