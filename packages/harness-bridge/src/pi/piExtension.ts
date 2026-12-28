// The engine's own Pi extension, loaded into every Pi process the service starts: it marks turns and steers in the
// session file and gives the service commands for what Pi's RPC cannot do (inject context, rewind, ask outside the
// conversation). Pi loads it by path, so it imports nothing at run time but Pi's packages, and those only lazily.

import type { AssistantMessage, Message, SystemMessage, ThinkingLevel, UserMessage } from "@earendil-works/pi-ai";
import type { ExtensionContext } from "@earendil-works/pi-coding-agent";

/** The prompt `/<TURN_MARKER_COMMAND> <key> [<message key as JSON>]` makes Pi append the turn marker of `key`. */
export const TURN_MARKER_COMMAND = "harness-bridge-turn";
export const TURN_MARKER_TYPE = "harness-bridge.turn";
/** The prompt `/<TURN_HANDLED_COMMAND> <key>` makes Pi append the turn-handled record of `key`. */
export const TURN_HANDLED_COMMAND = "harness-bridge-turn-handled";
/** The prompt `/<TURN_REFUSED_COMMAND>` tells the extension that the marked turn starts no run. */
export const TURN_REFUSED_COMMAND = "harness-bridge-turn-refused";
export const TURN_HANDLED_TYPE = "harness-bridge.turn-handled";
export const STEER_MARK_TYPE = "harness-bridge.steer";
export const STEP_STOP_TYPE = "harness-bridge.step-stop";
/** The prompt `/<INJECT_COMMAND> <InjectCommandInput as JSON>` makes Pi take an injected context. */
export const INJECT_COMMAND = "harness-bridge-inject";
export const INJECTED_CONTEXT_TYPE = "harness-bridge.injected-context";
/** The prompt `/<REWIND_COMMAND> <RewindCommandInput as JSON>` makes Pi move its leaf and record the move. */
export const REWIND_COMMAND = "harness-bridge-rewind";
export const REWIND_RECORD_TYPE = "harness-bridge.rewind";
/** The prompt `/<BTW_COMMAND> <BtwCommandInput as JSON>` makes Pi answer a question outside the conversation. */
export const BTW_COMMAND = "harness-bridge-btw";
/**
 * The title of the dialog that asks the service for the steers it holds. Its placeholder is the step's `StepCall[]` as
 * JSON; its answer says the steers are queued in Pi, or is `STEP_STOP_ANSWER`.
 */
export const STEER_OPENING_TITLE = "harness-bridge: steer opening";
/** The answer to a steer opening that ends the turn there. */
export const STEP_STOP_ANSWER = "stop";
/** Every command this extension registers: the engine's own, never offered to a consumer. */
export const ENGINE_COMMANDS: ReadonlySet<string> = new Set([
  TURN_MARKER_COMMAND,
  TURN_HANDLED_COMMAND,
  TURN_REFUSED_COMMAND,
  INJECT_COMMAND,
  REWIND_COMMAND,
  BTW_COMMAND,
]);

/** `target`: the entry the conversation goes back to; `request`: names the rewind record of this call. */
export type RewindCommandInput = { target: string; request: string };
export type RewindRecordData = { request: string };

/**
 * How the injected context reaches the agent: `start` begins a run with it, `running` adds it to the run going on and
 * does nothing once that run is over, `idle` appends it without a run.
 */
export type InjectDelivery = "start" | "running" | "idle";
/** `details` are stored with the message as they are. */
export type InjectCommandInput = { delivery: InjectDelivery; details: { text: string } & Record<string, unknown> };

/** `answerFile`: where the `BtwAnswer` goes, as JSON; it exists once the command's prompt is answered. */
export type BtwCommandInput = { content: UserMessage["content"]; answerFile: string };
export type BtwAnswer = { message: AssistantMessage } | { error: string };

type Projection = ReturnType<ExtensionContext["sessionManager"]["buildSessionProjection"]>;
type SessionMessage = Projection["messages"][number];
/** A request the session sent; `messages` are without the system ones. */
type SentRequest = { messages: SessionMessage[]; systemPrompt: string; projection: Projection };

/** The most images of nested calls one result keeps, the latest ones: a script may take screenshots in a loop. */
const MAX_NESTED_IMAGES = 20;
const NO_NESTED_IMAGES: NestedImages = { images: [], leftOut: 0 };

/** One tool call of a step, as `RunStep.calls` lists it. */
export type StepCall = { callId: string; name: string; isError: boolean };

type TurnEndEvent = {
  message: { stopReason?: string; content?: { type: string; id?: string; name?: string }[] };
  toolResults: { toolCallId: string; isError: boolean }[];
};
type MessageEndEvent = { message: { role: string; timestamp?: number } };
type CommandContext = ExtensionContext & {
  navigateTree(targetId: string, options?: Record<string, unknown>): Promise<{ cancelled: boolean }>;
};
type ToolResultEvent = { toolCallId: string; parentToolCallId?: string; content: { type: string }[]; details?: unknown };
type ImageBlock = { type: "image"; data: string; mimeType: string };
/** `leftOut`: how many earlier images `MAX_NESTED_IMAGES` dropped. */
type NestedImages = { images: ImageBlock[]; leftOut: number };
type CustomMessage = { customType: string; content: string; display: boolean; details: unknown };
type SendMessageOptions = { triggerTurn?: boolean; deliverAs?: "steer" };

const SEND_OPTIONS: Record<InjectDelivery, SendMessageOptions> = {
  start: { triggerTurn: true },
  running: { deliverAs: "steer" },
  idle: { triggerTurn: false },
};

/** The part of Pi's extension API this extension uses. */
type PiExtensionApi = {
  registerCommand(
    name: string,
    command: { description: string; handler(args: string, context: CommandContext): unknown },
  ): void;
  appendEntry(customType: string, data: unknown): void;
  sendMessage(message: CustomMessage, options?: SendMessageOptions): void;
  on(event: "agent_start" | "agent_settled", handler: () => unknown): void;
  on(event: "turn_end", handler: (event: TurnEndEvent, context: ExtensionContext) => Promise<void>): void;
  on(event: "tool_result", handler: (event: ToolResultEvent, context: ExtensionContext) => Promise<{ details: unknown } | undefined>): void;
  on(event: "message_end", handler: (event: MessageEndEvent) => unknown): void;
  on(event: "context", handler: (event: { messages: SessionMessage[] }, context: ExtensionContext) => unknown): void;
  getThinkingLevel(): ThinkingLevel | "off";
  getActiveTools(): string[];
  setActiveTools(toolNames: string[]): void;
};

export default function registerHarnessBridge(pi: PiExtensionApi): void {
  let isTurnOpen = false;
  let isTurnOpening = false;
  let lastSent: SentRequest | undefined;
  const openTurn = (key: string, messageKey?: string) => {
    pi.appendEntry(TURN_MARKER_TYPE, { turn: key, ...(messageKey === undefined ? {} : { messageKey }) });
    isTurnOpen = true;
    isTurnOpening = true;
  };
  pi.registerCommand(TURN_MARKER_COMMAND, {
    description: "harness-bridge: marks where the next turn starts",
    handler: (args) => {
      const [key = "", ...messageKeyParts] = args.trim().split(" ");
      const messageKeyJson = messageKeyParts.join(" ");
      openTurn(key, messageKeyJson === "" ? undefined : (JSON.parse(messageKeyJson) as string));
    },
  });
  const closeTurnWithoutRun = (context: ExtensionContext) => {
    isTurnOpening = false;
    // A handled command may have started a run, which then is this turn's
    if (context.isIdle()) isTurnOpen = false;
  };
  pi.registerCommand(TURN_HANDLED_COMMAND, {
    description: "harness-bridge: records that the turn's message was handled without a run",
    handler: (args, context) => {
      pi.appendEntry(TURN_HANDLED_TYPE, { turn: args.trim() });
      closeTurnWithoutRun(context);
    },
  });
  pi.registerCommand(TURN_REFUSED_COMMAND, {
    description: "harness-bridge: closes a turn whose message Pi refused",
    handler: (_args, context) => closeTurnWithoutRun(context),
  });
  pi.registerCommand(INJECT_COMMAND, {
    description: "harness-bridge: gives the agent an injected context",
    handler: (args, context) => {
      const { delivery, details } = JSON.parse(args) as InjectCommandInput;
      // Pi is idle only once the turn's last run settled: a run started now would go on with an ended turn
      if (delivery === "running" && context.isIdle()) return;
      const message = { customType: INJECTED_CONTEXT_TYPE, content: details.text, display: true, details };
      pi.sendMessage(message, SEND_OPTIONS[delivery]);
    },
  });
  pi.registerCommand(REWIND_COMMAND, {
    description: "harness-bridge: rewinds the conversation to an entry of the session tree",
    handler: async (args, context) => {
      const { target, request } = JSON.parse(args) as RewindCommandInput;
      const activeTools = pi.getActiveTools();
      const { cancelled } = await context.navigateTree(target);
      if (cancelled) throw new Error(`Pi cancelled the move to entry ${target}`);
      pi.setActiveTools(activeTools);
      const record: RewindRecordData = { request };
      pi.appendEntry(REWIND_RECORD_TYPE, record);
    },
  });
  pi.registerCommand(BTW_COMMAND, {
    description: "harness-bridge: answers a question outside the conversation",
    handler: async (args, context) => {
      const { content, answerFile } = JSON.parse(args) as BtwCommandInput;
      const { writeFile } = await import("node:fs/promises");
      let answer: BtwAnswer;
      try {
        answer = { message: await askOutside(content, lastSent, pi.getThinkingLevel(), context) };
      } catch (error) {
        answer = { error: error instanceof Error ? error.message : String(error) };
      }
      await writeFile(answerFile, JSON.stringify(answer));
    },
  });
  pi.on("agent_start", () => {
    if (!isTurnOpen) openTurn(crypto.randomUUID());
  });
  const nestedImages = new Map<string, NestedImages>();
  pi.on("tool_result", async ({ toolCallId, parentToolCallId, content, details }, context) => {
    const ownImages = content.filter((block): block is ImageBlock => block.type === "image");
    const { images: fromCalls, leftOut } = nestedImages.get(toolCallId) ?? NO_NESTED_IMAGES;
    nestedImages.delete(toolCallId);
    if (parentToolCallId !== undefined) {
      const siblings = nestedImages.get(parentToolCallId) ?? NO_NESTED_IMAGES;
      const images = uniqueImages([...siblings.images, ...fromCalls, ...ownImages]);
      const kept = images.slice(-MAX_NESTED_IMAGES);
      const dropped = images.length - kept.length;
      nestedImages.set(parentToolCallId, { images: kept, leftOut: siblings.leftOut + leftOut + dropped });
      return undefined;
    }
    const shown = new Set(ownImages.map((image) => image.data));
    const isNew = ({ data }: ImageBlock) => !shown.has(data) && shown.add(data);
    const unreturned = fromCalls.filter(isNew);
    const missing: ImageBlock[] = [];
    for (const image of unreturned) {
      const resized = await resizedImage(image, context);
      if (resized === image || isNew(resized)) missing.push(resized);
    }
    if (missing.length === 0 && leftOut === 0) return undefined;
    const leftOutField = leftOut === 0 ? {} : { nestedImagesLeftOut: leftOut };
    return { details: { ...(details as object | undefined), nestedImages: missing, ...leftOutField } };
  });
  pi.on("agent_settled", () => {
    isTurnOpen = false;
    nestedImages.clear();
  });
  pi.on("turn_end", async (event, context) => {
    const { stopReason } = event.message;
    if (stopReason === "error" || stopReason === "aborted") return;
    const calls = JSON.stringify(stepCallsOf(event));
    const answer = await context.ui.input(STEER_OPENING_TITLE, calls, { signal: context.signal });
    if (answer !== STEP_STOP_ANSWER) return;
    pi.appendEntry(STEP_STOP_TYPE, {});
    context.abort();
  });
  pi.on("context", ({ messages }, context) => {
    const projection = context.sessionManager.buildSessionProjection();
    lastSent = { messages, systemPrompt: context.getSystemPrompt(), projection };
  });
  pi.on("message_end", ({ message }) => {
    if (message.role === "system") return;
    const isOpeningMessage = isTurnOpening;
    isTurnOpening = false;
    const isSteer = message.role === "user" && !isOpeningMessage;
    if (isSteer) pi.appendEntry(STEER_MARK_TYPE, { timestamp: message.timestamp });
  });
}

/** `images` without repeats, each at its latest place. */
function uniqueImages(images: readonly ImageBlock[]): ImageBlock[] {
  return [...new Map(images.toReversed().map((image) => [image.data, image])).values()].reverse();
}

/** The image as Pi hands it to the script, which it resizes only after the `tool_result` handlers; `image` itself where it fits. */
async function resizedImage(image: ImageBlock, context: ExtensionContext): Promise<ImageBlock> {
  const { resizeImage } = await import("@earendil-works/pi-coding-agent");
  const limits = context.model?.inputLimits?.images?.resize;
  const resized = await resizeImage(Buffer.from(image.data, "base64"), image.mimeType, limits);
  return resized?.wasResized ? { type: "image", data: resized.data, mimeType: resized.mimeType } : image;
}

/** The model's answer to `content` after the session's own context; nothing is recorded and no tool runs. */
async function askOutside(
  content: UserMessage["content"],
  lastSent: SentRequest | undefined,
  level: ThinkingLevel | "off",
  context: ExtensionContext,
): Promise<AssistantMessage> {
  if (context.model === undefined) throw new Error("The session has no model");
  const { convertToLlm } = await import("@earendil-works/pi-coding-agent");
  const sessionMessages = convertToLlm(await requestMessages(lastSent, context));
  const messages: Message[] = [...sessionMessages, { role: "user", content, timestamp: Date.now() }];
  const options = {
    sessionId: context.sessionManager.getSessionId(),
    reasoning: level === "off" ? undefined : level,
  };
  return context.modelRegistry.streamSimple(context.model, { messages }, options).result();
}

/** The messages of the session's next request as Pi would send them, system messages included. */
async function requestMessages(lastSent: SentRequest | undefined, context: ExtensionContext): Promise<SessionMessage[]> {
  const { getCurrentSystemMessage, getCurrentSystemPrompt } = await import("@earendil-works/pi-ai");
  const projection = context.sessionManager.buildSessionProjection();
  const sent = lastSent !== undefined && startsWith(projection, lastSent.projection) ? lastSent : undefined;
  const recorded = sent?.projection.messages ?? projection.messages;
  const systemPrompt = sent?.systemPrompt ?? context.getSystemPrompt();
  // A running run's newest messages may hold a tool call without its result, so only the request itself is reused.
  const since = sent !== undefined && context.isIdle() ? projection.messages.slice(recorded.length) : [];

  const recordedConversation = recorded.filter((message) => message.role !== "system");
  const conversation = sent?.messages ?? recordedConversation;
  const isEdited = JSON.stringify(conversation) !== JSON.stringify(recordedConversation);
  const head = getCurrentSystemMessage(recorded as Message[]);
  const isPromptForced = systemPrompt !== (getCurrentSystemPrompt(recorded as Message[]) ?? "");
  const forcedHead: SystemMessage = { role: "system", content: systemPrompt, toolsAdded: head?.toolsAdded, timestamp: head?.timestamp ?? 0 };
  // As Pi projects a request whose prompt or conversation an extension changed: one leading system message.
  const leading = isPromptForced ? [forcedHead] : head === undefined ? [] : [head];
  const request = isPromptForced || isEdited ? [...leading, ...conversation] : recorded;
  const hiddenTools = new Set((context as Partial<CommandPromptOptions>).getSystemPromptOptions?.().hiddenTools);
  return [...request, ...since].map((message) => withoutHiddenTools(message, hiddenTools));
}

/** Command handlers get the prompt's options too; the tools an extension keeps out of the declarations are in them. */
type CommandPromptOptions = { getSystemPromptOptions(): { hiddenTools?: string[] } };

/** Whether `projection` still begins with all of `earlier`: neither a rewind nor a compaction dropped any of it. */
function startsWith(projection: Projection, earlier: Projection): boolean {
  if (earlier.messages.length > projection.messages.length) return false;
  return earlier.entries.every((entry, index) => entry.sourceEntry.id === projection.entries[index]?.sourceEntry.id);
}

function withoutHiddenTools(message: SessionMessage, hidden: ReadonlySet<string>): SessionMessage {
  if (message.role !== "system" || hidden.size === 0) return message;
  const { toolsAdded, toolsRemoved, ...rest } = message;
  const added = toolsAdded?.filter((tool) => !hidden.has(tool.name)) ?? [];
  const removed = toolsRemoved?.filter((tool) => !hidden.has(tool.name)) ?? [];
  return {
    ...rest,
    ...(added.length > 0 ? { toolsAdded: added } : {}),
    ...(removed.length > 0 ? { toolsRemoved: removed } : {}),
  };
}

function stepCallsOf({ message, toolResults }: TurnEndEvent): StepCall[] {
  const toolCalls = (message.content ?? []).filter((block) => block.type === "toolCall");
  return toolCalls.map(({ id, name }) => {
    const isError = toolResults.some((result) => result.toolCallId === id && result.isError);
    return { callId: id!, name: name!, isError };
  });
}
